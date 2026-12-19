"""Make and verify A4 PNG, SVG, individual PDFs and the combined PDF.

Copyright 2026 Scrawler MCP contributors.
"""

import argparse
import io
import json
import math
import shutil
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict
from xml.sax.saxutils import quoteattr

import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFont

from scrawler_mcp.domain.document import Block, PageBlock
from scrawler_mcp.domain.layout import LayoutScale
from scrawler_mcp.render.cache import load_cache
from scrawler_mcp.render.layout import (
    PAGE_H,
    PAGE_W,
    PT_PER_MM,
    FitError,
    PageLayout,
    ensure,
    layout,
)
from scrawler_mcp.runtime import write_line
from scrawler_mcp.source import parse_sources, resolve_sources

DPI_TOLERANCE = 0.01
PAPER_TOLERANCE = 0.02


class _Quality(TypedDict):
    flagged: list[dict[str, object]]
    summary: dict[str, int]


def svg(page: PageLayout) -> str:
    """Serialize the positioned strokes as an A4 vector image.

    Returns:
        SVG markup in millimetres.

    Raises:
        ValueError: A cached fragment lacks a path.

    """
    paths = []
    for p in page.ink:
        if p.ink.item.path in {None, ""}:
            msg = f"Missing stroke path for {p.ink.text!r}"
            raise ValueError(msg)
        paths.append(
            f'<path transform="translate({p.x:.5f} {p.y:.5f}) '
            f'rotate({p.angle:.5f}) scale({p.scale:.7f})" '
            f"d={quoteattr(p.ink.item.path)} "
            f'stroke-width="{0.275 / p.scale:.5f}"/>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{PAGE_W:g}mm" '
        f'height="{PAGE_H:g}mm" '
        f'viewBox="0 0 {PAGE_W:g} {PAGE_H:g}"><rect width="100%" '
        'height="100%" fill="white"/>'
        '<g fill="none" stroke="#181818" stroke-linecap="round" '
        'stroke-linejoin="round">' + "".join(paths) + "</g></svg>"
    )


def draw(pages: list[PageLayout], stage: Path) -> None:
    """Write one PNG, SVG and PDF per page and a combined PDF."""
    with fitz.open() as combined:
        for n, page in enumerate(pages, 1):
            data = svg(page)
            (stage / f"page{n}.svg").write_text(data, encoding="utf-8")
            with (
                fitz.open(stream=data.encode(), filetype="svg") as vector,
                fitz.open(
                    stream=vector.convert_to_pdf(), filetype="pdf"
                ) as ink,
                fitz.open() as separate,
            ):
                sheet = separate.new_page(
                    width=PAGE_W * PT_PER_MM, height=PAGE_H * PT_PER_MM
                )
                sheet.show_pdf_page(sheet.rect, ink, 0, keep_proportion=False)
                separate.save(stage / f"page{n}.pdf", garbage=4, deflate=True)
                combined.insert_pdf(separate)
                pixels = sheet.get_pixmap(dpi=300, alpha=False)
                with Image.open(io.BytesIO(pixels.tobytes("png"))) as image:
                    full_size = (
                        round(PAGE_W / 25.4 * 300),
                        round(PAGE_H / 25.4 * 300),
                    )
                    image.resize(full_size, Image.Resampling.LANCZOS).save(
                        stage / f"page{n}.png", dpi=(300, 300)
                    )
        combined.save(stage / "pages.pdf", garbage=4, deflate=True)


def verify_exports(stage: Path, placed: list[PageLayout]) -> None:
    """Check PDF geometry and blank diagram areas in each PNG."""
    for n, page in enumerate(placed, 1):
        with fitz.open(stage / f"page{n}.pdf") as pdf:
            ensure(len(pdf) == 1, "PDF should have exactly one page")
            ensure(not pdf[0].get_fonts(), "PDF contains fonts")
            ensure(not pdf[0].get_images(), "PDF contains images")
        with Image.open(stage / f"page{n}.png") as image:
            ensure(image.size == (2480, 3508), "Wrong PNG size")
            ensure(
                all(abs(v - 300) < DPI_TOLERANCE for v in image.info["dpi"]),
                "Unexpected PNG resolution",
            )
            # Every pixel fully inside a reserved figure area must be
            # white.
            rgb = image.convert("RGB")
            for x0, y0, x1, y1 in page.diagrams:
                ensure(x0 <= x1, "Reversed figure width")
                ensure(y0 <= y1, "Reversed figure height")
                box = (
                    math.ceil(x0 * image.width / PAGE_W),
                    math.ceil(y0 * image.height / PAGE_H),
                    math.floor(x1 * image.width / PAGE_W),
                    math.floor(y1 * image.height / PAGE_H),
                )
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                crop = rgb.crop(box)
                ensure(
                    crop.getextrema() == ((255, 255), (255, 255), (255, 255)),
                    f"Figure area on page {n} is not blank",
                )
    with fitz.open(stage / "pages.pdf") as pdf:
        ensure(len(pdf) == len(placed), "Wrong combined PDF page count")
        for page in pdf:
            ensure(
                abs(page.rect.width / PT_PER_MM - PAGE_W) < PAPER_TOLERANCE,
                "Wrong PDF width",
            )
            ensure(
                abs(page.rect.height / PT_PER_MM - PAGE_H) < PAPER_TOLERANCE,
                "Wrong PDF height",
            )


REVIEW_ZOOM = 2  # magnification of the crops on the review sheet
REVIEW_ALWAYS = (
    "Log",
    "log",
)  # fragments with these are on the sheet even when nothing was reported
REVIEW_WIDTH, REVIEW_HEIGHT = 2400, 6000  # size of one review sheet in pixels


def quality(placed: list[PageLayout]) -> _Quality:
    """Collect formula risks and recognition mismatches.

    Returns:
        Flagged fragments and totals by type.

    """
    flagged: list[dict[str, object]] = []
    summary: dict[str, int] = {}
    for n, page in enumerate(placed, 1):
        for piece in page.ink:
            notes = piece.ink.item.review_notes()
            if notes:
                flagged.append({
                    "page": n,
                    "box_mm": [round(v, 1) for v in piece.box],
                    "text": piece.ink.text,
                    "notes": notes,
                })
                for kind in notes:
                    summary[kind] = summary.get(kind, 0) + 1
    return {"flagged": flagged, "summary": summary}


def review_sheets(
    stage: Path, placed: list[PageLayout], target: Path
) -> list[str]:
    """Enlarge flagged fragments and selected operators for review.

    Returns:
        Names of the sheets written beside the report.

    """
    font = ImageFont.load_default(size=26)
    rows = _review_rows(stage, placed)
    if not rows:
        return []
    names: list[str] = []
    sheet, painter, y, number = None, None, 0, 0

    def save() -> None:
        nonlocal sheet
        if sheet is not None:
            name = (
                "review-sheet.png"
                if number == 1
                else f"review-sheet-{number}.png"
            )
            sheet.save(target / name)
            names.append(name)

    for label, text, crop in rows:
        height = 68 + crop.height
        if sheet is None or painter is None or y + height > REVIEW_HEIGHT:
            save()
            number += 1
            sheet, painter, y = (
                Image.new("RGB", (REVIEW_WIDTH, REVIEW_HEIGHT), "white"),
                None,
                0,
            )
            painter = ImageDraw.Draw(sheet)
        painter.text((14, y + 6), label[:150], fill=(150, 30, 30), font=font)
        painter.text((14, y + 34), text[:170], fill=(60, 60, 60), font=font)
        sheet.paste(crop, (14, y + 64))
        painter.line(
            (0, y + height - 2, REVIEW_WIDTH, y + height - 2),
            fill=(215, 215, 215),
            width=1,
        )
        y += height
    save()
    return names


def _review_rows(
    stage: Path, placed: list[PageLayout]
) -> list[tuple[str, str, Image.Image]]:
    rows: list[tuple[str, str, Image.Image]] = []
    pages: dict[int, Image.Image] = {}
    for n, page in enumerate(placed, 1):
        for piece in page.ink:
            notes = piece.ink.item.review_notes()
            if not notes and not any(
                word in piece.ink.text for word in REVIEW_ALWAYS
            ):
                continue
            if n not in pages:
                pages[n] = Image.open(stage / f"page{n}.png").convert("RGB")
            image = pages[n]
            k = image.width / PAGE_W
            x0, y0, x1, y1 = piece.box
            crop = image.crop((
                max(0, int((x0 - 1.5) * k)),
                max(0, int((y0 - 1.5) * k)),
                min(image.width, int((x1 + 1.5) * k) + 1),
                min(image.height, int((y1 + 1.5) * k) + 1),
            ))
            zoom = min(REVIEW_ZOOM, (REVIEW_WIDTH - 20) / crop.width)
            crop = crop.resize(
                (
                    max(1, int(crop.width * zoom)),
                    max(1, int(crop.height * zoom)),
                ),
                Image.Resampling.LANCZOS,
            )
            label = f"p.{n}  " + "; ".join(
                (
                    f"{kind}: {value}"
                    if isinstance(value, (str, bool))
                    else f"{kind}: {' '.join(map(str, value))}"
                )
                for kind, value in notes.items()
            )
            rows.append((label, piece.ink.text, crop))
    for image in pages.values():
        image.close()
    return rows


def block_report(block: PageBlock) -> dict[str, object]:
    """Describe the source block without embedding its rows.

    Returns:
        Identifiers, role, task and any figure reservation.

    """
    if isinstance(block, Block):
        return {
            "kind": block.kind,
            "id": block.id,
            "role": block.role,
            "task": block.task,
            "figure": asdict(block.figure) if block.figure else None,
        }
    return {
        "kind": block.kind,
        "id": "",
        "role": "",
        "task": "",
        "figure": None,
    }


def _publish(
    placed: list[PageLayout], work: Path, output: Path, seed: int
) -> list[str]:
    stage = work / f"render-{seed}"
    stage.mkdir(exist_ok=True)
    draw(placed, stage)
    verify_exports(stage, placed)
    sheets = review_sheets(stage, placed, work)
    files = [
        "pages.pdf",
        *(
            f"page{n}.{ext}"
            for n in range(1, len(placed) + 1)
            for ext in ("png", "pdf", "svg")
        ),
    ]
    # Publish one complete directory. An interrupted copy leaves the
    # previous output untouched and a retry is still possible.
    with TemporaryDirectory(prefix=".publish-", dir=work) as temporary:
        ready = Path(temporary)
        for file in files:
            shutil.copy2(stage / file, ready / file)
        ready.rename(output)
    return sheets


def _arguments() -> argparse.Namespace:

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, nargs="+")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--margin-mm", type=float, default=6)
    cli.add_argument(
        "--check-seeds",
        type=int,
        default=0,
        help="Also check subsequent seeds without rendering.",
    )
    cli.add_argument(
        "--size-factor",
        type=float,
        help="Use the scale chosen during automatic pagination.",
    )
    cli.add_argument(
        "--density",
        type=float,
        help="Use the density chosen during automatic pagination.",
    )
    cli.add_argument("--check-only", action="store_true")
    return cli.parse_args()


def main() -> None:
    """Check layout across seeds and optionally publish all files.

    Raises:
        FileExistsError: A previous export is present.
        ValueError: Fixed layout parameters are incomplete.
        FitError: A requested seed does not fit.

    """
    args = _arguments()
    sources = resolve_sources(args.source)
    work = sources[0].parent
    output = work.parent / "output"
    if not args.check_only and output.exists():
        msg = (
            f"{output} already exists. Move it into work to preserve it "
            "before exporting again."
        )
        raise FileExistsError(msg)
    document = parse_sources(sources)
    cache = load_cache(work / "ink-cache.json")
    if (args.size_factor is None) != (args.density is None):
        msg = "Set both size_factor and density for fixed page layout."
        raise ValueError(msg)
    fixed = (
        LayoutScale(args.size_factor, args.density)
        if args.size_factor is not None
        else None
    )
    placed, scale = layout(
        document, cache, args.seed, args.margin_mm, fixed=fixed
    )
    checked = [args.seed]
    for seed in range(args.seed + 1, args.seed + args.check_seeds + 1):
        try:
            layout(document, cache, seed, args.margin_mm, fixed=fixed)
        except FitError as exc:
            msg = f"Geometry check failed for seed {seed}. {exc}"
            raise FitError(msg) from exc
        checked.append(seed)
    findings = quality(placed)
    report = {
        "seed": args.seed,
        "checked_seeds": checked,
        "margin_mm": args.margin_mm,
        "size_factor": scale,
        "density": placed[0].density if placed else None,
        "sources": [str(p.name) for p in sources],
        "recognition_warnings": [
            {"page": n, "line": x.ink.text, "read": x.ink.item.guess}
            for n, page in enumerate(placed, 1)
            for x in page.ink
            if x.ink.item.recognition_warning
        ],
        "quality": findings,
        "pages": [
            {
                "diagrams_mm": page.diagrams,
                "blocks": [block_report(block) for block in source.blocks],
                "rows": page.rows,
            }
            for source, page in zip(document.pages, placed, strict=True)
        ],
    }
    report_name = (
        "layout-check.json" if args.check_only else "layout-report.json"
    )
    (work / report_name).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    sheets = (
        [] if args.check_only else _publish(placed, work, output, args.seed)
    )
    _summary(
        sheets,
        findings,
        checked,
        len(placed),
        len(report["recognition_warnings"]),
    )


def _summary(
    sheets: list[str],
    findings: _Quality,
    checked: list[int],
    count: int,
    warnings: int,
) -> None:
    flagged = findings["flagged"]
    where = f" work/{sheets[0]}" if sheets else ""
    write_line(
        f"{count} A4 pages. Geometry checked for seeds {checked}. "
        f"Text lines read differently: {warnings}. "
        f"Fragments to look at{where}: {len(flagged)} {findings['summary']}"
    )


if __name__ == "__main__":
    main()
