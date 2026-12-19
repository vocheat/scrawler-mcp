"""Make and verify A4 PNG, SVG, individual PDFs and the combined PDF."""

import argparse
import io
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from xml.sax.saxutils import quoteattr

import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFont

from layout import FitError, PAGE_H, PAGE_W, PT_PER_MM, layout
from source import parse_sources, requests, resolve_sources


def svg(page):
    paths = []
    for p in page.ink:
        paths.append(
            f'<path transform="translate({p.x:.5f} {p.y:.5f}) rotate({p.angle:.5f}) scale({p.scale:.7f})" '
            f'd={quoteattr(p.ink.item["path"])} stroke-width="{0.275 / p.scale:.5f}"/>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{PAGE_W:g}mm" height="{PAGE_H:g}mm" '
        f'viewBox="0 0 {PAGE_W:g} {PAGE_H:g}"><rect width="100%" height="100%" fill="white"/>'
        '<g fill="none" stroke="#181818" stroke-linecap="round" stroke-linejoin="round">'
        + "".join(paths) + "</g></svg>"
    )


def draw(pages, stage):
    with fitz.open() as combined:
        for n, page in enumerate(pages, 1):
            data = svg(page)
            (stage / f"page{n}.svg").write_text(data, encoding="utf-8")
            with fitz.open(stream=data.encode(), filetype="svg") as vector:
                with fitz.open(stream=vector.convert_to_pdf(), filetype="pdf") as ink:
                    # Normalize the physical page size independently of SVG import.
                    with fitz.open() as separate:
                        sheet = separate.new_page(width=PAGE_W * PT_PER_MM, height=PAGE_H * PT_PER_MM)
                        sheet.show_pdf_page(sheet.rect, ink, 0, keep_proportion=False)
                        separate.save(stage / f"page{n}.pdf", garbage=4, deflate=True)
                        combined.insert_pdf(separate)
                        pixels = sheet.get_pixmap(dpi=300, alpha=False)
                        with Image.open(io.BytesIO(pixels.tobytes("png"))) as image:
                            full_size = (round(PAGE_W / 25.4 * 300), round(PAGE_H / 25.4 * 300))
                            image.resize(full_size, Image.Resampling.LANCZOS).save(stage / f"page{n}.png", dpi=(300, 300))
        combined.save(stage / "pages.pdf", garbage=4, deflate=True)


def verify_exports(stage, placed):
    # Plain ValueError: a fault of the export is reported, never switched off by python -O.
    for n, page in enumerate(placed, 1):
        with fitz.open(stage / f"page{n}.pdf") as pdf:
            if len(pdf) != 1 or pdf[0].get_fonts() or pdf[0].get_images():
                raise ValueError(f"page{n}.pdf must hold one page of strokes, without fonts or images.")
        with Image.open(stage / f"page{n}.png") as image:
            dpi = image.info.get("dpi", (0, 0))
            if image.size != (2480, 3508) or not all(abs(v - 300) < .01 for v in dpi):
                raise ValueError(f"page{n}.png must be 2480 x 3508 pixels at 300 dpi.")
            # Every pixel fully inside a reserved figure area must be white.
            rgb = image.convert("RGB")
            for x0, y0, x1, y1 in page.diagrams:
                if x0 > x1 or y0 > y1:
                    raise ValueError(f"Figure area on page {n} is inverted.")
                box = (
                    math.ceil(x0 * image.width / PAGE_W),
                    math.ceil(y0 * image.height / PAGE_H),
                    math.floor(x1 * image.width / PAGE_W),
                    math.floor(y1 * image.height / PAGE_H),
                )
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                crop = rgb.crop(box)
                if crop.getextrema() != ((255, 255), (255, 255), (255, 255)):
                    raise ValueError(f"Figure area on page {n} is not blank")
    with fitz.open(stage / "pages.pdf") as pdf:
        if len(pdf) != len(placed):
            raise ValueError(f"pages.pdf must hold the {len(placed)} exported pages.")
        for page in pdf:
            if (abs(page.rect.width / PT_PER_MM - PAGE_W) >= .02
                    or abs(page.rect.height / PT_PER_MM - PAGE_H) >= .02):
                raise ValueError("pages.pdf must consist of A4 pages.")


REVIEW_ZOOM = 2  # magnification of the crops on the review sheet
REVIEW_ALWAYS = ("Log", "log")  # fragments with these are on the sheet even when nothing was reported
REVIEW_WIDTH, REVIEW_HEIGHT = 2400, 6000  # size of one review sheet in pixels
REVIEW_FONT_SIZE = 26
# System fonts with Cyrillic glyphs for the labels, most preferred first. Pillow also looks up a
# bare file name in the font folders of Windows and macOS and through fontconfig on Linux.
REVIEW_FONTS = (
    "arial.ttf", "segoeui.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", "/usr/share/fonts/noto/NotoSans-Regular.ttf",
    "DejaVuSans.ttf", "LiberationSans-Regular.ttf", "NotoSans-Regular.ttf",
)
CYRILLIC = "Пра"  # letters a candidate font must draw itself, and not as the box of a missing glyph


def draws_cyrillic(font):
    """Whether the font has glyphs of its own for a few Cyrillic letters."""

    def raster(letter):
        image = Image.new("L", (96, 48), 0)
        ImageDraw.Draw(image).text((4, 4), letter, fill=255, font=font)
        return image.tobytes()

    missing = raster("\uffff")  # no font has this code point: it comes out as .notdef
    letters = [raster(letter) for letter in CYRILLIC]
    return all(ink != missing and any(ink) for ink in letters)


def find_review_font():
    """The first system font that draws Cyrillic letters, or None when there is no such font."""
    for name in REVIEW_FONTS:
        try:
            font = ImageFont.truetype(name, REVIEW_FONT_SIZE)
        except OSError:
            continue
        if draws_cyrillic(font):
            return font
    return None


def review_font():
    """The font of the labels on the review sheet.

    The default font of Pillow has no Cyrillic: every Russian letter of a label would come
    out as the empty box of a missing glyph. A system font with Cyrillic is used when there is one.
    """
    return find_review_font() or ImageFont.load_default(size=REVIEW_FONT_SIZE)


def quality(placed, unchecked=()):
    """What the handwriting stage reported about the fragments used on the pages.

    A formula carries "risk" when a symbol was doubtful, forced or written with a fallback stroke,
    or when two symbols still touch. A text line carries "misread" when the recogniser read it
    differently from its text, markup and look-alike letters aside. "unchecked_symbols" are the
    symbols the classifier does not check at all, as the strokes cache lists them.
    """
    flagged = []
    for n, page in enumerate(placed, 1):
        for piece in page.ink:
            item = piece.ink.item
            notes = dict(item.get("risk") or {})
            if item.get("misread"):
                notes["misread"] = item.get("guess", "")
            if notes:
                flagged.append({"page": n, "kind": piece.ink.kind, "variant": piece.ink.variant,
                                "box_mm": [round(v, 1) for v in piece.box], "text": piece.ink.text, "notes": notes})
    summary = {}
    for entry in flagged:
        for kind in entry["notes"]:
            summary[kind] = summary.get(kind, 0) + 1
    return {"flagged": flagged, "summary": summary, "unchecked_symbols": list(unchecked)}


def check_cache(cache, pages):
    """Refuse a strokes cache that lacks a fragment of the sources, naming it rather than failing later.

    layout() would stop with a bare KeyError on the first fragment that has no strokes.
    """
    missing = [f"{kind} {text!r}" for kind, text in dict.fromkeys(requests(pages))
               if not cache.get(kind, {}).get(text)]
    if missing:
        more = f" and {len(missing) - 1} other fragments" if len(missing) > 1 else ""
        raise ValueError(f"ink-cache.json has no strokes for {missing[0]}{more}. Run generate.py for these "
                         "sources first: it draws the fragments the cache lacks.")


def write_report(path, report):
    """The report replaces an earlier one whole: a stopped run leaves no half-written file."""
    pending = path.with_name(f".{path.name}.pending")
    pending.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    pending.replace(path)


def review_sheets(stage, placed, target):
    """Enlarged crops of every flagged fragment and of the operators named in REVIEW_ALWAYS.

    One image lets a reader check the doubtful places of all pages without paging through them.
    The sheets are written to target. -> the file names written.
    """
    font = review_font()
    rows, pages = [], {}
    for n, page in enumerate(placed, 1):
        for piece in page.ink:
            notes = dict(piece.ink.item.get("risk") or {})
            if piece.ink.item.get("misread"):
                notes["misread"] = piece.ink.item.get("guess", "")
            if not notes and not any(word in piece.ink.text for word in REVIEW_ALWAYS):
                continue
            if n not in pages:
                pages[n] = Image.open(stage / f"page{n}.png").convert("RGB")
            image = pages[n]
            k = image.width / PAGE_W
            x0, y0, x1, y1 = piece.box
            crop = image.crop((max(0, int((x0 - 1.5) * k)), max(0, int((y0 - 1.5) * k)),
                               min(image.width, int((x1 + 1.5) * k) + 1), min(image.height, int((y1 + 1.5) * k) + 1)))
            zoom = min(REVIEW_ZOOM, (REVIEW_WIDTH - 20) / crop.width)
            crop = crop.resize((max(1, int(crop.width * zoom)), max(1, int(crop.height * zoom))), Image.Resampling.LANCZOS)
            label = f"p.{n}  " + "; ".join(
                (f"{kind}: {value}" if isinstance(value, str) else f"{kind}: {' '.join(map(str, value))}")
                for kind, value in notes.items()
            )
            rows.append((label, piece.ink.text, crop))
    for image in pages.values():
        image.close()
    if not rows:
        return []
    names, sheet, painter, y, number = [], None, None, 0, 0

    def save():
        nonlocal sheet
        if sheet is not None:
            name = "review-sheet.png" if number == 1 else f"review-sheet-{number}.png"
            sheet.save(target / name)
            names.append(name)

    for label, text, crop in rows:
        height = 68 + crop.height
        if sheet is None or y + height > REVIEW_HEIGHT:
            save()
            number += 1
            sheet, painter, y = Image.new("RGB", (REVIEW_WIDTH, REVIEW_HEIGHT), "white"), None, 0
            painter = ImageDraw.Draw(sheet)
        painter.text((14, y + 6), label[:150], fill=(150, 30, 30), font=font)
        painter.text((14, y + 34), text[:170], fill=(60, 60, 60), font=font)
        sheet.paste(crop, (14, y + 64))
        painter.line((0, y + height - 2, REVIEW_WIDTH, y + height - 2), fill=(215, 215, 215), width=1)
        y += height
    save()
    return names


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, nargs="+")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--margin-mm", type=float, default=6)
    cli.add_argument("--check-seeds", type=int, default=0, help="Also check subsequent seeds without rendering.")
    cli.add_argument("--size-factor", type=float, help="Use the scale chosen during automatic pagination.")
    cli.add_argument("--density", type=float, help="Use the density chosen during automatic pagination.")
    cli.add_argument("--check-only", action="store_true")
    args = cli.parse_args()
    sources = resolve_sources(args.source)
    work = sources[0].parent
    output = work.parent / "output"
    if not args.check_only and output.exists():
        raise FileExistsError(f"{output} already exists. Move it into work to preserve it before exporting again.")
    pages = parse_sources(sources)
    document = json.loads((work / "ink-cache.json").read_text(encoding="utf-8"))
    cache = document["items"]
    check_cache(cache, pages)
    options = {"size_factor": args.size_factor, "density": args.density}
    placed, scale = layout(pages, cache, args.seed, args.margin_mm, **options)
    checked = [args.seed]
    for seed in range(args.seed + 1, args.seed + args.check_seeds + 1):
        try:
            layout(pages, cache, seed, args.margin_mm, **options)
        except FitError as exc:
            raise FitError(f"Geometry check failed for seed {seed}. {exc}") from exc
        checked.append(seed)
    report = {
        "seed": args.seed,
        "checked_seeds": checked,
        "margin_mm": args.margin_mm,
        "size_factor": scale,
        "density": placed[0].density if placed else None,
        "sources": [str(p.name) for p in sources],
        "recognition_warnings": [
            {"page": n, "line": x.ink.text, "read": x.ink.item.get("guess", "")}
            for n, page in enumerate(placed, 1) for x in page.ink
            if x.ink.item.get("misread", x.ink.item.get("cer"))
        ],
        "quality": quality(placed, document.get("unchecked") or []),
        "pages": [
            {
                "diagrams_mm": page.diagrams,
                "blocks": [
                    {
                        "kind": block.kind,
                        "id": block.id,
                        "role": block.role,
                        "task": block.task,
                        "figure": vars(block.figure) if block.figure else None,
                    }
                    for block in blocks
                ],
                "rows": page.rows,
            }
            for blocks, page in zip(pages, placed)
        ],
    }
    flagged = report["quality"]["flagged"]

    def announce(sheets):
        where = f" work/{sheets[0]}" if sheets else ""
        print(f"{len(placed)} A4 pages. Geometry checked for seeds {checked}. "
              f"Text lines read differently: {len(report['recognition_warnings'])}. "
              f"Fragments to look at{where}: {len(flagged)} {report['quality']['summary']}")

    if args.check_only:
        write_report(work / "layout-check.json", report)
        announce([])
        return
    stage = work / f"render-{args.seed}"
    stage.mkdir(exist_ok=True)
    draw(placed, stage)
    verify_exports(stage, placed)
    files = ["pages.pdf", *(f"page{n}.{ext}" for n in range(1, len(placed) + 1) for ext in ("png", "pdf", "svg"))]
    # Publish one complete directory. An interrupted copy leaves the
    # previous output untouched and a retry is still possible. The report and the
    # review sheets describe the published pages only: they replace the earlier
    # ones once output/ is there, so that a failed export keeps them as they were.
    with TemporaryDirectory(prefix=".publish-", dir=work) as temporary:
        ready = Path(temporary)
        (ready / "output").mkdir()
        (ready / "sheets").mkdir()
        sheets = review_sheets(stage, placed, ready / "sheets")
        for file in files:
            shutil.copy2(stage / file, ready / "output" / file)
        (ready / "output").rename(output)
        write_report(work / "layout-report.json", report)
        for old in work.glob("review-sheet*.png"):
            old.unlink()
        for name in sheets:
            (ready / "sheets" / name).replace(work / name)
    announce(sheets)


if __name__ == "__main__":
    main()
