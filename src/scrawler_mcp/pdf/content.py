"""Normalize local PDF text and collect review decisions.

Copyright 2026 Scrawler MCP contributors.
"""

import json
import re
import unicodedata
from collections.abc import Iterable
from copy import deepcopy
from hashlib import sha256
from math import isfinite
from pathlib import Path
from string import ascii_letters, digits
from typing import Never, TypeGuard

from scrawler_mcp.pdf.extract import Record, save_review_crop
from scrawler_mcp.source import parse_row

MAX_IDENTIFIER_LENGTH = 2
BOX_COORDINATES = 4
REVIEW_NAME = "pdf-review.json"
REVIEW_VERSION = 1
PLAIN_CHARS = frozenset(
    ascii_letters
    + digits
    + " {}^_=)(-+,|&/.[]<*:!>;?\"#$%'@\\~§«°·»½éóΔαβδλμπρτφ"
    "ЁАБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЫЭЮЯ"
    "абвгдежзийклмнопрстуфхцчшщъыьэюяёі—“„•₀₁₂ₓₜ№←↑→↓↔↻⇒⇔∀∃∈√∞\u2228≈≠≤①②③④⑤⑥⑦⑧⑩⑭⑱○♥✓"
)
# The site model's text vocabulary differs from the formula model's
# glyph set.
TYPOGRAPHY = str.maketrans({
    "\u00a0": " ",
    "\u202f": " ",
    "\N{HYPHEN}": "-",
    "\N{NON-BREAKING HYPHEN}": "-",
    "\N{EN DASH}": "—",
    "“": '"',
    "”": '"',
    "„": '"',
    "\N{LEFT SINGLE QUOTATION MARK}": "'",
    "\N{RIGHT SINGLE QUOTATION MARK}": "'",
    "…": "...",
    "ﬀ": "ff",
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
})
GREEK = dict(
    zip(
        "αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩ",
        [
            "alpha",
            "beta",
            "gamma",
            "delta",
            "epsilon",
            "zeta",
            "eta",
            "theta",
            "iota",
            "kappa",
            "lambda",
            "mu",
            "nu",
            "xi",
            "pi",
            "rho",
            "sigma",
            "tau",
            "upsilon",
            "phi",
            "chi",
            "psi",
            "omega",
            "Gamma",
            "Delta",
            "Theta",
            "Lambda",
            "Xi",
            "Pi",
            "Sigma",
            "Phi",
            "Psi",
            "Omega",
        ],
        strict=True,
    )
)
SYMBOLS = {
    **{char: "\\" + name + " " for char, name in GREEK.items()},
    "±": r"\pm ",
    "∓": r"\mp ",
    "\N{MULTIPLICATION SIGN}": r"\times ",
    "÷": r"\div ",
    "⋅": r"\cdot ",
    "·": r"\cdot ",
    "∙": r"\cdot ",
    "∞": r"\infty ",
    "≠": r"\ne ",
    "≤": r"\le ",
    "≥": r"\ge ",
    "≈": r"\approx ",
    "\N{MINUS SIGN}": "-",
    "\N{PRIME}": "'",
    "→": r"\to ",
    "∈": r"\in ",
    "∉": r"\notin ",
}
SUPERSCRIPTS = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ", "0123456789+-=()n", strict=True))
SUBSCRIPTS = dict(
    zip(
        "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ",
        "0123456789+-=()aehijklmnoprstuvx",
        strict=True,
    )
)
FUNCTIONS = "arcsin|arccos|arctan|sin|cos|tan|cot|exp|ln|log|Re|Im"
OPERATOR = r"[+\-\u2212±∓\u00d7÷⋅·∙=≠<>≤≥≈/→∈∉]"
SUFFIX = "".join(SUPERSCRIPTS) + "".join(SUBSCRIPTS) + "°\u2032"
ATOM = (
    rf"(?:{FUNCTIONS}|[A-Za-z{''.join(GREEK)}∞]|"
    r"[0-9]+(?:[.,][0-9]+)?|[()\[\]|])"
)
CHAIN = rf"(?:{ATOM}[{SUFFIX}']*)+"
INLINE_MATH = re.compile(
    rf"(?<![\w./@])(?:[+\-\u2212±∓]\s*)?(?:(?:{FUNCTIONS})[ ]+)?{CHAIN}"
    rf"(?:\s*{OPERATOR}\s*(?:[+\-\u2212±∓]\s*)?{CHAIN})*(?![\w/@]|\.[\w])"
)
SCRIPT_RUN = re.compile(
    rf"([{''.join(SUPERSCRIPTS)}]+)|([{''.join(SUBSCRIPTS)}]+)"
)
STRONG_FORMULA = re.compile(
    rf"[{''.join(SYMBOLS)}{SUFFIX}=<>+]|(?:{FUNCTIONS})(?:\(| )"
)
FLAT_MATH = re.compile(
    r"[=+^_±∓\u00d7÷⋅∙≠≤≥≈\u2212∫∮∂√∑∏∈∉∇∞→]|[\u2070-\u209f]"
)
DELIMITER = re.compile(r"(?<!\\)\$")
TEX_TOKEN = re.compile(r"\\(?:[A-Za-z]+|.)|[{}%]")
ALWAYS_AMBIGUOUS = frozenset("√∛∜∫∬∭∮∯∰∑∏½¼¾⅐⅑⅒⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞")


def _math_replacement(match: re.Match[str]) -> str:
    value = match[0]
    if not STRONG_FORMULA.search(value):
        return value
    # Never typeset arbitrary Latin words that happened to be consumed
    # as adjacent variables.
    words = re.findall(r"[A-Za-z]+", value)
    if any(
        len(word) > MAX_IDENTIFIER_LENGTH and not re.fullmatch(FUNCTIONS, word)
        for word in words
    ):
        return value
    if not _balanced(value, {"(": ")", "[": "]"}):
        return value
    if len(re.findall(r"\|", value)) % 2:
        return value
    if not any(char.isalnum() or char == "∞" for char in value):
        return value
    value = "".join(SYMBOLS.get(char, char) for char in value)
    value = re.sub(
        rf"\b({FUNCTIONS})(?=[( ])",
        lambda found: (
            r"\operatorname{" + found[1] + r"}\,"
            if found[1] in {"Re", "Im"}
            else "\\" + found[1] + " "
        ),
        value,
    )
    value = SCRIPT_RUN.sub(
        lambda found: (
            "^{" + "".join(SUPERSCRIPTS[char] for char in found[1]) + "}"
            if found[1]
            else "_{" + "".join(SUBSCRIPTS[char] for char in found[2]) + "}"
        ),
        value,
    )
    return "$" + value.replace("°", r"^{\circ}").strip() + "$"


def _balanced(text: Iterable[str], pairs: dict[str, str]) -> bool:
    stack = []
    for token in text:
        if token in pairs:
            stack.append(pairs[token])
        elif token in pairs.values() and (not stack or stack.pop() != token):
            return False
    return not stack


def _normalize(text: str, *, math: bool = False) -> str:
    lines = unicodedata.normalize("NFC", text).splitlines()
    rows = []
    for original in lines:
        line = original
        if not math:
            line = line.translate(TYPOGRAPHY).replace("$", r"\$")
            line = INLINE_MATH.sub(_math_replacement, line)
        rows.append(" ".join(line.split()))
    return "\n".join(rows).strip()


def _text_errors(text: str, *, check_flattened: bool) -> list[str]:
    errors = []
    if not text:
        return ["Empty text region"]
    for line in filter(None, text.splitlines()):
        segments = DELIMITER.split(line)
        if len(segments) % 2 == 0:
            errors.append("A row has an unclosed $…$ formula")
            continue
        for segment in segments[1::2]:
            tokens = [match[0] for match in TEX_TOKEN.finditer(segment)]
            if (
                not segment.strip()
                or not _balanced(tokens, {"{": "}"})
                or "%" in tokens
            ):
                errors.append(
                    "Write a complete LaTeX formula inside each $…$ pair"
                )
        plain = " ".join(segments[::2])
        if check_flattened and (
            FLAT_MATH.search(plain) or ALWAYS_AMBIGUOUS.intersection(plain)
        ):
            errors.append(
                "Possible formula lost its structure; transcribe the "
                "whole expression as LaTeX"
            )
        unsupported = sorted(set(plain) - PLAIN_CHARS)
        if unsupported:
            errors.append(
                (
                    "Text contains characters unsupported by the "
                    "handwriting model: "
                )
                + repr("".join(unsupported))
            )
        # parse_row controls formula splitting and special commands. The
        # separate dollar check also handles old parsers.
        try:
            parse_row(line.replace(r"\$", "DOLLAR"))
        except ValueError as exc:
            errors.append(str(exc))
    return list(dict.fromkeys(errors))


def _json_text(data: object) -> str:
    return (
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            msg = f"Duplicate JSON key in PDF review: {key!r}"
            raise ValueError(msg)
        result[key] = value
    return result


def _bad_constant(value: str) -> Never:
    msg = f"Invalid JSON constant in PDF review: {value}"
    raise ValueError(msg)


def _keys(data: object, expected: set[str], label: str) -> Record:
    if not _is_record(data) or set(data) != expected:
        msg = f"{label} must contain exactly: {', '.join(sorted(expected))}"
        raise ValueError(msg)
    return data


def _reference(extracted: Record) -> str:
    payload = json.dumps(
        extracted, ensure_ascii=False, sort_keys=True, allow_nan=False
    )
    return sha256(payload.encode("utf-8")).hexdigest()


def _crop(work: Path, page: Record, item: Record) -> str | None:
    if not page.get("crop"):
        return None

    return save_review_crop(work, page, item, item["id"])


def _draft_page(page: Record, work: Path) -> Record:
    refs = []
    pending = {}
    for item in page["items"]:
        ref = {key: item[key] for key in ("id", "kind", "bbox")}
        if item["kind"] == "text":
            ref["extracted"] = item["extracted_text"]
            ref["proposed"] = item["text"]
        elif item.get("file"):
            ref["file"] = item["file"]
        if item["review_reasons"]:
            pending[item["id"]] = None
            ref["reasons"] = item["review_reasons"]
            ref["crop"] = (
                item.get("crop")
                or item.get("file")
                or _crop(work, page, item)
                or page.get("crop")
            )
            item["crop"] = ref["crop"]
        if item.get("kind_ambiguous"):
            ref["kind_ambiguous"] = True
        refs.append(ref)
    return {
        "page": page["page"],
        "crop": page.get("crop"),
        "reasons": page["review_reasons"],
        "items": refs,
        "confirmed": False,
        "order": [item["id"] for item in refs],
        "corrections": pending,
        "additions": [],
    }


def _edited_text(value: object, label: str) -> str:
    match value:
        case str():
            value = _normalize(value, math=True)
        case _:
            msg = f"{label} text must be a string"
            raise ValueError(msg)
    errors = _text_errors(value, check_flattened=False)
    if errors:
        msg = f"{label}: {'; '.join(errors)}"
        raise ValueError(msg)
    return value


def _is_record(value: object) -> TypeGuard[Record]:
    return isinstance(value, dict) and all(isinstance(k, str) for k in value)


def _review_item(value: object, label: str) -> Record:
    if _is_record(value):
        kind = value.get("kind")
        if isinstance(kind, str) and kind in {"text", "figure"}:
            return value
    msg = f"{label} needs kind=text or kind=figure"
    raise ValueError(msg)


def _valid_bounds(value: object) -> TypeGuard[list[float]]:
    return (
        isinstance(value, list)
        and len(value) == BOX_COORDINATES
        and all(
            isinstance(coordinate, (int, float))
            and not isinstance(coordinate, bool)
            and isfinite(coordinate)
            for coordinate in value
        )
    )


def _apply_correction(
    item: Record, correction: object, page: Record, work: Path
) -> None:
    label = f"PDF review correction {item['id']}"
    correction = _review_item(correction, label)
    kind = correction["kind"]
    _keys(correction, {"kind", "text"} if kind == "text" else {"kind"}, label)
    if kind != item["kind"] and not item.get("kind_ambiguous"):
        msg = f"{label} cannot change a confirmed region type"
        raise ValueError(msg)
    if kind == "text":
        item["text"] = _edited_text(correction["text"], label)
        item.pop("file", None)
    else:
        item.pop("text", None)
        item["file"] = (
            item.get("file") or item.get("crop") or _crop(work, page, item)
        )
        if item["file"] in {None, ""}:
            msg = f"{label} has no figure crop"
            raise ValueError(msg)
    item.update(kind=kind, reviewed=True)


def _addition(value: object, page: Record, work: Path) -> Record:
    label = f"PDF review addition on page {page['page']}"
    value = _review_item(value, label)
    kind = value["kind"]
    expected = (
        {"id", "kind", "bbox", "text"}
        if kind == "text"
        else {"id", "kind", "bbox"}
    )
    _keys(value, expected, label)
    item_id = value["id"]
    if not isinstance(item_id, str) or not re.fullmatch(
        rf"p{page['page']:03d}-a[0-9]{{3,}}", item_id
    ):
        msg = f"{label} needs an ID such as p{page['page']:03d}-a001"
        raise ValueError(msg)
    bbox = value["bbox"]
    if not _valid_bounds(bbox):
        msg = f"{label} needs four finite bbox coordinates"
        raise ValueError(msg)
    if not (
        0 <= bbox[0] < bbox[2] <= page["width"]
        and 0 <= bbox[1] < bbox[3] <= page["height"]
    ):
        msg = f"{label} bbox is outside the PDF page or has zero area"
        raise ValueError(msg)
    item: Record = {
        **value,
        "source": "review",
        "reviewed": True,
        "review_reasons": [],
    }
    if kind == "text":
        item["text"] = _edited_text(value["text"], label)
    else:
        item["file"] = _crop(work, page, item)
        if item["file"] in {None, ""}:
            msg = f"{label} has no figure crop"
            raise ValueError(msg)
    return item


def _apply_review(
    review: Record, draft: Record, pages: dict[int, Record], work: Path
) -> None:
    _keys(review, set(draft), "PDF review")
    if (
        type(review["version"]) is not int
        or review["version"] != REVIEW_VERSION
    ):
        msg = "Unsupported PDF review version"
        raise ValueError(msg)
    if review["source_fingerprint"] != draft["source_fingerprint"]:
        msg = "PDF review belongs to a different source extraction"
        raise ValueError(msg)
    if not isinstance(review["pages"], list) or len(review["pages"]) != len(
        draft["pages"]
    ):
        msg = "PDF review must include every page listed in the draft"
        raise ValueError(msg)
    for record, initial in zip(review["pages"], draft["pages"], strict=True):
        _review_page(record, initial, pages, work)


def _review_page(
    record: object, initial: Record, pages: dict[int, Record], work: Path
) -> None:
    page_number = initial["page"]
    label = f"PDF review page {page_number}"
    record = _keys(record, set(initial), label)
    for fixed in ("page", "crop", "reasons", "items"):
        if _json_text(record[fixed]) != _json_text(initial[fixed]):
            msg = f"{label} may not change {fixed}"
            raise ValueError(msg)
    if record["confirmed"] is not True:
        msg = (
            f"{label} requires confirmed=true after checking completeness "
            "and reading order"
        )
        raise ValueError(msg)
    page = pages[page_number]
    items = {item["id"]: item for item in page["items"]}
    corrections = record["corrections"]
    if not isinstance(corrections, dict) or not set(
        initial["corrections"]
    ) <= set(corrections) <= set(items):
        msg = (
            f"{label} corrections must cover all flagged regions and use "
            "only IDs on this page"
        )
        raise ValueError(msg)
    for item_id, correction in corrections.items():
        _apply_correction(items[item_id], correction, page, work)
    additions = record["additions"]
    if not isinstance(additions, list) or (
        additions and not page["review_reasons"]
    ):
        msg = (
            f"{label} allows additions only when the extraction flagged the "
            "page itself"
        )
        raise ValueError(msg)
    for addition in additions:
        item = _addition(addition, page, work)
        if item["id"] in items or any(
            item["bbox"] == other["bbox"] for other in items.values()
        ):
            msg = f"{label} has a duplicate addition: {item['id']}"
            raise ValueError(msg)
        items[item["id"]] = item
    order = record["order"]
    if (
        not isinstance(order, list)
        or len(order) != len(items)
        or not all(isinstance(item_id, str) for item_id in order)
        or set(order) != set(items)
    ):
        msg = f"{label} order must list every item on the page exactly once"
        raise ValueError(msg)
    page["items"] = [items[item_id] for item_id in order]
    page["reviewed"] = True


def _normalize_items(page: Record) -> None:
    page.setdefault("review_reasons", [])
    for index, item in enumerate(page["items"], 1):
        item["id"] = f"p{page['page']:03d}-i{index:03d}"
        reasons = item.setdefault("review_reasons", [])
        if item["kind"] == "text":
            item["extracted_text"] = item["text"]
            item["text"] = _normalize(item["text"])
            reasons.extend(_text_errors(item["text"], check_flattened=True))
        if item.get("kind_ambiguous") and not reasons:
            reasons.append("Check whether the region is text or a figure")
        item["review_reasons"] = list(dict.fromkeys(reasons))


def prepare_content(
    extracted: Record, work: Path, review_file: Path | None = None
) -> Record:
    """Normalize extracted text and apply reviewed corrections.

    Returns:
        The draft or reviewed content and review status.

    Raises:
        ValueError: The review does not match the extracted content.

    """
    content = deepcopy(extracted)
    flagged = []
    for page in content["pages"]:
        _normalize_items(page)
        if page["review_reasons"] or any(
            item["review_reasons"] for item in page["items"]
        ):
            flagged.append(_draft_page(page, work))
    if extracted.get("review_required") and not flagged:
        msg = (
            "PDF extraction requested review without identifying any pages "
            "or regions"
        )
        raise ValueError(msg)
    content["review_required"] = bool(flagged)
    if not flagged and review_file is None:
        return content
    draft = {
        "version": REVIEW_VERSION,
        "source_fingerprint": _reference(extracted),
        "pages": flagged,
    }
    if flagged:
        draft_path = work / REVIEW_NAME
        if not draft_path.exists():
            draft_path.write_text(_json_text(draft), encoding="utf-8")
        content["review_file"] = REVIEW_NAME
    if review_file is not None:
        review = json.loads(
            review_file.read_text(encoding="utf-8-sig"),
            object_pairs_hook=_strict_object,
            parse_constant=_bad_constant,
        )
        _apply_review(
            review,
            draft,
            {page["page"]: page for page in content["pages"]},
            work,
        )
        content["review_required"] = False
    return content
