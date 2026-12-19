"""Conservative PDF text normalization and local review before ink generation."""

from copy import deepcopy
from datetime import datetime
from hashlib import sha256
from itertools import count
import json
from math import isfinite
from pathlib import Path
import re
from string import ascii_letters, digits
import unicodedata

from source import parse_row


REVIEW_NAME = "pdf-review.json"
REVIEW_VERSION = 1
PLAIN_CHARS = frozenset(ascii_letters + digits +
    ' {}^_=)(-+,|&/.[]<*:!>;?"#$%\'@\\~§«°·»½éóΔαβδλμπρτφЁАБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЫЭЮЯ'
    'абвгдежзийклмнопрстуфхцчшщъыьэюяёі—“„•₀₁₂ₓₜ№←↑→↓↔↻⇒⇔∀∃∈√∞∨≈≠≤①②③④⑤⑥⑦⑧⑩⑭⑱○♥✓')
# The site model's text vocabulary differs from the formula model's glyph set.
TYPOGRAPHY = str.maketrans({
    "\u00a0": " ", "\u202f": " ", "‐": "-", "‑": "-", "–": "—", "“": '"', "”": '"', "„": '"',
    "‘": "'", "’": "'", "…": "...", "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl",
})
GREEK = dict(zip("αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩ", (
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi pi rho sigma tau upsilon "
    "phi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Phi Psi Omega"
).split()))
SYMBOLS = {
    **{char: "\\" + name + " " for char, name in GREEK.items()},
    "±": r"\pm ", "∓": r"\mp ", "×": r"\times ", "÷": r"\div ", "⋅": r"\cdot ", "·": r"\cdot ",
    "∙": r"\cdot ", "∞": r"\infty ", "≠": r"\ne ", "≤": r"\le ", "≥": r"\ge ", "≈": r"\approx ",
    "−": "-", "′": "'", "→": r"\to ", "∈": r"\in ", "∉": r"\notin ",
}
SUPERSCRIPTS = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿ", "0123456789+-=()n"))
SUBSCRIPTS = dict(zip("₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ", "0123456789+-=()aehijklmnoprstuvx"))
FUNCTIONS = "arcsin|arccos|arctan|sin|cos|tan|cot|exp|ln|log|Re|Im"
OPERATOR = r"[+\-−±∓×÷⋅·∙=≠<>≤≥≈/→∈∉]"
SUFFIX = "".join(SUPERSCRIPTS) + "".join(SUBSCRIPTS) + "°′"
ATOM = rf"(?:{FUNCTIONS}|[A-Za-z{''.join(GREEK)}∞]|[0-9]+(?:[.,][0-9]+)?|[()\[\]|])"
CHAIN = rf"(?:{ATOM}[{SUFFIX}']*)+"
# One operand with its sign and function name, as in "sin x" or "-cos x". The chain is atomic: without that,
# a long run of letters is split into atoms in exponentially many ways before a match is given up.
LINK = rf"(?:[+\-−±∓]\s*)?(?:(?:{FUNCTIONS})[ ]+)?(?>{CHAIN})"
# A chain does not start right after ^ or _: the flat "x^2" is left to the review instead of "x^$2$".
INLINE_MATH = re.compile(rf"(?<![\w./@^_]){LINK}(?:\s*{OPERATOR}\s*{LINK})*(?![\w/@]|\.[\w])")
SCRIPT_RUN = re.compile(rf"([{''.join(SUPERSCRIPTS)}]+)|([{''.join(SUBSCRIPTS)}]+)")
STRONG_FORMULA = re.compile(rf"[{''.join(SYMBOLS)}{SUFFIX}=<>+]|(?:{FUNCTIONS})(?:\(| )")
# A function name that the LaTeX replacement left as plain letters, as the last word of "sin x = cos".
BARE_FUNCTION = re.compile(rf"(?<![\\A-Za-z{{])(?:{FUNCTIONS})(?![A-Za-z])")
SIGNS = "+-−±∓"
# A match that starts with a sign right after such a character continues an expression to the left, as the
# "+ y" of "x^2 + y^2" continues "x^2".
FRAGMENT_LEFT = re.compile(rf"[A-Za-z0-9)\]{''.join(GREEK)}{SUFFIX}]$")
FLAT_MATH = re.compile(r"[=+^_±∓×÷⋅∙≠≤≥≈−∫∮∂√∑∏∈∉∇∞→]|[\u2070-\u209f]")
DELIMITER = re.compile(r"(?<!\\)\$")
TEX_TOKEN = re.compile(r"\\(?:[A-Za-z]+|.)|[{}%]")
ALWAYS_AMBIGUOUS = frozenset("√∛∜∫∬∭∮∯∰∑∏½¼¾⅐⅑⅒⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞")


def _math_replacement(match):
    value = match[0]
    # A sign that continues an expression to the left, as the "+ y" of "x^2 + y^2", is no formula of its own.
    if value[0] in SIGNS and FRAGMENT_LEFT.search(match.string[:match.start()].rstrip()):
        return value
    if not STRONG_FORMULA.search(value):
        return value
    # Never typeset arbitrary Latin words that happened to be consumed as adjacent variables.
    words = re.findall(r"[A-Za-z]+", value)
    if any(len(word) > 2 and not re.fullmatch(FUNCTIONS, word) for word in words):
        return value
    if not _balanced(value, {"(": ")", "[": "]"}):
        return value
    if len(re.findall(r"\|", value)) % 2:
        return value
    if not any(char.isalnum() or char == "∞" for char in value):
        return value
    value = "".join(SYMBOLS.get(char, char) for char in value)
    value = re.sub(rf"\b({FUNCTIONS})(?=[( ])", lambda found: (
        r"\operatorname{" + found[1] + r"}\," if found[1] in ("Re", "Im") else "\\" + found[1] + " "
    ), value)
    if BARE_FUNCTION.search(value):
        return match[0]  # typeset as letters, "cos" would read as c·o·s: leave the text to the review
    value = SCRIPT_RUN.sub(lambda found: (
        "^{" + "".join(SUPERSCRIPTS[char] for char in found[1]) + "}" if found[1]
        else "_{" + "".join(SUBSCRIPTS[char] for char in found[2]) + "}"
    ), value)
    return "$" + value.replace("°", r"^{\circ}").strip() + "$"


def _balanced(text, pairs):
    stack = []
    for token in text:
        if token in pairs:
            stack.append(pairs[token])
        elif token in pairs.values() and (not stack or stack.pop() != token):
            return False
    return not stack


def _normalize(text, math=False):
    lines = unicodedata.normalize("NFC", text).splitlines()
    rows = []
    for line in lines:
        if not math:
            line = line.translate(TYPOGRAPHY).replace("$", r"\$")
            line = INLINE_MATH.sub(_math_replacement, line)
        rows.append(" ".join(line.split()))
    return "\n".join(rows).strip()


def _text_errors(text, *, check_flattened):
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
            if not segment.strip() or not _balanced(tokens, {"{": "}"}) or "%" in tokens:
                errors.append("Write a complete LaTeX formula inside each $…$ pair")
        plain = " ".join(segments[::2])
        if check_flattened and (FLAT_MATH.search(plain) or ALWAYS_AMBIGUOUS.intersection(plain)):
            errors.append("Possible formula lost its structure; transcribe the whole expression as LaTeX")
        unsupported = sorted(set(plain) - PLAIN_CHARS)
        if unsupported:
            errors.append("Text contains characters unsupported by the handwriting model: " + repr("".join(unsupported)))
        # parse_row controls formula splitting and special commands. The separate dollar check also handles old parsers.
        try:
            parse_row(line.replace(r"\$", "DOLLAR"))
        except ValueError as exc:
            errors.append(str(exc))
    return list(dict.fromkeys(errors))


def _json_text(data):
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key in PDF review: {key!r}")
        result[key] = value
    return result


def _bad_constant(value):
    raise ValueError(f"Invalid JSON constant in PDF review: {value}")


def _keys(data, expected, label):
    if not isinstance(data, dict) or set(data) != expected:
        raise ValueError(f"{label} must contain exactly: {', '.join(sorted(expected))}")


def _reference(extracted):
    payload = json.dumps(extracted, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return sha256(payload.encode("utf-8")).hexdigest()


def _crop(work, page, item):
    if not page.get("crop"):
        return None
    from pdf_extract import save_review_crop

    return save_review_crop(work, page, item, item["id"])


def _draft_page(page, work):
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
            ref["crop"] = item.get("crop") or item.get("file") or _crop(work, page, item) or page.get("crop")
            item["crop"] = ref["crop"]
        if item.get("kind_ambiguous"):
            ref["kind_ambiguous"] = True
        refs.append(ref)
    return {
        "page": page["page"], "crop": page.get("crop"), "reasons": page["review_reasons"], "items": refs,
        "confirmed": False, "order": [item["id"] for item in refs], "corrections": pending, "additions": [],
    }


def _edited_text(value, label):
    if not isinstance(value, str):
        raise ValueError(f"{label} text must be a string")
    value = _normalize(value, math=True)
    errors = _text_errors(value, check_flattened=False)
    if errors:
        raise ValueError(f"{label}: {'; '.join(errors)}")
    return value


def _apply_correction(item, correction, page, work):
    label = f"PDF review correction {item['id']}"
    if not isinstance(correction, dict) or correction.get("kind") not in ("text", "figure"):
        raise ValueError(f"{label} needs kind=text or kind=figure")
    kind = correction["kind"]
    _keys(correction, {"kind", "text"} if kind == "text" else {"kind"}, label)
    if kind != item["kind"] and not item.get("kind_ambiguous"):
        raise ValueError(f"{label} cannot change a confirmed region type")
    if kind == "text":
        item["text"] = _edited_text(correction["text"], label)
        item.pop("file", None)
    else:
        item.pop("text", None)
        item["file"] = item.get("file") or item.get("crop") or _crop(work, page, item)
        if not item["file"]:
            raise ValueError(f"{label} has no figure crop")
    item.update(kind=kind, reviewed=True)


def _addition(value, page, work):
    label = f"PDF review addition on page {page['page']}"
    if not isinstance(value, dict) or value.get("kind") not in ("text", "figure"):
        raise ValueError(f"{label} needs kind=text or kind=figure")
    kind = value["kind"]
    expected = {"id", "kind", "bbox", "text"} if kind == "text" else {"id", "kind", "bbox"}
    _keys(value, expected, label)
    item_id = value["id"]
    if not isinstance(item_id, str) or not re.fullmatch(rf"p{page['page']:03d}-a[0-9]{{3,}}", item_id):
        raise ValueError(f"{label} needs an ID such as p{page['page']:03d}-a001")
    bbox = value["bbox"]
    if not isinstance(bbox, list) or len(bbox) != 4 or any(
        type(coordinate) not in (int, float) or not isfinite(coordinate) for coordinate in bbox
    ):
        raise ValueError(f"{label} needs four finite bbox coordinates")
    if not (0 <= bbox[0] < bbox[2] <= page["width"] and 0 <= bbox[1] < bbox[3] <= page["height"]):
        raise ValueError(f"{label} bbox is outside the PDF page or has zero area")
    item = {**value, "source": "review", "reviewed": True, "review_reasons": []}
    if kind == "text":
        item["text"] = _edited_text(value["text"], label)
    else:
        item["file"] = _crop(work, page, item)
        if not item["file"]:
            raise ValueError(f"{label} has no figure crop")
    return item


def _apply_review(review, draft, pages, work):
    _keys(review, set(draft), "PDF review")
    if type(review["version"]) is not int or review["version"] != REVIEW_VERSION:
        raise ValueError("Unsupported PDF review version")
    if review["source_fingerprint"] != draft["source_fingerprint"]:
        raise ValueError("PDF review belongs to a different source extraction")
    if not isinstance(review["pages"], list) or len(review["pages"]) != len(draft["pages"]):
        raise ValueError("PDF review must include every page listed in the draft")
    for record, initial in zip(review["pages"], draft["pages"]):
        page_number = initial["page"]
        label = f"PDF review page {page_number}"
        _keys(record, set(initial), label)
        for fixed in ("page", "crop", "reasons", "items"):
            if _json_text(record[fixed]) != _json_text(initial[fixed]):
                raise ValueError(f"{label} may not change {fixed}")
        if record["confirmed"] is not True:
            raise ValueError(f"{label} requires confirmed=true after checking completeness and reading order")
        page = pages[page_number]
        items = {item["id"]: item for item in page["items"]}
        corrections = record["corrections"]
        if not isinstance(corrections, dict) or not set(initial["corrections"]) <= set(corrections) <= set(items):
            raise ValueError(f"{label} corrections must cover all flagged regions and use only IDs on this page")
        for item_id, correction in corrections.items():
            _apply_correction(items[item_id], correction, page, work)
        additions = record["additions"]
        if not isinstance(additions, list) or (additions and not page["review_reasons"]):
            raise ValueError(f"{label} allows additions only when the extraction flagged the page itself")
        for addition in additions:
            item = _addition(addition, page, work)
            if item["id"] in items or any(item["bbox"] == other["bbox"] for other in items.values()):
                raise ValueError(f"{label} has a duplicate addition: {item['id']}")
            items[item["id"]] = item
        order = record["order"]
        if (not isinstance(order, list) or len(order) != len(items) or
            not all(isinstance(item_id, str) for item_id in order) or set(order) != set(items)):
            raise ValueError(f"{label} order must list every item on the page exactly once")
        page["items"] = [items[item_id] for item_id in order]
        page["reviewed"] = True


def _store_draft(draft, work):
    """Write the review draft. A draft of another extraction is kept beside it under a time label."""
    path = work / REVIEW_NAME
    if path.exists():
        try:
            previous = json.loads(path.read_text(encoding="utf-8-sig"))
        except ValueError:
            return  # not readable: the file is reported when it is given back as a review
        if isinstance(previous, dict) and previous.get("source_fingerprint") == draft["source_fingerprint"]:
            return  # the same extraction: the filled draft in progress is kept
        label = f"{path.stem}-{datetime.now():%Y%m%d-%H%M%S-%f}"
        archive, number = path.with_name(f"{label}{path.suffix}"), count(1)
        while archive.exists():
            archive = path.with_name(f"{label}_{next(number)}{path.suffix}")
        path.replace(archive)
    path.write_text(_json_text(draft), encoding="utf-8")


def prepare_content(extracted: dict, work: Path, review_file: Path | None = None) -> dict:
    """Normalize extracted text and require explicit decisions for uncertain regions."""
    content = deepcopy(extracted)
    flagged = []
    for page in content["pages"]:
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
        if page["review_reasons"] or any(item["review_reasons"] for item in page["items"]):
            flagged.append(_draft_page(page, work))
    if extracted.get("review_required") and not flagged:
        raise ValueError("PDF extraction requested review without identifying any pages or regions")
    content["review_required"] = bool(flagged)
    if not flagged and review_file is None:
        return content
    draft = {"version": REVIEW_VERSION, "source_fingerprint": _reference(extracted), "pages": flagged}
    review = None
    if review_file is not None:
        # Read before a stale draft at the same path is archived and replaced.
        review = json.loads(review_file.read_text(encoding="utf-8-sig"), object_pairs_hook=_strict_object,
                            parse_constant=_bad_constant)
    if flagged:
        _store_draft(draft, work)
        content["review_file"] = REVIEW_NAME
    if review is not None:
        _apply_review(review, draft, {page["page"]: page for page in content["pages"]}, work)
        content["review_required"] = False
    return content
