"""Read marked TXT worksheets and legacy exercise pages.

Service directives describe placement and never appear as ink.

Copyright 2026 Scrawler MCP contributors.
"""

import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from scrawler_mcp.domain.content import Figure, Part, Row
from scrawler_mcp.domain.document import (
    Block,
    BlockRole,
    DiagramEnd,
    DiagramStart,
    Document,
    LegacyBlock,
    LegacyPage,
    LegacyText,
    Page,
)

type Sources = str | Path | Sequence[str | Path]
LONG_FORMULA = 68
MIN_DIAGRAM_HEIGHT = 20
MAX_DIAGRAM_HEIGHT = 150
MARK = re.compile(r"\[diagram:(\d+(?:\.\d+)?)mm\]")
NUMBER = re.compile(r"#\s+([0-9]+(?:\.[0-9]+)*(?:\))?)")
PLAIN_NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)*\)?")
UNAMBIGUOUS_TASK_NUMBER = re.compile(
    r"(?:[0-9]+(?:\.[0-9]+){2,}\)?|[0-9]+(?:\.[0-9]+)*\))"
)
MATH_BREAK = re.compile(r"\\(?:qquad|quad)(?![a-zA-Z])")
COMMENT = re.compile(r"^//\s*(.*)$")
ATTR = re.compile(r"([A-Za-z_]+)=([^=]+)")
TAG = re.compile(r"\([0-9]+\)")
MARKUP_HINT = re.compile(r"\s*//\s*@")
SURROGATE = re.compile(r"[\uD800-\uDFFF]")
ROLE = TypeAdapter(BlockRole)
FIGURE = TypeAdapter(Figure)


def break_math(tex: str, kind: str) -> tuple[str, ...]:
    """Find breaks outside groups, subscripts, and paired delimiters.

    Returns:
        Formula fragments separated at the requested boundaries.

    """
    start = depth = 0
    output = []
    for token in re.finditer(r"\\(?:[A-Za-z]+|.)|[{}()\[\]=]", tex):
        value = token.group()
        if value in {"{", "(", "["}:
            depth += 1
        elif value in {"}", ")", "]"}:
            depth = max(0, depth - 1)
        elif MATH_BREAK.fullmatch(value) and depth == 0 and kind == "space":
            if tex[start : token.start()].strip():
                output.append(tex[start : token.start()].strip())
            start = token.end()
        elif (
            value == "="
            and depth == 0
            and kind == "equals"
            and token.start() > start
        ):
            output.append(tex[start : token.start()].strip())
            start = token.start()
    if tex[start:].strip():
        output.append(tex[start:].strip())
    return tuple(output)


def phrases(text: str, limit: int = 30) -> Iterator[str]:
    """Split prose at sentence and word boundaries.

    Yields:
        Phrases in input order.

    """
    sentences = re.split(r"(?<=[.!?])\s+(?=[\u0410-ЯЁA-Z])", text)
    for sentence in sentences:
        buffer: list[str] = []
        for word in sentence.split():
            if buffer and len(" ".join([*buffer, word])) > limit:
                yield " ".join(buffer)
                buffer = []
            buffer.append(word)
        if buffer:
            yield " ".join(buffer)


def _math_parts(content: str) -> Iterator[Part]:
    content = re.sub(r"\\Re\b", lambda _: r"\operatorname{Re}\,", content)
    if r"\boxed" in content:
        msg = "Remove the answer box from the source."
        raise ValueError(msg)
    for i, tex in enumerate(break_math(content, "space")):
        continuations = (
            break_math(tex, "equals") if len(tex) >= LONG_FORMULA else ()
        )
        yield Part(
            "math",
            tex,
            2.5 if i else 1,
            continuations if len(continuations) > 1 else (),
        )


def parse_row(line: str) -> tuple[Part, ...]:
    """Parse one line of mixed prose and LaTeX.

    Returns:
        Validated text and formula fragments.

    Raises:
        ValueError: The row or a formula is empty or incomplete.

    """
    segments = re.split(r"(?<!\\)\$", line)
    if len(segments) % 2 == 0:
        msg = f"Unclosed LaTeX expression: {line}"
        raise ValueError(msg)
    for position in range(1, len(segments), 2):
        if not MATH_BREAK.sub("", segments[position]).strip():
            msg = f"Empty LaTeX expression: {line}"
            raise ValueError(msg)
        punctuation = re.match(r"^([.,:;!?]+)", segments[position + 1])
        if punctuation:
            segments[position] += punctuation[0]
            segments[position + 1] = segments[position + 1][
                punctuation.end() :
            ]
    parts = []
    for position, content in enumerate(segments):
        if position % 2:
            parts.extend(_math_parts(content))
        else:
            parts.extend(
                Part("text", phrase)
                for phrase in phrases(content.replace(r"\$", "$"))
            )
    if not parts:
        msg = f"Empty row: {line}"
        raise ValueError(msg)
    return tuple(parts)


def number_text(value: str) -> str:
    """Space the dots of a task number for handwriting.

    Returns:
        The corresponding MathJax source.

    """
    return value.replace(".", r"\mkern2.5mu.\mkern2.5mu ")


def is_legacy_marker(line: str) -> bool:
    """Identify a legacy heading, break or diagram marker.

    Returns:
        Whether the line would be interpreted as a directive.

    """
    return line == "---" or line.startswith(("#", "[diagram", "[aside", "[/"))


def _attributes(raw: str, allowed: set[str]) -> dict[str, str]:
    values: dict[str, str] = {}
    for token in raw.split():
        match = ATTR.fullmatch(token)
        if not match:
            msg = f"expected name=value, got {token!r}"
            raise ValueError(msg)
        key, value = match.groups()
        if key not in allowed:
            msg = f"unknown option {key!r}"
            raise ValueError(msg)
        if key in values:
            msg = f"duplicate option {key!r}"
            raise ValueError(msg)
        values[key] = value
    return values


def _figure(raw: str) -> Figure:
    attrs = _attributes(
        raw,
        {
            "id",
            "anchor",
            "after",
            "side",
            "width_pct",
            "height_mm",
            "min_height_mm",
        },
    )
    for required in ("id", "anchor"):
        if required not in attrs:
            msg = f"@figure needs {required}=..."
            raise ValueError(msg)
    if attrs.get("height_mm") == "auto":
        del attrs["height_mm"]
    messages = {
        "after": "after must be task_number or block_start",
        "side": "side must be right, left, or full",
        "width_pct": (
            "width_pct must be 100 for side=full or 5\u201380 for a side "
            "figure"
        ),
        "height_mm": "height_mm must be auto or a positive number",
        "min_height_mm": "min_height_mm must be a non-negative number",
    }
    try:
        return FIGURE.validate_python(attrs, strict=False)
    except ValidationError as exc:
        error = exc.errors()[0]
        if error["loc"] and error["loc"][0] in messages:
            raise ValueError(messages[str(error["loc"][0])]) from None
        raise ValueError(error["msg"].removeprefix("Value error, ")) from None


@dataclass
class _BlockDraft:
    id: str
    role: BlockRole
    task: str
    preserve_lines: bool
    where: str
    rows: list[Row] = field(default_factory=list)


@dataclass
class _PageDraft:
    id: str | None = None
    blocks: dict[str, _BlockDraft] = field(default_factory=dict)
    figures: dict[str, tuple[str, Figure]] = field(default_factory=dict)

    def finish(self) -> Page:
        anchors = {}
        for where, figure in self.figures.values():
            if figure.anchor not in self.blocks:
                msg = (
                    f"{where}: figure {figure.id!r} anchor "
                    f"{figure.anchor!r} must name a block on the same page"
                )
                raise ValueError(msg)
            if figure.anchor in anchors:
                msg = f"{where}: block {figure.anchor!r} already has a figure"
                raise ValueError(msg)
            anchors[figure.anchor] = where, figure

        blocks = []
        for draft in self.blocks.values():
            where, figure = anchors.get(draft.id, (draft.where, None))
            try:
                blocks.append(
                    Block(
                        draft.id,
                        draft.role,
                        tuple(draft.rows),
                        draft.task,
                        figure,
                    )
                )
            except ValidationError as exc:
                error = exc.errors()[0]
                location = draft.where if draft.role == "figure" else where
                message = error["msg"].removeprefix("Value error, ")
                msg = f"{location}: {message}"
                raise ValueError(msg) from None
        return Page(id=self.id, blocks=tuple(blocks))


@dataclass
class _MarkedParser:
    pages: list[_PageDraft] = field(default_factory=list)
    current: _BlockDraft | None = None
    page_ids: set[str] = field(default_factory=set)
    pending_break: bool = False
    page_start: str | None = None

    def page(self) -> _PageDraft:
        if not self.pages:
            self.pages.append(_PageDraft())
        return self.pages[-1]

    def decode_line(self, rest: str) -> str:
        if self.current is None:
            msg = "@line must be declared inside a block"
            raise ValueError(msg)
        try:
            line = json.loads(rest)
        except json.JSONDecodeError as exc:
            msg = f"invalid @line JSON: {exc.msg}"
            raise ValueError(msg) from exc
        if (
            not isinstance(line, str)
            or not line.strip()
            or line.splitlines() != [line]
            or SURROGATE.search(line)
        ):
            msg = "@line needs a non-empty JSON string containing one line"
            raise ValueError(msg)
        return str(line).strip()

    def start_page(self, rest: str, where: str) -> None:
        attrs = _attributes(rest, {"id", "format"})
        if "id" not in attrs:
            msg = "@page needs id=..."
            raise ValueError(msg)
        if "format" not in attrs:
            msg = "@page needs format=A4"
            raise ValueError(msg)
        if attrs["format"] != "A4":
            msg = "only format=A4 is supported"
            raise ValueError(msg)
        if attrs["id"] in self.page_ids:
            msg = f"duplicate page id {attrs['id']!r}"
            raise ValueError(msg)
        if self.current is not None:
            msg = "page marker inside a block"
            raise ValueError(msg)
        if self.pages and self.pages[-1].id is None:
            msg = "@page must precede the first block or figure"
            raise ValueError(msg)
        if self.pages and not self.pages[-1].blocks:
            msg = "empty page before the next @page"
            raise ValueError(msg)
        self.pages.append(_PageDraft(attrs["id"]))
        self.page_start = where
        self.page_ids.add(attrs["id"])

    def start_block(self, rest: str, where: str) -> None:
        attrs = _attributes(rest, {"id", "role", "task", "lines"})
        if self.current is not None:
            msg = "nested @block"
            raise ValueError(msg)
        if "id" not in attrs:
            msg = "@block needs id=..."
            raise ValueError(msg)
        if "role" not in attrs:
            msg = "@block needs role=..."
            raise ValueError(msg)
        try:
            role = ROLE.validate_python(attrs["role"])
        except ValidationError:
            msg = f"unknown block role {attrs['role']!r}"
            raise ValueError(msg) from None
        line_mode = attrs.get("lines", "flow")
        if line_mode not in {"flow", "preserve"}:
            msg = "lines must be flow or preserve"
            raise ValueError(msg)
        if attrs["id"] in self.page().blocks:
            msg = f"duplicate block id {attrs['id']!r}"
            raise ValueError(msg)
        self.current = _BlockDraft(
            attrs["id"],
            role,
            attrs.get("task", ""),
            line_mode == "preserve",
            where,
        )
        self.pending_break = False

    def end_block(self, rest: str) -> None:
        if rest:
            msg = "@endblock takes no options"
            raise ValueError(msg)
        if self.current is None:
            msg = "@endblock without @block"
            raise ValueError(msg)
        if not self.current.rows and self.current.role != "figure":
            msg = f"empty block {self.current.id!r}"
            raise ValueError(msg)
        self.page().blocks[self.current.id] = self.current
        self.current = None
        self.pending_break = False

    def add_figure(self, rest: str, where: str) -> None:
        if self.current is not None:
            msg = "@figure must be declared outside a block"
            raise ValueError(msg)
        figure = _figure(rest)
        if figure.id in self.page().figures:
            msg = f"duplicate figure id {figure.id!r}"
            raise ValueError(msg)
        self.page().figures[figure.id] = (where, figure)

    @staticmethod
    def add_number(line: str, block: _BlockDraft) -> bool:
        first_row = not block.rows
        task = block.task
        explicit = bool(task) and line.rstrip(")") == task.rstrip(")")
        inferred = (
            not task and UNAMBIGUOUS_TASK_NUMBER.fullmatch(line) is not None
        )
        starts_setup = first_row and block.role == "setup"
        if starts_setup and (explicit or inferred):
            block.rows.append(
                Row(
                    (Part("math", number_text(line)),),
                    number=True,
                    break_before=True,
                )
            )
            return True
        if starts_setup and task and UNAMBIGUOUS_TASK_NUMBER.fullmatch(line):
            msg = f"task number {line!r} does not match task={task}"
            raise ValueError(msg)
        return False

    def add_text(self, line: str, *, encoded_line: bool = False) -> None:
        if self.current is None:
            msg = "text outside // @block ... // @endblock"
            raise ValueError(msg)
        if not encoded_line and is_legacy_marker(line):
            msg = "legacy markers cannot be mixed with @block markup"
            raise ValueError(msg)
        previous = self.current.rows[-1] if self.current.rows else None
        if (
            TAG.fullmatch(line)
            and previous
            and not previous.number
            and all(part.kind == "math" for part in previous.parts)
        ):
            if self.current.preserve_lines:
                self.current.rows.append(
                    Row((Part("math", line),), break_before=True)
                )
            else:
                self.current.rows[-1] = replace(
                    previous,
                    parts=(*previous.parts, Part("math", line, 2.5)),
                )
            self.pending_break = False
            return
        if PLAIN_NUMBER.fullmatch(line):
            if self.add_number(line, self.current):
                self.pending_break = False
                return
            parts = (Part("math", line),)
        else:
            parts = parse_row(line)
        start_line = (
            self.current.preserve_lines
            or not previous
            or self.pending_break
            or previous.number
        )
        self.current.rows.append(Row(parts, break_before=start_line))
        self.pending_break = False

    def consume(self, line: str, where: str) -> None:
        if not line:
            if self.current is not None and self.current.rows:
                self.pending_break = True
            return
        comment = COMMENT.match(line)
        if not comment:
            self.add_text(line)
            return
        body = comment[1].strip()
        if not body.startswith("@"):
            return
        command, *args = body.split(maxsplit=1)
        rest = args[0] if args else ""
        match command:
            case "@line":
                self.add_text(self.decode_line(rest), encoded_line=True)
            case "@page":
                self.start_page(rest, where)
            case "@block":
                self.start_block(rest, where)
            case "@endblock":
                self.end_block(rest)
            case "@figure":
                self.add_figure(rest, where)
            case _:
                msg = f"unknown service directive {command!r}"
                raise ValueError(msg)

    def finish(self, path: str | Path) -> Document[Page]:
        if self.current is not None:
            msg = f"{self.current.where}: unclosed block {self.current.id!r}"
            raise ValueError(msg)
        if not self.pages:
            msg = f"{path}: no pages found"
            raise ValueError(msg)
        if not self.pages[-1].blocks:
            where = (
                self.page_start
                or next(iter(self.pages[-1].figures.values()))[0]
            )
            msg = f"{where}: empty final page"
            raise ValueError(msg)
        return Document[Page](
            pages=tuple(draft.finish() for draft in self.pages)
        )


def parse_marked(text: str, path: str | Path) -> Document[Page]:
    """Read marked pages with source locations in diagnostics.

    Returns:
        The ordered pages and resolved anchors.

    Raises:
        ValueError: The markup is inconsistent or incomplete.

    """
    parser = _MarkedParser()
    for line_number, raw in enumerate(text.splitlines(), 1):
        where = f"{path}:{line_number}"
        try:
            parser.consume(raw.strip(), where)
        except ValueError as exc:
            msg = f"{where}: {exc}"
            raise ValueError(msg) from exc
    return parser.finish(path)


@dataclass
class _LegacyParser:
    pages: list[list[LegacyBlock]] = field(default_factory=lambda: [[]])
    rows: list[tuple[Part, ...]] = field(default_factory=list)
    diagram_open: bool = False
    aside_open: bool = False

    def flush(self) -> None:
        if self.rows:
            self.pages[-1].append(
                LegacyText(
                    "body",
                    tuple(Row(parts) for parts in self.rows),
                    aside=self.aside_open,
                )
            )
            self.rows.clear()

    def marker(self, line: str) -> None:
        if match := MARK.fullmatch(line):
            self.flush()
            height = float(match[1])
            if (
                self.diagram_open
                or self.aside_open
                or not MIN_DIAGRAM_HEIGHT <= height <= MAX_DIAGRAM_HEIGHT
            ):
                msg = (
                    "Diagram height must be 20\u2013150 mm. Nested blocks "
                    "are unsupported."
                )
                raise ValueError(msg)
            self.diagram_open = True
            self.pages[-1].append(DiagramStart(height))
        elif line == "[/diagram]":
            self.flush()
            if not self.diagram_open:
                msg = "Missing diagram opening marker."
                raise ValueError(msg)
            self.diagram_open = False
            self.pages[-1].append(DiagramEnd())
        elif line == "[aside]":
            self.flush()
            if self.aside_open or self.diagram_open:
                msg = "Nested blocks are unsupported."
                raise ValueError(msg)
            self.aside_open = True
        elif line == "[/aside]":
            self.flush()
            if not self.aside_open:
                msg = "Missing aside opening marker."
                raise ValueError(msg)
            self.aside_open = False

        else:
            msg = (
                "Only exercise numbers and supported markers go on heading "
                "lines."
            )
            raise ValueError(msg)

    def consume(self, line: str) -> None:
        if not line:
            self.flush()
        elif line == "---":
            self.flush()
            if self.diagram_open or self.aside_open or not self.pages[-1]:
                msg = "Page break inside a block or after an empty page."
                raise ValueError(msg)
            self.pages.append([])
        elif line.startswith("//"):
            return
        elif match := NUMBER.fullmatch(line):
            self.flush()
            if self.diagram_open or self.aside_open:
                msg = "Exercise number inside a diagram or aside."
                raise ValueError(msg)
            tex = number_text(match[1])
            self.pages[-1].append(
                LegacyText(
                    "number",
                    (
                        Row(
                            (Part("math", tex),),
                            number=True,
                            break_before=True,
                        ),
                    ),
                )
            )
        elif line.startswith(("#", "[diagram")) or line in {
            "[/diagram]",
            "[aside]",
            "[/aside]",
        }:
            self.marker(line)
        else:
            self.rows.append(parse_row(line))


def _parse_legacy(text: str, path: str | Path) -> Document[LegacyPage]:
    parser = _LegacyParser()
    for line_number, raw in enumerate(text.splitlines(), 1):
        try:
            parser.consume(raw.strip())
        except ValueError as exc:
            msg = f"{path}:{line_number}: {exc}"
            raise ValueError(msg) from exc
    parser.flush()
    if parser.diagram_open or parser.aside_open or not parser.pages[-1]:
        msg = "Unclosed block or empty final page."
        raise ValueError(msg)
    return Document[LegacyPage](
        pages=tuple(
            LegacyPage(blocks=tuple(blocks)) for blocks in parser.pages
        )
    )


def parse_file(path: str | Path) -> Document[Page | LegacyPage]:
    """Detect and parse either supported source format.

    Returns:
        A document in the detected format.

    """
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    if any(MARKUP_HINT.match(line) for line in text.splitlines()):
        return parse_marked(text, path)
    return _parse_legacy(text, path)


def parse_marked_page(text: str, path: str | Path) -> Page:
    """Validate a single A4 source with an explicit @page header.

    Returns:
        The single validated page.

    Raises:
        ValueError: The header is absent or the file spans pages.

    """
    text = text.removeprefix("\ufeff")
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        comment = COMMENT.match(line)
        if not line or (comment and not comment[1].startswith("@")):
            continue
        if comment and comment[1].split(maxsplit=1)[0] == "@page":
            break
        msg = (
            f"{path}:{number}: the first directive must be @page id=... "
            "format=A4"
        )
        raise ValueError(msg)
    pages = parse_marked(text, path).pages
    if len(pages) != 1:
        msg = f"{path}: expected one @page per source file"
        raise ValueError(msg)
    return pages[0]


def resolve_sources(paths: Sources) -> list[Path]:
    """Expand directories and preserve explicit file order.

    Returns:
        The ordered paths within one work folder.

    Raises:
        FileNotFoundError: A specified path is missing.
        ValueError: The source list is empty or spans directories.

    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    output = []

    def key(item: Path) -> list[int | str]:
        return [
            int(token) if token.isdigit() else token.lower()
            for token in re.split(r"([0-9]+)", item.name)
        ]

    for item in paths:
        path = Path(item)
        if not path.exists():
            msg = f"Source not found: {path}"
            raise FileNotFoundError(msg)
        if path.is_dir():
            files = sorted(
                (
                    entry
                    for entry in path.iterdir()
                    if entry.is_file() and entry.suffix.lower() == ".txt"
                ),
                key=key,
            )
            if not files:
                msg = f"No .txt source files in {path}"
                raise ValueError(msg)
            output.extend(files)
        else:
            output.append(path)
    if not output:
        msg = "No source files given."
        raise ValueError(msg)
    folders = {path.resolve().parent for path in output}
    if len(folders) != 1:
        msg = "All source files of one task must be in the same work folder."
        raise ValueError(msg)
    return output


def parse_sources(paths: Sources) -> Document[Page | LegacyPage]:
    """Combine explicit sources and expanded folders.

    Returns:
        All parsed pages in input order.

    """
    return Document(
        pages=tuple(
            page
            for path in resolve_sources(paths)
            for page in parse_file(path).pages
        )
    )
