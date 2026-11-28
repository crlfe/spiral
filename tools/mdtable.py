#!/usr/bin/env python3
"""Format Markdown tables in place.

The formatter rewrites each table as a structural block, so a line number is
only a locator for the table containing it, never a slice point.  It normalises
cell whitespace, column widths and the separator row, preserves alignment
markers, and warns about lines longer than the requested width.

Usage:
  python tools/mdtable.py FILE...             # format every table in place
  python tools/mdtable.py --check FILE...     # report changes, do not write
  python tools/mdtable.py --at 120 FILE       # table containing line 120
  python tools/mdtable.py --table 3 FILE      # third table in the file
  python tools/mdtable.py --stdout FILE       # print the result
  python tools/mdtable.py < table.md          # stdin -> stdout
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

FENCE_RE = re.compile(r"^\s*(```+|~~~+)")
SEP_CELL_RE = re.compile(r"^:?-+:?$")


@dataclass(frozen=True)
class Table:
    start: int  # zero-based, inclusive
    end: int  # zero-based, exclusive


@dataclass(frozen=True)
class Options:
    max_width: int


def split_row(line: str) -> list[str]:
    text = line.strip()
    if text.startswith("|"):
        text = text[1:]
    if text.endswith("|") and not text.endswith("\\|"):
        text = text[:-1]

    # A pipe inside an inline code span is cell content, not a delimiter.
    cells: list[str] = []
    buf: list[str] = []
    code_ticks = 0
    i = 0
    while i < len(text):
        char = text[i]
        if char == "\\" and i + 1 < len(text):
            buf.append(char)
            buf.append(text[i + 1])
            i += 2
            continue
        if char == "`":
            j = i
            while j < len(text) and text[j] == "`":
                j += 1
            run = j - i
            if code_ticks == 0:
                code_ticks = run
            elif code_ticks == run:
                code_ticks = 0
            buf.append(text[i:j])
            i = j
            continue
        if char == "|" and code_ticks == 0:
            cells.append("".join(buf).strip())
            buf = []
            i += 1
            continue
        buf.append(char)
        i += 1
    cells.append("".join(buf).strip())
    return cells


def is_separator(line: str) -> bool:
    if "|" not in line:
        return False
    cells = split_row(line)
    return bool(cells) and all(SEP_CELL_RE.match(cell.replace(" ", "")) for cell in cells)


def indent_of(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" "))]


def find_tables(lines: list[str]) -> list[Table]:
    tables: list[Table] = []
    in_fence = False
    fence = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        fence_match = FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)[0]
            if not in_fence:
                in_fence = True
                fence = marker
            elif marker == fence:
                in_fence = False
                fence = ""
            i += 1
            continue
        if in_fence:
            i += 1
            continue
        if (
            "|" in line
            and i + 1 < len(lines)
            and is_separator(lines[i + 1])
        ):
            start = i
            i += 2
            while i < len(lines):
                candidate = lines[i]
                if not candidate.strip():
                    break
                if FENCE_RE.match(candidate):
                    break
                if "|" not in candidate:
                    break
                i += 1
            tables.append(Table(start, i))
            continue
        i += 1
    return tables


def alignment_of(cell: str) -> str:
    if cell.startswith(":") and cell.endswith(":"):
        return "center"
    if cell.endswith(":"):
        return "right"
    return "left"


def separator_width(alignment: str) -> int:
    if alignment == "center":
        return 5
    if alignment in ("left", "right"):
        return 4
    return 3


def separator_cell(width: int, alignment: str) -> str:
    if alignment == "center":
        return ":" + "-" * (width - 2) + ":"
    if alignment == "right":
        return "-" * (width - 1) + ":"
    if alignment == "left":
        return ":" + "-" * (width - 1)
    return "-" * width


def align_cell(text: str, width: int, alignment: str) -> str:
    if alignment == "right":
        return text.rjust(width)
    if alignment == "center":
        return text.center(width)
    return text.ljust(width)


def format_table(block: list[str]) -> tuple[list[str], int]:
    rows = [split_row(line) for line in block]
    ncols = max((len(row) for row in rows), default=0)
    if ncols == 0:
        return block, 0

    rows = [row + [""] * (ncols - len(row)) for row in rows]
    alignments = [alignment_of(cell) for cell in rows[1]]
    alignments += ["left"] * (ncols - len(alignments))

    widths = [separator_width(alignments[j]) for j in range(ncols)]
    for row in rows:
        for j, cell in enumerate(row):
            widths[j] = max(widths[j], len(cell))

    indent = indent_of(block[0])
    out: list[str] = []
    for index, row in enumerate(rows):
        if index == 1:
            cells = [
                separator_cell(widths[j], alignments[j]) for j in range(ncols)
            ]
        else:
            cells = [
                align_cell(row[j], widths[j], alignments[j])
                for j in range(ncols)
            ]
        out.append(indent + "| " + " | ".join(cells) + " |")
    return out, ncols


def format_lines(
    lines: list[str], opts: Options, *, selected: Table | None = None
) -> tuple[list[str], int]:
    tables = find_tables(lines)
    if selected is not None:
        tables = [selected]

    out = list(lines)
    changed_tables = 0
    for table in tables:
        formatted, _ = format_table(lines[table.start : table.end])
        if formatted != lines[table.start : table.end]:
            changed_tables += 1
        out[table.start : table.end] = formatted
    return out, changed_tables


def detect_newline(raw: bytes) -> str:
    return "\r\n" if raw.count(b"\r\n") > raw.count(b"\n") // 2 else "\n"


def decode_file(path: Path) -> tuple[str, str, bool]:
    raw = path.read_bytes()
    newline = detect_newline(raw)
    text = raw.decode("utf-8")
    has_final_newline = text.endswith("\n")
    return text, newline, has_final_newline


def read_source(path: Path | None) -> tuple[str, str, bool, str]:
    if path is None:
        text = sys.stdin.read()
        return text, "\n", text.endswith("\n"), "<stdin>"
    text, newline, final = decode_file(path)
    return text, newline, final, str(path)


def write_source(path: Path, text: str, newline: str) -> None:
    raw = text.encode("utf-8")
    mode = path.stat().st_mode
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


def warn_long_lines(name: str, lines: list[str], max_width: int) -> None:
    for number, line in enumerate(lines, start=1):
        width = len(line.expandtabs(4))
        if width > max_width:
            print(
                f"{name}:{number}: warning: {width} columns "
                f"(max {max_width})",
                file=sys.stderr,
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Format Markdown tables and warn about long lines."
    )
    parser.add_argument("paths", nargs="*", type=Path, help="Markdown files")
    parser.add_argument(
        "--check",
        action="store_true",
        help="do not write; exit 1 if a table would change",
    )
    parser.add_argument(
        "--stdout",
        action="store_true",
        help="print the formatted file instead of writing it",
    )
    parser.add_argument(
        "--at",
        type=int,
        metavar="LINE",
        help="format only the table containing this 1-based line",
    )
    parser.add_argument(
        "--table",
        type=int,
        metavar="N",
        help="format only the Nth table (1-based)",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=80,
        metavar="N",
        help="warn for lines wider than N columns (default: 80)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.table is not None and args.table < 1:
        print("mdtable: --table must be >= 1", file=sys.stderr)
        return 2
    if args.at is not None and args.at < 1:
        print("mdtable: --at must be >= 1", file=sys.stderr)
        return 2
    if args.at is not None and args.table is not None:
        print("mdtable: use either --at or --table, not both", file=sys.stderr)
        return 2

    use_stdin = not args.paths or args.paths == [Path("-")]
    if args.paths and Path("-") in args.paths and not use_stdin:
        print("mdtable: '-' must be the only path", file=sys.stderr)
        return 2
    if (args.at is not None or args.table is not None) and len(args.paths) > 1:
        print(
            "mdtable: --at/--table require a single file",
            file=sys.stderr,
        )
        return 2
    if args.stdout and not use_stdin and len(args.paths) > 1:
        print("mdtable: --stdout requires a single file", file=sys.stderr)
        return 2

    sources = [None] if use_stdin else args.paths
    exit_code = 0
    for path in sources:
        if path is not None and not path.is_file():
            print(f"mdtable: not a file: {path}", file=sys.stderr)
            exit_code = 2
            continue
        text, newline, final_newline, name = read_source(path)
        lines = text.splitlines()

        selected = None
        if args.at is not None or args.table is not None:
            tables = find_tables(lines)
            if args.at is not None:
                selected = next(
                    (
                        table
                        for table in tables
                        if table.start + 1 <= args.at <= table.end
                    ),
                    None,
                )
                if selected is None:
                    print(
                        f"{name}:{args.at}: no table contains this line",
                        file=sys.stderr,
                    )
                    exit_code = 2
                    continue
            else:
                if args.table > len(tables):
                    print(
                        f"{name}: table {args.table} not found "
                        f"({len(tables)} table(s))",
                        file=sys.stderr,
                    )
                    exit_code = 2
                    continue
                selected = tables[args.table - 1]

        formatted, changed_tables = format_lines(
            lines, Options(max_width=args.max_width), selected=selected
        )
        warn_long_lines(name, formatted, args.max_width)

        output = newline.join(formatted)
        if final_newline:
            output += newline
        changed = output != text

        if args.stdout:
            sys.stdout.write(output)
        elif args.check:
            if changed:
                print(f"{name}: would reformat {changed_tables} table(s)")
                exit_code = 1
        elif changed and path is not None:
            write_source(path, output, newline)
            print(f"{name}: reformatted {changed_tables} table(s)", file=sys.stderr)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
