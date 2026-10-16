#!/usr/bin/env python
"""Structural sanity check for a .tex we cannot compile locally.

The MN5 login nodes' TeX Live has almost no font metrics, so `pdflatex` fails on any
document that uses bold or italic -- which says nothing about the document. This checks
the things a failed compile would otherwise have caught: unbalanced environments, brace
imbalance, \\ref/\\cite targets that do not exist, and table column counts that disagree
with their own \\begin{tabular} spec.

It is not a LaTeX parser and does not pretend to be; it catches the mistakes that are
actually made when writing a long table or a cross-reference by hand.

Usage: python scripts/check_tex_structure.py docs/foo.tex
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path


def strip_comments(text: str) -> str:
    out = []
    for line in text.splitlines():
        i, esc = 0, False
        cut = len(line)
        while i < len(line):
            if line[i] == "\\":
                esc = not esc
            elif line[i] == "%" and not esc:
                cut = i
                break
            else:
                esc = False
            i += 1
        out.append(line[:cut])
    return "\n".join(out)


def main() -> int:
    path = Path(sys.argv[1])
    raw = path.read_text()
    body = strip_comments(raw)
    problems: list[str] = []

    # 1. environments
    stack: list[tuple[str, int]] = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", body):
        kind, name = m.group(1), m.group(2)
        line = body[:m.start()].count("\n") + 1
        if kind == "begin":
            stack.append((name, line))
        else:
            if not stack:
                problems.append(f"line {line}: \\end{{{name}}} with nothing open")
            elif stack[-1][0] != name:
                problems.append(f"line {line}: \\end{{{name}}} closes "
                                f"\\begin{{{stack[-1][0]}}} from line {stack[-1][1]}")
                stack.pop()
            else:
                stack.pop()
    for name, line in stack:
        problems.append(f"line {line}: \\begin{{{name}}} never closed")

    # 2. braces
    depth, esc = 0, False
    for ch in body:
        if ch == "\\":
            esc = not esc
            continue
        if not esc:
            depth += (ch == "{") - (ch == "}")
            if depth < 0:
                problems.append("unbalanced braces: a '}' closes nothing")
                break
        esc = False
    if depth > 0:
        problems.append(f"unbalanced braces: {depth} unclosed '{{'")

    # 3. refs and citations
    labels = set(re.findall(r"\\label\{([^}]+)\}", body))
    bibkeys = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", body))
    for ref in set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", body)) - labels:
        problems.append(f"\\ref to undefined label {ref!r}")
    cited = {k.strip() for grp in re.findall(r"\\cite[a-z]*\{([^}]+)\}", body)
             for k in grp.split(",")}
    for key in cited - bibkeys:
        problems.append(f"\\cite to undefined bibitem {key!r}")
    for key in bibkeys - cited:
        problems.append(f"note: \\bibitem {key!r} is never cited")
    for dup, n in Counter(re.findall(r"\\label\{([^}]+)\}", body)).items():
        if n > 1:
            problems.append(f"duplicate \\label {dup!r} ({n}x)")

    # 4. tabular column counts
    for m in re.finditer(r"\\begin\{tabular\}\{([^}]*)\}(.*?)\\end\{tabular\}",
                         body, re.S):
        spec, rows = m.group(1), m.group(2)
        ncols = len(re.findall(r"[lcrp]", re.sub(r"p\{[^}]*\}", "p", spec)))
        start = body[:m.start()].count("\n") + 1
        for row in rows.split(r"\\"):
            cleaned = re.sub(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{[^}]*\}",
                             lambda mm: "&" * (int(mm.group(1)) - 1), row)
            if not cleaned.strip() or re.match(r"^\s*\\(top|mid|bottom|cmid|addlines)",
                                               cleaned.strip()):
                continue
            got = cleaned.count("&") + 1
            if got != ncols:
                problems.append(f"table at line {start}: row has {got} cells, "
                                f"spec declares {ncols}: {row.strip()[:60]!r}")

    hard = [p for p in problems if not p.startswith("note:")]
    for p in problems:
        print(("  " if p.startswith("note:") else "FAIL ") + p)
    print(f"\n{path}: {len(hard)} problem(s), "
          f"{len(problems) - len(hard)} note(s); "
          f"{len(labels)} labels, {len(bibkeys)} bibitems")
    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(main())
