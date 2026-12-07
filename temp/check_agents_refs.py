"""
Verify every `path:line` / bare `:NNN` line reference in AGENTS.md still points at a plausible line.

Bare refs (`:430`) inherit the most recent explicit file seen in the same paragraph run.
Prints "OK-ish" rows as `file:line  <source line>`, and flags refs whose target is out of range.

    cd /home/charles/Robotic-Arm-FB-CPR && .venv/bin/python temp/check_agents_refs.py
"""

from __future__ import annotations

import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC = os.path.join(ROOT, "AGENTS.md")

# `src/foo.py:123`, or `src/foo.py` followed later by `:123` inside the same backtick run.
FILE_REF = re.compile(r"`?([A-Za-z0-9_./-]+\.(?:py|xml|json|txt|yaml|pyi)):(\d+)`?")
BARE_REF = re.compile(r"`:(\d+)`")


def main() -> None:
    try:
        with open(DOC, encoding="utf-8") as fh:
            doc = fh.read()
    except OSError as exc:
        print(f"cannot read {DOC}: {exc}")
        return

    cache: dict[str, list[str]] = {}

    def lines_of(rel: str) -> list[str] | None:
        if rel not in cache:
            path = os.path.join(ROOT, rel)
            try:
                with open(path, encoding="utf-8") as fh:
                    cache[rel] = fh.read().splitlines()
            except OSError as exc:
                print(f"!! cannot read {rel}: {exc}")
                cache[rel] = None  # type: ignore[assignment]
        return cache[rel]

    # Explicit file:line refs, in document order.
    seen: set[tuple[str, int]] = set()
    print("== explicit file:line refs ==")
    for rel, num in FILE_REF.findall(doc):
        num = int(num)
        if (rel, num) in seen:
            continue
        seen.add((rel, num))
        src = lines_of(rel)
        if src is None:
            continue
        if not 1 <= num <= len(src):
            print(f"BAD  {rel}:{num}  (file has {len(src)} lines)")
        else:
            print(f"ok   {rel}:{num}  {src[num - 1].strip()[:88]}")

    # Bare `:NNN` refs — attribute them by scanning paragraph runs for the last file mentioned.
    print("\n== bare `:NNN` refs (attributed to the nearest preceding file in the run) ==")
    for block in re.split(r"\n\s*\n", doc):
        files = FILE_REF.findall(block)
        bare = BARE_REF.findall(block)
        if not bare:
            continue
        rel = files[-1][0] if files else None
        if rel is None:
            print(f"-- unattributable: {bare} in block starting: {block.splitlines()[0][:70]}")
            continue
        src = lines_of(rel)
        if src is None:
            continue
        for num_s in bare:
            num = int(num_s)
            if not 1 <= num <= len(src):
                print(f"BAD  {rel}:{num}  (file has {len(src)} lines)")
            else:
                print(f"ok   {rel}:{num}  {src[num - 1].strip()[:88]}")


if __name__ == "__main__":
    main()
