#!/usr/bin/env python3
"""Run the Python code blocks in chapters and keep their printed output honest.

A ```python block that is immediately followed by a ```text block is executed
(each block in a fresh interpreter, 300 s limit) and the text block is replaced
by what the code actually printed.  Blocks whose first line is `# no-run` are
skipped (they need a GPU, several processes, a dataset download or a cluster).

    python3 tools/run_snippets.py 04_optimizers.md            # fill outputs
    python3 tools/run_snippets.py --check [0-9]*.md           # fail if stale

--check passes identical output.  Otherwise each line must keep its words
exactly, the block its line count, and the numbers must agree:

  * whole numbers (steps, counts, widths, exponents) exactly;
  * decimals within 2 % or two units in the last printed digit, whichever is
    larger -- another CPU or BLAS adds in a different order and moves the low
    digits;
  * numbers below 1e-5 on both sides are rounding error and always agree
    ("max difference 2.2e-08" against "1.5e-08").

So a changed word, a flipped True/False, an extra line or a number that has
really moved fails, while hardware noise does not.

A training loop amplifies that noise, so a demo whose point survives it but
whose digits do not declares how far its numbers may move, on the line before
its code fence (an HTML comment: readers never see it):

    <!-- check: rtol=0.5 -->

Every number in that block, whole numbers included, may then differ by that
fraction of the larger value.  Each failing block prints its first differing
lines; blocks that pass only within tolerance are listed too.
"""
import os
import re
import subprocess
import sys
import tempfile

BLOCK = re.compile(
    r"(?:<!-- check: ([^>]*?) -->\n)?```python\n((?:(?!```).)*?)```\n\n```text\n((?:(?!```).)*?)```", re.S)
NUM = re.compile(r"([-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)")
MARK = re.compile(r"rtol=([0-9.]+)")
DEFAULT_RTOL = 0.02
FLOOR = 1e-5


def run(code: str) -> str:
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "snippet.py")
        with open(path, "w") as f:
            f.write(code)
        env = dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1")
        p = subprocess.run([sys.executable, "-I", path], cwd=d, capture_output=True, text=True, timeout=300, env=env)
        if p.returncode != 0:
            raise RuntimeError(p.stderr[-2000:])
        return p.stdout


def last_digit_unit(tok: str) -> float:
    """One unit in the last printed place: '0.974' -> 0.001, '47' -> 1, '1.5e-3' -> 1e-4."""
    mant, _, exp = tok.lower().partition("e")
    dec = len(mant.split(".")[1]) if "." in mant else 0
    return 10.0 ** (-dec + (int(exp) if exp else 0))


def is_whole(tok: str) -> bool:
    return "." not in tok and "e" not in tok.lower()


def number_agrees(ta: str, tb: str, rtol: float, declared: bool) -> bool:
    x, y = float(ta), float(tb)
    if x == y or max(abs(x), abs(y)) < FLOOR:
        return True
    if is_whole(ta) and is_whole(tb) and not declared:
        return False
    return abs(x - y) <= max(rtol * max(abs(x), abs(y)), 2 * last_digit_unit(ta))


def compare(old: str, new: str, rtol: float = DEFAULT_RTOL, declared: bool = False):
    """Return (ok, largest relative move among the numbers, the lines that changed)."""
    if old == new:
        return True, 0.0, []
    a, b = old.rstrip("\n").split("\n"), new.rstrip("\n").split("\n")
    diffs, worst, ok = [], 0.0, True
    if len(a) != len(b):
        ok = False
        diffs.append(f"line count {len(a)} -> {len(b)}")
    for i, (la, lb) in enumerate(zip(a, b), 1):
        if la == lb:
            continue
        pa, pb = NUM.split(la), NUM.split(lb)
        words_a = [" ".join(t.split()) for t in pa[0::2]]
        words_b = [" ".join(t.split()) for t in pb[0::2]]
        line_ok = len(pa) == len(pb) and words_a == words_b
        if line_ok:
            for ta, tb in zip(pa[1::2], pb[1::2]):
                x, y = float(ta), float(tb)
                if max(abs(x), abs(y)) >= FLOOR:
                    worst = max(worst, abs(x - y) / max(abs(x), abs(y)))
                line_ok = number_agrees(ta, tb, rtol, declared) and line_ok
        ok = ok and line_ok
        diffs.append(f"line {i}: {la.strip()!r} -> {lb.strip()!r}" + ("" if line_ok else "   <-- differs"))
    return ok, worst, diffs


def main(argv):
    check = "--check" in argv
    files = [a for a in argv if not a.startswith("--")]
    stale = close = 0
    for fn in files:
        src = open(fn).read()
        n = 0

        def sub(m):
            nonlocal n, stale, close
            mark, code, old = m.group(1), m.group(2), m.group(3)
            head = f"<!-- check: {mark} -->\n" if mark is not None else ""
            if code.lstrip().startswith("# no-run"):
                return m.group(0)
            n += 1
            declared, rtol = mark is not None, DEFAULT_RTOL
            if declared:
                r = MARK.fullmatch(mark.strip())
                if not r:
                    raise SystemExit(f"{fn}: block {n}: cannot read <!-- check: {mark} -->")
                rtol = float(r.group(1))
            try:
                out = run(code)
            except Exception as e:  # report and keep going
                print(f"{fn}: block {n} FAILED\n{e}", file=sys.stderr)
                stale += 1
                return m.group(0)
            if out != old:
                if check:
                    ok, worst, diffs = compare(old, out, rtol, declared)
                    if ok:
                        close += 1
                        print(f"{fn}: block {n} matches within tolerance (rtol {rtol:g}, largest move {worst:.1%})")
                    else:
                        stale += 1
                        print(f"{fn}: block {n} output differs (rtol {rtol:g})", file=sys.stderr)
                        for d in diffs[:6]:
                            print(f"    {d}", file=sys.stderr)
                else:
                    stale += 1
            return f"{head}```python\n{code}```\n\n```text\n{out}```"

        new = BLOCK.sub(sub, src)
        if not check and new != src:
            open(fn, "w").write(new)
        print(f"{fn}: {n} block(s) run")
    if check:
        print(f"{close} block(s) matched within tolerance, {stale} differ")
        if stale:
            sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
