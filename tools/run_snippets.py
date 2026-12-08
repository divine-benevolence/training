#!/usr/bin/env python3
"""Run the Python code blocks in chapters and keep their printed output honest.

A ```python block that is immediately followed by a ```text block is executed
(each block in a fresh interpreter, 300 s limit) and the text block is replaced
by what the code actually printed.  Blocks whose first line is `# no-run` are
skipped (they need a GPU, several processes, a dataset download or a cluster).

    python3 tools/run_snippets.py 04_optimizers.md            # fill outputs
    python3 tools/run_snippets.py --check [0-9]*.md           # fail if stale

--check compares in two steps.  Identical output passes.  Otherwise the output
still passes if every line has the same words and every number is within
tolerance of the published one: a relative 2 % or two units in the last digit
printed, whichever is larger.  That absorbs the low-order differences that
another CPU, BLAS or Python build produces (and that a training loop then
amplifies), while a changed word, a flipped True/False, an extra line or a
number that has really moved still fails.  A block whose code contains
`# check: rtol=0.1` uses that relative tolerance instead -- for demos whose
point is a trend that survives hardware noise, not the third decimal.
Each failing block prints its first differing lines.
"""
import os
import re
import subprocess
import sys
import tempfile

BLOCK = re.compile(r"```python\n((?:(?!```).)*?)```\n\n```text\n((?:(?!```).)*?)```", re.S)
NUM = re.compile(r"([-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)")
RTOL = re.compile(r"#\s*check:\s*rtol\s*=\s*([0-9.]+)")
DEFAULT_RTOL = 0.02


def run(code: str) -> str:
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "snippet.py")
        with open(path, "w") as f:
            f.write(code)
        env = dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        p = subprocess.run([sys.executable, "-I", path], cwd=d, capture_output=True, text=True, timeout=300, env=env)
        if p.returncode != 0:
            raise RuntimeError(p.stderr[-2000:])
        return p.stdout


def last_digit_unit(tok: str) -> float:
    """One unit in the last printed place: '0.974' -> 0.001, '47' -> 1, '1.5e-3' -> 1e-4."""
    mant, _, exp = tok.lower().partition("e")
    dec = len(mant.split(".")[1]) if "." in mant else 0
    return 10.0 ** (-dec + (int(exp) if exp else 0))


def compare(old: str, new: str, rtol: float):
    """Return (ok, worst relative deviation, first differing lines)."""
    if old == new:
        return True, 0.0, []
    a, b = old.rstrip("\n").split("\n"), new.rstrip("\n").split("\n")
    diffs, worst = [], 0.0
    if len(a) != len(b):
        diffs.append(f"line count {len(a)} -> {len(b)}")
    for i, (la, lb) in enumerate(zip(a, b), 1):
        if la == lb:
            continue
        pa, pb = NUM.split(la), NUM.split(lb)
        words_a = [" ".join(t.split()) for t in pa[0::2]]
        words_b = [" ".join(t.split()) for t in pb[0::2]]
        if len(pa) != len(pb) or words_a != words_b:
            diffs.append(f"line {i}: {la.strip()!r} -> {lb.strip()!r}")
            continue
        for ta, tb in zip(pa[1::2], pb[1::2]):
            x, y = float(ta), float(tb)
            dev = abs(x - y)
            rel = dev / max(abs(x), abs(y), 1e-12)
            if dev > max(rtol * max(abs(x), abs(y)), 2 * last_digit_unit(ta)):
                worst = max(worst, rel)
                diffs.append(f"line {i}: {la.strip()!r} -> {lb.strip()!r}")
                break
    return not diffs, worst, diffs


def main(argv):
    check = "--check" in argv
    files = [a for a in argv if not a.startswith("--")]
    stale = close = 0
    for fn in files:
        src = open(fn).read()
        n = 0

        def sub(m):
            nonlocal n, stale, close
            code, old = m.group(1), m.group(2)
            if code.lstrip().startswith("# no-run"):
                return m.group(0)
            n += 1
            try:
                out = run(code)
            except Exception as e:  # report and keep going
                print(f"{fn}: block {n} FAILED\n{e}", file=sys.stderr)
                stale += 1
                return m.group(0)
            if out != old:
                if check:
                    r = RTOL.search(code)
                    ok, worst, diffs = compare(old, out, float(r.group(1)) if r else DEFAULT_RTOL)
                    if ok:
                        close += 1
                    else:
                        stale += 1
                        print(f"{fn}: block {n} output differs", file=sys.stderr)
                        for d in diffs[:4]:
                            print(f"    {d}", file=sys.stderr)
                else:
                    stale += 1
            return f"```python\n{code}```\n\n```text\n{out}```"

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
