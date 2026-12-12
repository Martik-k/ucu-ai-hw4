"""Shared paths, the fixed validation split, answer normalisation and the Python tool runner."""
import json
import os
import re
import subprocess
import sys
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
SUBM = ROOT / "submissions"
for _d in (OUT, SUBM):
    _d.mkdir(exist_ok=True)

SEED = 42
VAL_FRAC = 0.2

MODELS = {
    "gemma": "unsloth/gemma-3-4b-it",  # ungated byte-identical mirror of google/gemma-3-4b-it
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
    "qwen": "Qwen/Qwen3-4B-Instruct-2507",  # teacher only, never used for test answers
}


# ---------------------------------------------------------------- data
def load_train():
    """train.csv with a fixed `is_val` column (20 % per skill, seed 42)."""
    tr = pd.read_csv(DATA / "train.csv", dtype=str, keep_default_na=False)
    val_ids = set(
        tr.groupby("skill", group_keys=False)
        .apply(lambda g: g.sample(frac=VAL_FRAC, random_state=SEED))
        .id
    )
    tr["is_val"] = tr.id.isin(val_ids)
    return tr


def load_test():
    return pd.read_csv(DATA / "test.csv", dtype=str, keep_default_na=False)


# ---------------------------------------------------------------- answers
def fmt_fraction(fr: Fraction) -> str:
    return str(fr.numerator) if fr.denominator == 1 else f"{fr.numerator}/{fr.denominator}"


def fmt_decimal(d: Decimal) -> str:
    if d == d.to_integral_value():
        return str(int(d))
    s = format(d.normalize(), "f")
    return s.rstrip("0").rstrip(".") if "." in s else s


def canonical(x):
    """Format a value (Python object or text written by the model) canonically.

    Fractions stay fractions (`a/b` in lowest terms), decimals stay decimals; which of the two
    forms is used is decided by the model's own output, not by this function. None if unparseable.
    """
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, int):
        return str(x)
    if isinstance(x, Fraction):
        return fmt_fraction(x)
    if isinstance(x, Decimal):
        return fmt_decimal(x)
    if isinstance(x, float):
        if x != x or x in (float("inf"), float("-inf")):
            return None
        r = repr(x)
        if "e" not in r and len(r.partition(".")[2]) <= 12:  # a short (exact) decimal
            return fmt_decimal(Decimal(r))
        fr = Fraction(x).limit_denominator(10000)  # recurring decimal, e.g. 5/7 computed as a float
        if abs(float(fr) - x) < 1e-9:
            return fmt_fraction(fr)
        return fmt_decimal(Decimal(repr(round(x, 10))))
    s = str(x).strip()
    s = s.replace("\u2212", "-").replace("\u00a0", "").replace("\u202f", "").replace("$", "")
    s = re.sub(r"\\(?:d|t)?frac\{(-?\d+)\}\{(\d+)\}", r"\1/\2", s)
    s = s.strip(" .;:*`'\"")
    m = re.fullmatch(r"(-?)\s*(\d+)\s+(\d+)\s*/\s*(\d+)", s)  # mixed number "2 1/3"
    if m and int(m.group(4)):
        v = int(m.group(2)) + Fraction(int(m.group(3)), int(m.group(4)))
        return fmt_fraction(-v if m.group(1) else v)
    s = re.sub(r"(?<=\d)[ ](?=\d{3}\b)", "", s)  # thousands separators "1 220"
    m = re.fullmatch(r"(-?\d+)\s*/\s*(\d+)", s)
    if m:
        return fmt_fraction(Fraction(int(m.group(1)), int(m.group(2)))) if int(m.group(2)) else None
    m = re.fullmatch(r"-?\d+(?:[.,]\d+)?", s)
    if m:
        try:
            return fmt_decimal(Decimal(s.replace(",", ".")))
        except InvalidOperation:
            return None
    return None


NUM_RE = r"-?\d[\d\u00a0 ]*(?:[.,]\d+)?(?:\s*/\s*\d+)?"


def extract_answer(text: str):
    """Answer after the last 'Відповідь:' (or a lone number); None if there is none."""
    if not text:
        return None
    t = text.replace("**", "")
    hits = re.findall(r"(?:Відповідь|Answer|відповідь)\s*[:：]?\s*(?:\$|\\boxed\{)?\s*(" + NUM_RE + ")", t)
    if not hits:
        hits = re.findall(r"\\boxed\{\s*(" + NUM_RE + r")\s*\}", t)
    if not hits:
        stripped = t.strip()
        if re.fullmatch(NUM_RE, stripped):
            hits = [stripped]
    if not hits:
        return None
    return canonical(hits[-1].strip())


# ---------------------------------------------------------------- tool use
CODE_RE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*?)(?:```|\Z)", re.S)

_PRELUDE = """
import resource, sys
resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
import math
from math import gcd, lcm, floor, ceil, sqrt, isqrt, prod
import fractions, decimal
from decimal import getcontext
getcontext().prec = 50
fractions.gcd = math.gcd  # removed in Python 3.9 but models still import it

# Lenient number types: floats written by the model are read by their decimal text (0.6 -> 3/5),
# and Decimal/Fraction/float can be mixed. The model still writes every operation.
_F, _D = fractions.Fraction, decimal.Decimal

def _fl(x):
    return _F(repr(x)) if isinstance(x, float) else x

def Fraction(a=0, b=None):
    a = _F(str(a)) if isinstance(a, (float, _D)) else a
    if b is None:
        return _F(a)
    b = _F(str(b)) if isinstance(b, (float, _D)) else b
    return _F(a) / _F(b)

def _dop(name):
    base = getattr(_D, name)
    def op(self, other, *rest):
        if isinstance(other, float):
            other = _D(repr(other))
        if isinstance(other, _F):
            return getattr(_F(str(self)), name)(other, *rest)
        r = base(self, other, *rest)
        return Decimal(r) if isinstance(r, _D) else r
    return op

class Decimal(_D):
    def __new__(cls, v="0", *a):
        if isinstance(v, float):
            v = repr(v)
        if isinstance(v, _F):
            return _D(v.numerator) / _D(v.denominator)
        return _D.__new__(cls, v, *a)
    def sqrt(self, *a):
        return Decimal(_D.sqrt(self, *a))

for _n in ("__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__", "__truediv__",
           "__rtruediv__", "__floordiv__", "__rfloordiv__", "__mod__", "__rmod__", "__pow__", "__rpow__"):
    setattr(Decimal, _n, _dop(_n))
"""

_EPILOGUE = """
import pickle, base64
_g = globals()
_v = _g.get('answer', _g.get('result', _g.get('ans')))
if callable(_v):
    try:
        _v = _v()
    except Exception:
        _v = None
if isinstance(_v, _D):
    _v = _D(str(_v))
elif isinstance(_v, _F):
    _v = _F(_v.numerator, _v.denominator)
if not isinstance(_v, (int, float, _F, _D, str)) or isinstance(_v, bool):
    _v = None
sys.__stdout__.write('\\n@@ANSWER@@' + base64.b64encode(pickle.dumps(_v)).decode() + '\\n')
"""


def extract_code(text: str):
    """Last ```python block; untagged blocks only if they look like code (not a pasted 'output' block)."""
    found = CODE_RE.findall(text or "")
    tagged = [b for tag, b in found if tag.lower() in ("python", "py", "python3")]
    if tagged:
        return tagged[-1]
    untagged = [b for tag, b in found if tag == "" and re.search(r"^\s*\w+\s*=|print\(", b, re.M)]
    return untagged[-1] if untagged else None


def _strip_import(m):
    names = [n.strip() for n in m.group(3).split(",")]
    keep = [n for n in names if n.split(" as ")[0].strip() not in ("Fraction", "Decimal")]
    return f"{m.group(1)}from {m.group(2)} import {', '.join(keep)}" if keep else f"{m.group(1)}pass"


def run_code(code: str, timeout: float = 5.0):
    """Execute model-written code in an isolated child process.

    Returns (value_or_None, stdout, error). The answer is the variable `answer`
    (or `result`), falling back to the last printed number.
    """
    import base64
    import pickle

    # keep the lenient Fraction/Decimal from the prelude even if the model re-imports the originals
    code = re.sub(r"^(\s*)from\s+(fractions|decimal)\s+import\s+(.+)$", _strip_import, code, flags=re.M)
    src = _PRELUDE + "\n" + code + "\n" + _EPILOGUE
    try:
        p = subprocess.run(
            [sys.executable, "-I", "-c", src],
            capture_output=True, text=True, timeout=timeout,
            env={"PATH": os.environ.get("PATH", ""), "OMP_NUM_THREADS": "1"},
            cwd="/tmp",
        )
    except subprocess.TimeoutExpired:
        return None, "", "timeout"
    out, val = p.stdout, None
    if "@@ANSWER@@" in out:
        out, _, enc = out.rpartition("\n@@ANSWER@@")
        try:
            val = pickle.loads(base64.b64decode(enc.strip()))
        except Exception:
            val = None
    err = p.stderr.strip().splitlines()[-1] if p.returncode != 0 and p.stderr.strip() else ""
    if val is None:
        nums = [ln.strip() for ln in out.strip().splitlines() if canonical(ln.strip()) is not None]
        if nums:
            val = nums[-1]
    return val, out.strip()[-500:], err


def answer_from_tool_output(text: str):
    """Run the last code block; fall back to a written 'Відповідь:'."""
    code = extract_code(text)
    if code:
        val, _, err = run_code(code)
        c = canonical(val)
        if c is not None:
            return c, "code"
    c = extract_answer(text)
    return c, ("text" if c is not None else "none")


# ---------------------------------------------------------------- io
def save_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_submission(pred: dict, name: str):
    """pred: id -> canonical answer. Keeps sample-submission order, fills gaps with 0."""
    sub = pd.read_csv(DATA / "sample_submission.csv", dtype=str)
    sub["answer"] = [pred.get(i) or "0" for i in sub.id]
    assert len(sub) == 3561 and sub.id.is_unique
    path = SUBM / f"{name}.csv"
    sub.to_csv(path, index=False)
    return path


def match_format(pred, statement):
    """Write a non-integer answer the way the dataset does: as a decimal if the problem itself uses
    decimal numbers (e.g. '296,2 : 100'), otherwise as a fraction a/b. The value is unchanged
    and always comes from the model; only its notation is normalised."""
    if pred is None or re.fullmatch(r"-?\d+", pred):
        return pred
    v = Fraction(pred) if "/" in pred else Fraction(Decimal(pred))
    if re.search(r"\d,\d", statement):
        d = v.denominator
        while d % 2 == 0:
            d //= 2
        while d % 5 == 0:
            d //= 5
        if d == 1:  # terminating decimal
            return fmt_decimal(Decimal(v.numerator) / Decimal(v.denominator))
        return fmt_fraction(v)
    return fmt_fraction(v)
