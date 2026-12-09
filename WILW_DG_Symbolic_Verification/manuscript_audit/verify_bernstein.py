"""Audit every saved Bernstein sign by direct binomial summation (standard library).

Run after reproduce.py: python verify_bernstein.py [certificate_directory].
Rows of each input integer array are indexed by eta power, then by v=h**2 power.
"""
import argparse
import gzip
import json
from fractions import Fraction
from functools import lru_cache
from math import comb, prod
from pathlib import Path


@lru_cache(None)
def weights(degree):
    return [[comb(degree - p, i - p) for p in range(i + 1)]
            for i in range(degree + 1)]


def transform(values):
    """Return binom(d,i) times the Bernstein coefficient at every index i."""
    return [sum(w * c for w, c in zip(row, values))
            for row in weights(len(values) - 1)]


def check_polynomial(coeff, info):
    d, e = len(coeff) - 1, len(coeff[0]) - 1
    if any(len(row) != e + 1 for row in coeff) or not any(coeff[-1]) or not any(row[-1] for row in coeff):
        raise ValueError("Nonrectangular array or incorrect polynomial degree")
    transformed_rows = [transform(row) for row in coeff]
    minimum, maximum = None, None
    for column in zip(*transformed_rows):
        scaled = transform(column)
        lo, hi = min(scaled), max(scaled)
        minimum = lo if minimum is None else min(minimum, lo)
        maximum = hi if maximum is None else max(maximum, hi)
    count = (d + 1) * (e + 1)
    if (minimum <= 0 or [d, e] != info["degree"] or count != info["bernstein_count"]
            or info["sign"] != 1 or minimum != int(info["min_scaled"])
            or maximum != int(info["max_scaled"])):
        raise ValueError("Bernstein sign, bidegree, count, or extrema mismatch")
    # Entirely integer evaluation at eta=v=1/2, then restore the common denominator.
    numerator = sum(c << (d + e - i - j) for i, row in enumerate(coeff) for j, c in enumerate(row))
    return count, Fraction(numerator, 1 << (d + e))


def audit(directory, k, mode):
    stem = f"P{k}_{mode}"
    summary = json.loads((directory / (stem + ".json")).read_text())
    with gzip.open(directory / (stem + ".polynomials.json.gz"), "rt") as stream:
        polynomials = json.load(stream)["polynomials"]
    m = 2 * (k + 1)
    names = ["A0", "Aend"] + [f"D{i}" for i in range(1, m)]
    if set(names) != set(polynomials) or set(names) != set(summary["polynomials"]) or len(summary["rows"]) != m + 1:
        raise ValueError(f"{stem}: incomplete polynomial dictionary or Routh column")
    total, half = 0, {}
    for name in names:
        try:
            count, half[name] = check_polynomial(polynomials[name]["coefficients"], summary["polynomials"][name])
        except ValueError as error:
            raise ValueError(f"{stem}/{name}: {error}") from error
        total += count
    for j, row in enumerate(summary["rows"]):
        num = [] if j == 0 else ["Aend" if j == m else f"D{j}"]
        den = [] if j == 0 else ["A0"]
        if 1 < j < m:
            den.append(f"D{j-1}")
        value = prod((half[n] for n in num), start=Fraction(1)) / prod(half[n] for n in den)
        if (row["row"] != j + 1 or row["sign"] != 1 or row["power"] != 0
                or row["numerator"] != num or row["denominator"] != den
                or Fraction(row["value_at_half"]) != value or value <= 0):
            raise ValueError(f"{stem}: Routh row {j+1} mismatch")
    print(f"{stem}: {total:,} positive coefficients, {m+1} positive rows", flush=True)
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificates", type=Path, nargs="?", default=Path(__file__).resolve().parents[1] / "certificates")
    args = parser.parse_args()
    count = sum(audit(args.certificates, k, mode) for k in (1, 2, 3) for mode in ("semi", "full"))
    print(f"Verified {count:,} exact Bernstein coefficient signs and 42 monic Routh row formulas.")
