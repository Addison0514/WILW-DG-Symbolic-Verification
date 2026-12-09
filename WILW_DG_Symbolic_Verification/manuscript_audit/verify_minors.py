"""Independently identify the exported integer Hurwitz polynomials by Laplace expansion.

Run from a WILW supplement directory (or pass its path). The coefficient
polynomials are obtained from the existing characteristic-polynomial builder.
This audit uses neither its Bareiss elimination nor its polynomial unpacker.
"""
import argparse
import gzip
import json
import sys
from itertools import combinations
from math import factorial
from pathlib import Path

from gmpy2 import mpz


def encode(coeffs, stride, width):
    # Evaluate at eta=B, v=B^stride, B=256^width, without decimal conversion.
    d, e = len(coeffs)-1, len(coeffs[0])-1
    length = ((e*stride)+d+1)*width
    positive, negative = bytearray(length), bytearray(length)
    for i,row in enumerate(coeffs):
        for j,c in enumerate(row):
            if c:
                start = width*(i+stride*j)
                buf = negative if c<0 else positive
                buf[start:start+width] = abs(c).to_bytes(width, "little")
    return mpz(int.from_bytes(positive,"little"))-mpz(int.from_bytes(negative,"little"))


def direct_routh(coefficients, leading_minors):
    """Appendix B two-row recurrence with the positive row denominators cleared.

    The ordinary input is unnormalized. For row index i>=1 (starting at zero),
    its cleared first entry is D_i and its row denominator is D_(i-1).
    The last cleared first entry is a_m D_(m-1). All checkpoints below are exact.
    """
    m = len(coefficients)-1
    width = (m+2)//2
    older = coefficients[::2]
    previous = coefficients[1::2]
    older += [0]*(width-len(older))
    previous += [0]*(width-len(previous))
    older_den = previous_den = mpz(1)
    if previous[0] != leading_minors[1]:
        raise ValueError("Routh row 2 differs from the first Hurwitz minor")
    for i in range(2,m+1):
        if not previous[0] or not older_den:
            raise ValueError("Zero pivot in ordinary Routh recurrence")
        new = []
        for j in range(width-1):
            value, remainder = divmod(previous[0]*older[j+1] - older[0]*previous[j+1], older_den)
            if remainder:
                raise ValueError(f"Inexact fraction-free division in Routh row {i+1}")
            new.append(value)
        new.append(0)
        expected = leading_minors[i] if i < m else coefficients[-1]*leading_minors[m-1]
        if new[0] != expected:
            raise ValueError(f"Routh first column mismatch at row {i+1}")
        older_den, previous_den = previous_den, previous[0]
        older, previous = previous, new


def check(folder, k, mode, initial_polynomials):
    stem = f"P{k}_{mode}"
    with gzip.open(folder/"certificates"/(stem+".polynomials.json.gz"), "rt") as stream:
        saved = {key:block["coefficients"] for key,block in json.load(stream)["polynomials"].items()}
    coeff = initial_polynomials(k, mode)
    m = len(coeff)-1
    if coeff[0] != saved["A0"] or coeff[-1] != saved["Aend"]:
        raise ValueError(f"{stem}: wrong leading or constant coefficient")
    dx = max(len(p)-1 for p in coeff)
    stride = 1 + max((m-1)*dx, max(len(p)-1 for p in saved.values()))
    norm = max(sum(abs(c) for row in p for c in row) for p in coeff)
    bound = factorial(m-1) * max(1,norm)**(m-1)
    saved_bound = max(abs(c) for p in saved.values() for row in p for c in row)
    # Every coefficient of any determinant minus its stored candidate has
    # absolute value <= bound+saved_bound < B. Reduction of a zero evaluation
    # modulo B, one digit at a time, forces every coefficient of the difference to vanish.
    width = ((bound+saved_bound).bit_length()+7)//8
    packed = [encode(p,stride,width) for p in coeff]
    # Laplace-expand each minor along its last row. Subproblems retain the
    # first j rows of the Hurwitz matrix and a j-element subset of its columns.
    leading_minors = [mpz(1)]
    previous = {():mpz(1)}
    for j in range(1,m):
        current = {}
        for cols in combinations(range(m-1), j):
            total = mpz(0)
            for pos,col in enumerate(cols):
                index = 2*col-j+2
                if 0<=index<=m:
                    minor = previous[cols[:pos]+cols[pos+1:]]
                    if minor:
                        term = packed[index]*minor
                        total += term if (j-1-pos)%2==0 else -term
            current[cols] = total
        name = f"D{j}"
        if current[tuple(range(j))] != encode(saved[name],stride,width):
            raise ValueError(f"{stem}: failed exact polynomial identity for {name}")
        leading_minors.append(current[tuple(range(j))])
        previous = current
    direct_routh(packed, leading_minors)
    print(f"{stem}: all Hurwitz polynomial identities and {m+1} Routh first-column entries agree.", flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path,nargs="?",default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    folder = args.source.resolve()
    sys.path.insert(0,str(folder))
    from compute_routh import initial_polynomials
    for k in (1,2,3):
        for mode in ("semi","full"):
            check(folder, k, mode, initial_polynomials)
