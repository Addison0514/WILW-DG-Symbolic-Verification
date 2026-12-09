"""Cross-check exported Routh columns with exact direct nodal DG + RK3.

The direct calculation uses physical-coordinate least squares, a nodal mass
matrix, the full two-cell determinant, and the Routh recurrence. Each tested
characteristic polynomial is normalized to be monic in the Routh variable.
"""
from functools import lru_cache
from pathlib import Path
import gzip
import json

import sympy as sp

ROOT = Path(__file__).resolve().parent
X, S = sp.symbols("x s")
Q = sp.Rational


@lru_cache(None)
def nodal_blocks(k):
    """Weak DG on [0,1] using the manuscript's equally spaced midpoint nodes."""
    n = k + 1
    nodes = [Q(2*i+1, 2*n) for i in range(n)]
    basis = sp.Matrix([sp.expand(sp.prod((X-b)/(a-b) for b in nodes if a != b))
                       for a in nodes])
    left, right = basis.subs(X, 0), basis.subs(X, 1)
    mass = (basis * basis.T).integrate((X, 0, 1))
    stiff = (basis.diff(X) * basis.T).integrate((X, 0, 1))
    M1 = mass.inv()
    mean = basis.integrate((X, 0, 1)).T
    jump = (right-left).T
    return M1*left*right.T, M1*(stiff-right*right.T), M1*left, mean, jump


def boundary_matrix(k, eta, h):
    A, B, lift, mean, jump = nodal_blocks(k)
    n = k+1
    powers = range(1, 3) if k == 1 else range(k-1, k+2)
    ends = [(eta*h, (eta+1)*h), ((eta+1)*h, (eta+2)*h)]
    integrals = [[(b**(m+1)-a**(m+1))/(m+1) for m in powers] for a, b in ends]
    trace = sp.Matrix([[(eta*h)**m for m in powers]])
    zero = sp.zeros(1, n)
    rhs = (h*mean).row_join(zero).col_join(zero.row_join(h*mean))
    if k == 1:
        flux = trace*sp.Matrix(integrals).inv()*rhs
    else:
        differences = [[b**m-a**m for m in powers] for a, b in ends]
        weight = sp.diag(1, 1, h**2, h**2)
        design = weight*sp.Matrix(integrals+differences)
        rhs = weight*rhs.col_join(jump.row_join(zero)).col_join(zero.row_join(jump))
        flux = trace*(design.T*design).inv()*design.T*rhs
    base = B.row_join(sp.zeros(n)).col_join(A.row_join(B))
    return base + lift.col_join(sp.zeros(n, 1))*flux


def cayley(coeffs):
    """Coefficients of (1-s)^m p((1+s)/(1-s)), highest powers first."""
    n = len(coeffs)-1
    terms = sum(a*(1+S)**(n-i)*(1-S)**i for i, a in enumerate(coeffs))
    return sp.Poly(terms, S).all_coeffs()


def first_column(coeffs):
    """Ordinary Routh array populated row by row with exact rationals."""
    n = len(coeffs)
    normalized = [a/coeffs[0] for a in coeffs]
    width = (n+1)//2
    older = normalized[::2] + [0]*(width-len(normalized[::2]))
    previous = normalized[1::2] + [0]*(width-len(normalized[1::2]))
    result = [older[0], previous[0]]
    for _ in range(n-2):
        if previous[0] == 0:
            raise ArithmeticError("zero Routh pivot in independent evaluation")
        row = [older[j+1]-older[0]*previous[j+1]/previous[0] for j in range(width-1)] + [0]
        result.append(row[0])
        older, previous = previous, row
    return result


def direct_column(k, kind, eta, h):
    H = boundary_matrix(k, eta, h)
    if kind == "semi":
        coeffs = H.charpoly().all_coeffs()
    else:
        lam = Q(13, 100) if k == 3 else Q(1, 2*k+1)
        Z = lam*H
        G = sp.eye(H.rows) + Z + Z**2/2 + Z**3/6
        coeffs = cayley(G.charpoly().all_coeffs())
    return first_column(coeffs)


def load_case(k, kind):
    filename = ROOT / "certificates" / f"P{k}_{kind}.json"
    data = json.loads(filename.read_text())
    rows = data["rows"]
    if len(rows) != 2*(k+1)+1:
        raise ValueError(f"Incomplete Routh column in {filename}")
    return data


def load_polynomials(k, kind):
    path = ROOT / "certificates" / f"P{k}_{kind}.polynomials.json.gz"
    with gzip.open(path, "rt") as f:
        return json.load(f)["polynomials"]


def homogeneous_horner(values, numerator, denominator):
    """Return q**degree P(p/q) for ascending integer power coefficients."""
    acc = values[-1]
    power = denominator
    for c in reversed(values[:-1]):
        acc = acc*numerator + c*power
        power *= denominator
    return acc


def eval_polynomial(coeffs, eta, v):
    a, b = map(int, eta.as_numer_denom())
    c, d = map(int, v.as_numer_denom())
    ny = max(len(row) for row in coeffs)-1
    rows = [homogeneous_horner(row, c, d)*d**(ny+1-len(row)) for row in coeffs]
    return Q(homogeneous_horner(rows, a, b), b**(len(rows)-1)*d**ny)


def evaluate(rows, polys, eta, v):
    @lru_cache(None)
    def term(name):
        return eval_polynomial(polys[name]["coefficients"], eta, v)

    return [sp.S.One*v**row["power"]*sp.prod(term(key) for key in row["numerator"]) /
            sp.prod(term(key) for key in row["denominator"]) for row in rows]


def check():
    for k in (1, 2, 3):
        for kind in ("semi", "full"):
            rows = load_case(k, kind)["rows"]
            polys = load_polynomials(k, kind)
            for eta, h in [(Q(0), Q(1,64)), (Q(2,3), Q(1,8)),
                           (Q(99,100), Q(64,125)), (Q(1), Q(1))]:
                calc = direct_column(k, kind, eta, h)
                saved = evaluate(rows, polys, eta, h**2)
                if len(calc) != len(rows):
                    raise ValueError(f"P{k} {kind}: unexpected degree at eta={eta}, h={h}")
                for j, (actual, exported, row) in enumerate(zip(calc, saved, rows), 1):
                    if actual != exported or int(sp.sign(actual)) != row["sign"]:
                        raise ValueError(f"P{k} {kind} row {j}: mismatch at eta={eta}, h={h}")
            half = Q(1,2)
            encoded = evaluate(rows, polys, half, half)
            if encoded != [Q(row["value_at_half"]) for row in rows]:
                raise ValueError(f"P{k} {kind}: mismatch in rational checkpoint")
            print(f"P{k} {kind}: all {len(rows)} rows agree at four rational meshes "
                  f"and reproduce the archived (eta,v)=(1/2,1/2) checkpoint.")


if __name__ == "__main__":
    check()
