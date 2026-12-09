"""Exact two-cell WILW characteristic polynomial reconstructed from the DG weak form."""
from itertools import combinations

import sympy as sp

eta, t = sp.symbols('eta t')


def reconstruction(k):
    """Return (common denominator, four numerators) for the flux weights.

    The data are (mean1, mean2, jump1, jump2) with jump=right-left.
    Physical least squares premultiplies derivative residuals by h**2.
    After division by the common h, the normalized rows are [M; h J].
    Each 3-row interpolant contributes det(Minor)**2 times its weight
    to the least-squares solution, by Cauchy–Binet and Cramer's rule.
    Each contribution has a factor t; cancel it to extend the result to t=0.
    """
    powers = (1, 2) if k == 1 else tuple(range(k-1, k+2))
    def moment(j, m):
        a = eta+j
        return sp.expand(((a+1)**(m+1) - a**(m+1)) / (m+1))
    def jump(j, m):
        a = eta+j
        return sp.expand((a+1)**m - a**m)
    data = sp.Matrix([[function(j, m) for m in powers]
                      for function in (moment, jump) for j in (0, 1)])
    trace = sp.Matrix([[eta**m for m in powers]])
    if k == 1:
        means = data[:2, :]
        numer = list(trace * means.adjugate()) + [0, 0]
        return means.det().expand(), [sp.expand(q) for q in numer]
    denom = 0
    numer = [0]*4
    for subset in combinations(range(4), 3):
        minor = data[list(subset), :]
        det = minor.det().expand()
        weights = t**(sum(i >= 2 for i in subset)-1)
        denom += det**2 * weights
        for idx, q in zip(subset, trace*minor.adjugate()):
            numer[idx] += det * weights * q
    return sp.expand(denom), [sp.expand(q) for q in numer]


def boundary_polynomial(k):
    """Coefficients, highest power first, of a positive multiple of det(sI-S)."""
    size = k+1
    # Shifted Legendre P_i(2x-1), x in [0,1]. Mass = diag(1/(2i+1)).
    left_lift = sp.Matrix([(2*i+1)*(-1)**i for i in range(size)])
    right = sp.ones(1, size)
    mean = sp.eye(size)[0, :]
    jump = sp.Matrix([[1-(-1)**i for i in range(size)]])
    B = sp.Matrix(size, size, lambda i, j:
                  (2*i+1)*(1 if i > j and (i-j) % 2 == 1 else -1))
    S0 = B.row_join(sp.zeros(size)).col_join((left_lift*right).row_join(B))
    lift = left_lift.col_join(sp.zeros(size, 1))
    rows = [mean.row_join(sp.zeros(1, size)), sp.zeros(1, size).row_join(mean),
            jump.row_join(sp.zeros(1, size)), sp.zeros(1, size).row_join(jump)]
    base = S0.charpoly().all_coeffs()
    # For a rank-one update det(sI-S0-lift*b) is affine in b.
    deltas = [[v-r for v, r in zip((S0+lift*row).charpoly().all_coeffs(), base)]
              for row in rows]
    denom, numer = reconstruction(k)
    result = [sp.Poly(denom*v + sum(n*delta[j] for n, delta in zip(numer, deltas)),
                      eta, t, domain=sp.QQ) for j, v in enumerate(base)]
    scale = sp.ilcm(*[a.clear_denoms()[0] for a in result])
    common = sp.igcd(*[int(a.content()*scale) for a in result])
    return [sp.Poly(a.as_expr()*scale/common, eta, t, domain=sp.ZZ) for a in result]
