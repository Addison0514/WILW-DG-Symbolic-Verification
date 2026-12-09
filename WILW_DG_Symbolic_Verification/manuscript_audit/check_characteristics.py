"""Full-parameter characteristic-polynomial identities for the two-cell matrices.

Build the semidiscrete coefficients from the printed boundary weights and the
nodal weak form. Use Newton sums (not the RK resultant) for the RK3 update.
The parameter grid is unisolvent for the cleared polynomials; it is not a test
of signs at sampled physical meshes.
"""
import sys
from math import comb
from pathlib import Path

import gmpy2
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from check_columns import nodal_blocks
from compute_routh import initial_polynomials
from check_paper_matrices import eta, t, published_flux

Q = gmpy2.mpq


def nodal_characteristic(k):
    den, weights = published_flux(k)
    A, B, lift, mean, jump = nodal_blocks(k)
    n = k+1
    zero = sp.zeros(1, n)
    moments = (mean.row_join(zero), zero.row_join(mean), jump.row_join(zero), zero.row_join(jump))
    base = B.row_join(sp.zeros(n)).col_join(A.row_join(B))
    ell = lift.col_join(sp.zeros(n, 1))
    coeff = base.charpoly().all_coeffs()
    # Rank-one determinant identity. The adjugate coefficients acting on ell
    # follow adj(sI-base)=(sI-base)^(-1) det(sI-base).
    acted = ell
    polys = [sp.Poly(den, eta, t, domain=sp.QQ)]
    for a in coeff[1:]:
        update = sum(w * (row * acted)[0] for w, row in zip(weights, moments))
        polys.append(sp.Poly(den*a - update, eta, t, domain=sp.QQ))
        acted = base * acted + a * ell
    scale = sp.ilcm(*[p.clear_denoms()[0] for p in polys])
    return [p.mul_ground(scale).set_domain(sp.ZZ) for p in polys]


def as_arrays(polys):
    return [[[int(p.nth(i, j)) for j in range(p.degree(1)+1)]
             for i in range(p.degree(0)+1)] for p in polys]


def horner(values, x):
    acc = 0
    for value in reversed(values):
        acc = acc*x + value
    return acc


def fix_eta(arrays, x):
    return [[horner(col, x) for col in zip(*a)] for a in arrays]


def rk_power_weights(m):
    # Ascending coefficients of R(w)^j, for 1 <= j <= m.
    R = [1, 1, Q(1,2), Q(1,6)]
    power = [1]
    result = []
    for _ in range(m):
        new = [0]*(len(power)+3)
        for i, a in enumerate(power):
            for l, b in enumerate(R):
                new[i+l] += a*b
        power = new
        result.append(power)
    return result


def cayley_matrix(m):
    # [s^(m-j)] (1+s)^(m-i) (1-s)^i for z=(1+s)/(1-s).
    return [[sum((-1)**b * comb(i,b) * comb(m-i,m-j-b)
                 for b in range(max(0,i-j), min(i,m-j)+1))
             for i in range(m+1)] for j in range(m+1)]


def rk_cayley(coeff, lam, powers, transform):
    m = len(coeff)-1
    a = [Q(c, coeff[0])*lam**i for i, c in enumerate(coeff)]
    # Newton sums for lambda*H up to the degree of R(w)^m.
    moments = [m]
    for j in range(1,3*m+1):
        v = sum(a[i]*moments[j-i] for i in range(1, min(j-1,m)+1))
        moments.append(-v - (j*a[j] if j<=m else 0))
    traces = [0]+[sum(w*b for w,b in zip(row,moments)) for row in powers]
    # Invert the Newton identities for the eigenvalues of R(lambda*H).
    q = [Q(1)]
    for j in range(1,m+1):
        q.append(-sum(q[j-i]*traces[i] for i in range(1,j+1))/j)
    return [sum(c*b for c,b in zip(row,q))*coeff[0]**3 for row in transform]


def check(k):
    polynomials = nodal_characteristic(k)
    m = len(polynomials)-1
    sem = initial_polynomials(k, "semi")
    for j, a in enumerate(sem):
        p = sp.Poly.from_dict({(i,l):v for i,row in enumerate(a) for l,v in enumerate(row) if v},
                              (eta,t), domain=sp.ZZ)
        if j == 0:
            native_leading = p
        if p*polynomials[0] != native_leading*polynomials[j]:
            raise ValueError(f"P{k} semidiscrete coefficient {j}: polynomial identity failed")
    print(f"P{k} semi: {m+1} nodal coefficients agree identically after monic normalization.", flush=True)
    # With constant lambda, the resultant with z-R(lambda*w) is homogeneous
    # of degree three in the cleared coefficients of the semidiscrete
    # characteristic polynomial. The Cayley transform preserves these bounds.
    dx = 3*max(p.degree(0) for p in polynomials)
    dv = 3*max(p.degree(1) for p in polynomials)
    lam = Q(13,100) if k == 3 else Q(1,2*k+1)
    parent = as_arrays(polynomials)
    candidate = initial_polynomials(k,"full")
    if any(len(a)>dx+1 or len(a[0])>dv+1 for a in candidate):
        raise ValueError("Computed RK3 polynomial exceeds the independent degree bounds")
    powers, transform = rk_power_weights(m), cayley_matrix(m)
    common_scale = None
    for x in range(dx+1):
        semi_at_x = fix_eta(parent,x)
        full_at_x = fix_eta(candidate,x)
        for v in range(1,dv+2):
            coeff = [horner(a,v) for a in semi_at_x]
            expected = rk_cayley(coeff, lam, powers, transform)
            obtained = [horner(a,v) for a in full_at_x]
            if common_scale is None:
                common_scale = Q(obtained[0])/expected[0]
                if common_scale <= 0:
                    raise ValueError("Unexpected polynomial normalization")
            if any(c != common_scale*w for c,w in zip(obtained,expected)):
                raise ValueError(f"P{k} RK3 polynomial identity failed at eta={x}, v={v}")
    print(f"P{k} full: {m+1} Cayley coefficients agree as polynomials "
          f"(bidegree bound {dx},{dv}; {(dx+1)*(dv+1)} exact tensor nodes).", flush=True)


if __name__ == "__main__":
    for degree in (1,2,3):
        check(degree)
