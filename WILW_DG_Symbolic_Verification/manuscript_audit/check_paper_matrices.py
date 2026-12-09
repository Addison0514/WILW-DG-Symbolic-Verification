"""Exact transcription audit for Eqs. (2.26)-(2.27) and Appendix A.
This script uses the Python modules in the supplement root.
The nodal blocks are transcribed from the revised manuscript on the reference cell [0,1].
"""
from pathlib import Path

import sys

import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend_boundary import eta, t, reconstruction
from check_columns import nodal_blocks


def matrix(source):
    return sp.Matrix([[sp.Rational(q) for q in row.split(",")] for row in source.split(";")])

# Nodal A and B as printed, after division by the mass matrix.
printed_blocks = {
    1: ('-5/4,15/4;1/4,-3/4', '-7/4,-3/4;11/4,-9/4'),
    2: ('23/16,-115/24,115/16;-9/16,15/8,-45/16;-1/16,5/24,-5/16',
        '-43/16,-29/24,1/16;69/16,-15/8,-15/16;-19/16,139/24,-71/16'),
    3: ('-2865/2048,12033/2048,-20055/2048,20055/2048;'
        '1685/2048,-7077/2048,11795/2048,-11795/2048;'
        '-365/2048,1533/2048,-2555/2048,2555/2048;'
        '-615/2048,2583/2048,-4305/2048,4305/2048',
        '-15109/6144,-4521/2048,255/2048,403/6144;'
        '43577/6144,-7699/2048,-1115/2048,-959/6144;'
        '-11761/6144,10747/2048,-5629/2048,-7097/6144;'
        '-4723/6144,-7983/2048,21993/2048,-43211/6144')}

# Appendix A writes each polynomial as p(eta)+t*q(eta); these lists are
# in ascending eta powers. The first pair is the common denominator.
printed_weights = {
    2: [([26,228,762,1224,1026,432,72], [18,0,1152,3456,3744,1728,288]),
        ([161,933,1810,1605,672,108], [72,684,1764,1872,864,144]),
        ([4,45,145,195,114,24], [-63,897,2862,3120,1440,240]),
        ([47,291,622,579,240,36], [72,-468,-1692,-1872,-864,-144]),
        ([20,129,293,297,138,24], [27,-147,-558,-624,-288,-48])],
    3: [([656,8112,47292,168116,401409,673020,810130,706440,444705,198000,59400,10800,900],
         [1156,10536,28692,13824,2976,246240,822480,1272960,1152720,648000,223200,43200,3600]),
        ([14172,124138,502053,1190406,1813830,1855680,1294905,610720,186900,33600,2700],
         [3360,34560,179400,556920,1095240,1405080,1186560,651600,223200,43200,3600]),
        ([48,552,3204,11364,26146,40035,41010,27665,11760,2850,300],
         [-8373,-55353,-82293,141477,662734,1063380,966240,541980,186240,36000,3000]),
        ([2532,25078,113643,302346,515250,582240,439575,218320,68100,12000,900],
         [11040,80640,169800,-13320,-616440,-1163880,-1121760,-644400,-223200,-43200,-3600]),
        ([432,4392,20484,56388,100146,118995,95490,51085,17460,3450,300],
         [1701,12745,28641,4371,-88346,-179220,-178920,-105180,-36960,-7200,-600])]}


printed_lifting = {
    1: ('5/4,5/4;-1/4,-1/4',None),
    2: ('23/16,23/24,23/16;-9/16,-3/8,-9/16;-1/16,-1/24,-1/16',
        '-23/4,0,23/4;9/4,0,-9/4;1/4,0,-1/4'),
    3: ('2483/2048,2101/2048,2101/2048,2483/2048;-4381/6144,-3707/6144,-3707/6144,-4381/6144;'
        '949/6144,803/6144,803/6144,949/6144;533/2048,451/2048,451/2048,533/2048',
        '-2865/256,4011/256,-4011/256,2865/256;1685/256,-2359/256,2359/256,-1685/256;'
        '-365/256,511/256,-511/256,365/256;-615/256,861/256,-861/256,615/256')
}

def published_flux(k):
    if k == 1:
        den = 6*eta**2 + 12*eta + 4
        return den, [eta*(9*eta+14), -eta*(3*eta+2), 0, 0]
    pieces = [sum((a+b*t)*eta**i for i, (a,b) in enumerate(zip(low, high)))
              for low, high in printed_weights[k]]
    den, l1, l2, l3, l4 = pieces
    half = sp.Rational(1, 2) if k == 3 else sp.S.One
    # The paper orders the weights by cell; the assembled rows below by moment.
    return den, [eta**(k-1)*v for v in (half*l1, -half*l3, -l2, l4)]


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def check_modal_similarity(k, A, B, lift, mean, jump):
    """Exact nodal/modal change of coordinates for each constant block of H."""
    n = k + 1
    T = sp.Matrix(n, n, lambda i,j: sp.legendre(j, 2*sp.Rational(2*i+1,2*n)-1))
    l = sp.Matrix([(2*i+1)*(-1)**i for i in range(n)])
    M = sp.Matrix(n, n, lambda i,j: (2*i+1)*(1 if i>j and (i-j)%2==1 else -1))
    require(B*T == T*M and A*T == T*l*sp.ones(1,n), f"P{k}: interior basis change")
    require(T*l == lift and mean*T == sp.eye(n)[0,:], f"P{k}: lift and mean basis change")
    require(jump*T == sp.Matrix([[1-(-1)**i for i in range(n)]]), f"P{k}: trace basis change")


def check():
    for k in (1,2,3):
        A,B,lift,mean,jump = nodal_blocks(k)
        check_modal_similarity(k,A,B,lift,mean,jump)
        Apr,Bpr = map(matrix,printed_blocks[k])
        require(Apr==A and Bpr==B, f"P{k}: corrected nodal matrices")
        K2,K3=printed_lifting[k]
        require(matrix(K2)==lift*mean, f'P{k}: K2')
        if k!=1:
            require(matrix(K3)==lift*jump, f'P{k}: K3')
        den, nums = reconstruction(k)
        paper_den, paper_num = published_flux(k)
        scale = {1:6, 2:36, 3:450}[k]
        require(sp.expand(paper_den - scale*den)==0, f"P{k}: flux denominator")
        for j, (actual, printed) in enumerate(zip(nums, paper_num), 1):
            require(sp.expand(actual*paper_den - printed*den)==0, f"P{k}: flux weight {j}")
        print(f"P{k}: nodal matrices, change of basis and boundary weights verified.")


if __name__ == '__main__':
    check()
