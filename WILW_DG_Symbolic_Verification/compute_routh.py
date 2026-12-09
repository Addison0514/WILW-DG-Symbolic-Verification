"""Generate exact monic Routh first columns directly from the homogeneous two-cell DG operator.

Usage: python compute_routh.py [--degree {1,2,3}] [--mode {semi,full}]
Dependencies: SymPy, gmpy2. Outputs are written beside this script.
"""
import argparse
import gzip
import json
from fractions import Fraction
from functools import reduce
from math import comb, factorial, gcd
from pathlib import Path
from time import monotonic

import gmpy2 as gmp

from backend_boundary import boundary_polynomial
from write_first_column import export

OUTPUT = Path(__file__).resolve().parent / 'certificates'


def interpolate(values, start=0):
    """Integer monomial coefficients from consecutive integer samples, exact Newton interpolation."""
    terms = []
    for j in range(len(values)):
        q, rem = divmod(values[0], factorial(j))
        assert rem == 0
        terms.append(q)
        values = [b-a for a,b in zip(values, values[1:])]
    a = [terms[-1]]
    for j in range(len(terms)-2, -1, -1):
        x = start+j
        a = [terms[j]-x*a[0], *[u-x*v for u,v in zip(a, a[1:])], a[-1]]
    return a


def trim(a):
    while len(a)>1 and not any(a[-1]):
        a.pop()
    end = max((j for row in a for j,c in enumerate(row) if c), default=0)
    return [row[:end+1] for row in a]


def resultant(p, denom, z):
    """Resultant of P and u^3+3 d u²+6 d²u+6d³(1-z), via the 3-dimensional quotient."""
    q0, q1, q2 = 6*denom**3*(z-1), -6*denom**2, -3*denom
    def times_u(col):
        a,b,c = col
        return (q0*c,a+q1*c,b+q2*c)
    col = (0,0,0)
    for a in p:
        b,c,d = times_u(col)
        col = (a+b,c,d)
    x,y,t = col
    a,b,c = times_u(col)
    u,v,w = times_u((a,b,c))
    return x*(b*w-v*c)-a*(y*w-v*t)+u*(y*c-b*t)


def initial_polynomials(k, mode):
    polys = boundary_polynomial(k)
    m = len(polys)-1
    if mode == 'semi':
        return [trim([[int(p.nth(i,j)) for j in range(int(p.degree(1))+1)]
                      for i in range(int(p.degree(0))+1)]) for p in polys]
    step_ratio = Fraction(13, 100) if k == 3 else Fraction(1, 2*k+1)
    numer, denom = step_ratio.numerator, step_ratio.denominator
    terms = [[(i,j,int(c)) for (i,j),c in p.terms()] for p in polys]
    deg_x = 3*max(int(p.degree(0)) for p in polys)
    # The resultant is homogeneous of degree three in the input coefficients.
    deg_v = 3*max(int(p.degree(1)) for p in polys)
    cayley = [[sum(comb(j,l)*comb(m-j,i-l)*(-1)**(i-l)
                   for l in range(max(0,i+j-m),min(i,j)+1))
               for j in range(m+1)] for i in range(m,-1,-1)]
    grid = []
    for x in range(deg_x+1):
        samples = []
        for t in range(deg_v+1):
            # For lambda = a/d use u = a*s. The polynomial of u has
            # coefficients a^i P_i, and the RK3 stability polynomial uses u/d.
            coeffs = [numer**i * sum(c*x**j*t**l for j,l,c in coefficients)
                      for i, coefficients in enumerate(terms)]
            pz = interpolate([resultant(coeffs, denom, z) for z in range(m+1)])
            samples.append([sum(a*b for a,b in zip(row,pz)) for row in cayley])
        grid.append([interpolate(list(col)) for col in zip(*samples)])
    result = []
    for i in range(m+1):
        columns = [interpolate([row[i][j] for row in grid]) for j in range(deg_v+1)]
        result.append(trim([list(row) for row in zip(*columns)]))
    content = reduce(gcd, (abs(c) for a in result for row in a for c in row))
    if result[0][0][0] < 0:
        content = -content
    return [[[c//content for c in row] for row in a] for a in result]


def to_mpz(data):
    return gmp.mpz(int.from_bytes(data, 'little'))


class PackedRing:
    """Evaluate eta=B, v=B^stride. Rigorous digit and degree bounds make decoding lossless."""
    def __init__(self, polys, m):
        dx = max(len(a)-1 for a in polys)
        self.stride = 1+(m-1)*dx
        largest = max(sum(abs(c) for row in a for c in row) for a in polys)
        # Every subdeterminant of order <=m-1 has l1 norm <= (m-1)! largest^{m-1}.
        bound = factorial(m-1)*largest**(m-1)
        self.width = (bound.bit_length()+1+7)//8
        self.half = 1<<(8*self.width-1)

    def pack(self, a):
        width = self.width
        size = self.stride*(len(a[0])-1)+len(a)
        plus, minus = bytearray(size*width), bytearray(size*width)
        for i,row in enumerate(a):
            for j,c in enumerate(row):
                if c:
                    at = width*(i+self.stride*j)
                    (plus if c>=0 else minus)[at:at+width] = abs(c).to_bytes(width,'little')
        return to_mpz(plus)-to_mpz(minus)

    def unpack(self, number, dx, dv):
        width = self.width
        size = self.stride*dv+dx+1
        bias = to_mpz((bytes(width-1)+b'\x80')*size)
        total = number+bias
        assert total >= 0
        data = int(total).to_bytes(width*size, 'little')
        a = [[0]*(dv+1) for _ in range(dx+1)]
        for j in range(dv+1):
            for i in range(dx+1):
                at = (i+self.stride*j)*width
                a[i][j] = int.from_bytes(data[at:at+width],'little')-self.half
            if j < dv:
                stop = (j+1)*self.stride*width
                assert data[at+width:stop] == (bytes(width-1)+b'\x80')*(self.stride-dx-1)
        return trim(a)


def determinants(polys):
    """A single exact Bareiss elimination returns all leading Hurwitz determinants."""
    m = len(polys)-1
    ring = PackedRing(polys,m)
    p = [ring.pack(a) for a in polys]
    a = [[p[2*j-i+1] if 0<=2*j-i+1<=m else 0 for j in range(m-1)] for i in range(m-1)]
    previous = 1
    dx = max(len(v)-1 for v in polys)
    dy = max(len(v[0])-1 for v in polys)
    for k in range(m-1):
        pivot = a[k][k]
        assert pivot
        yield ring.unpack(pivot, dx*(k+1), dy*(k+1))
        for i in range(k+1,m-1):
            for j in range(k+1,m-1):
                num = a[i][j]*pivot - a[i][k]*a[k][j]
                a[i][j] = gmp.divexact(num,previous)
        previous = pivot


def scaled_bernstein(a):
    """Integer coefficients = binom(dx,i)binom(dv,j) times actual Bernstein coefficients."""
    def transform(row):
        # Homogeneous Horner transform: Q_i(u)=(1+u)Q_{i-1}(u)+a_i u^i.
        result = [row[0]]
        for i in range(1,len(row)):
            result.append(row[i])
            for j in range(i,0,-1):
                result[j] += result[j-1]
        return result
    along_v = [transform(row) for row in a]
    return [transform(col) for col in zip(*along_v)]


def at_half(a):
    nx, ny = len(a)-1,len(a[0])-1
    return Fraction(sum(v<<(nx+ny-i-j) for i,row in enumerate(a) for j,v in enumerate(row)), 1<<(nx+ny))


def compute(k, mode):
    start = monotonic()
    print('Computing',k,mode,flush=True)
    coeff = initial_polynomials(k, mode)
    m = len(coeff)-1
    stem = f'P{k}_{mode}'
    summary = {'case':stem, 'variables':['eta','t=h^2'], 'normalization':'monic in s',
               'polynomials':{}, 'rows':[]}
    dictionary = {}
    half = {}
    signs = {}
    def add(name, a):
        bern = scaled_bernstein(a)
        minimum = min(min(row) for row in bern)
        maximum = max(max(row) for row in bern)
        if minimum > 0:
            signs[name] = 1
        elif maximum < 0:
            signs[name] = -1
        else:
            raise ValueError(f'{stem}: {name} strict sign unresolved: [{minimum}, {maximum}]')
        half[name] = at_half(a)
        summary['polynomials'][name] = {
            'degree':[len(a)-1,len(a[0])-1], 'bernstein_count':len(a)*len(a[0]),
            'min_scaled':str(minimum),'max_scaled':str(maximum), 'sign':signs[name]}
        dictionary[name] = {'coefficients':a}
        print(f'{name}: degree {len(a)-1},{len(a[0])-1}; scaled Bernstein sign {signs[name]:+d}; '
              f'{monotonic()-start:.1f}s',flush=True)
    add('A0',coeff[0]); add('Aend',coeff[-1])
    for j,minor in enumerate(determinants(coeff),1):
        add(f'D{j}',minor)
    for j in range(m+1):
        num = [] if j==0 else ['Aend' if j==m else f'D{j}']
        den = [] if j==0 else ['A0'] + ([f'D{j-1}'] if 1<j<m else [])
        val = Fraction(1)
        sign = 1
        for key in num:
            val *= half[key]
            sign *= signs[key]
        for key in den:
            val /= half[key]
            sign *= signs[key]
        if sign != 1 or val <= 0:
            raise ValueError(f"{stem}: Routh row {j+1} is not strictly positive")
        summary['rows'].append({'row':j+1,'power':0,'numerator':num,'denominator':den,
                                'value_at_half':str(val),'sign':sign})
    OUTPUT.mkdir(exist_ok=True)
    filename = stem+'.polynomials.json.gz'
    summary['polynomial_file'] = filename
    with gzip.open(OUTPUT/filename,'wt',encoding='utf-8',compresslevel=6) as f:
        json.dump({'variables':['eta','v'],'polynomials':dictionary},f,separators=(',',':'))
    (OUTPUT/(stem+'.json')).write_text(json.dumps(summary,indent=2)+'\n')
    export(k,mode)
    print(f'Finished {stem} in {monotonic()-start:.1f}s',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--degree',choices=(1,2,3),type=int)
    parser.add_argument('--mode',choices=('semi','full'))
    args=parser.parse_args()
    for k in ([args.degree] if args.degree else [1,2,3]):
        for case in ([args.mode] if args.mode else ['semi','full']):
            compute(k,case)
