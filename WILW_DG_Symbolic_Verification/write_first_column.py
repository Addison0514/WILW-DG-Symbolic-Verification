"""Write the complete normalized Routh column and all its polynomial coefficients."""
import argparse
import gzip
import json
import os
import tempfile
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def value_at_half(coefficients):
    """Evaluate at eta = v = 1/2 with a common positive power-of-two denominator."""
    degree_eta = len(coefficients) - 1
    degree_v = max(len(row) for row in coefficients) - 1
    exponent = degree_eta + degree_v
    total = sum(c << (exponent - i - j) for i, row in enumerate(coefficients)
                for j, c in enumerate(row) if c)
    return Fraction(total, 1 << exponent)


def product(names, values):
    result = Fraction(1)
    for name in names:
        result *= values[name]
    return result


def expression(row):
    top = '*'.join(row['numerator']) or '1'
    bottom = '*'.join(row["denominator"])
    return f'({top})/({bottom})' if bottom else top


@contextmanager
def atomic_text(target):
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix='.routh_')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as out:
            yield out
        os.replace(tmp, target)
    finally:
        Path(tmp).unlink(missing_ok=True)


def export(k, mode):
    stem = f'P{k}_{mode}'
    base = ROOT / 'certificates'
    summary = json.loads((base / (stem + '.json')).read_text())
    with gzip.open(base / (stem + '.polynomials.json.gz'), 'rt', encoding='utf-8') as data:
        polys = json.load(data)['polynomials']
    rows = summary['rows']
    if [r['row'] for r in rows] != list(range(1, 2*(k+1)+2)):
        raise ValueError(f'{stem}: incomplete or unordered Routh column')
    var = 'v'
    values = {name: value_at_half(p['coefficients']) for name, p in polys.items()}
    for row in rows:
        if row['power'] != 0:
            raise ValueError(f'{stem}: expected an unscaled Routh row for fixed lambda')
        val = product(row['numerator'], values)
        val /= product(row['denominator'], values)
        if val != Fraction(row['value_at_half']):
            raise ValueError(f"{stem}: coefficient check failed in R({row['row']},1)")
    suffix = f'WILW_P{k}_' if k != 1 else ''
    target = ROOT / f'P{k}' / f'Routh_First_Column_{suffix}{mode.title()}.txt'
    target.parent.mkdir(parents=True, exist_ok=True)
    with atomic_text(target) as out:
        print(f'WILW P{k} | {mode} | exact Routh first column', file=out)
        print('Object: two-cell inflow block. Normalization: analyzed polynomial monic in s.', file=out)
        if k == 3 and mode == 'full':
            print('Direct step: lambda = 13/100, Delta t = 13*h/100.', file=out)
        elif mode == 'full':
            print(f'Direct step: lambda = 1/{2*k+1}, Delta t = h/{2*k+1}.', file=out)
        print('v = h^2.' + (' P1 coefficients are independent of v.' if k == 1 else ''), file=out)
        if mode == 'full':
            print('Cayley variable s = (z-1)/(z+1), where z is an RK3 amplification factor.', file=out)
            print('Multiply every listed row by det(I+G) for the unnormalized polynomial det(I-G+s(I+G)).', file=out)
        print(f'Physical parameter range: 0 <= eta = delta/h < 1, 0 < {var} <= 1.', file=out)
        print('Every named polynomial used below is given explicitly in the coefficient tables.\n', file=out)
        for row in rows:
            print(f"R({row['row']},1) = {expression(row)}", file=out)
        print(f'\nExact certification and reference values at (eta,{var})=(1/2,1/2)', file=out)
        for row in rows:
            print(f"row {row['row']}: sign {row['sign']:+d}; value {row['value_at_half']}", file=out)
        print(f'\nInteger coefficients. For each name P, P(eta,{var}) = sum_i sum_j c[i,j]*eta^i*{var}^j.', file=out)
        print('Each printed line gives i and the full list [c[i,0],c[i,1],...]. Missing higher powers are zero.', file=out)
        for name, p in polys.items():
            print('\n' + name, file=out)
            for i, coeff in enumerate(p['coefficients']):
                print(f"i={i}: [" + ','.join(map(str, coeff)) + ']', file=out)
    print(f'{stem}: exported {len(rows)} exact entries to {target.relative_to(ROOT)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--degree', type=int, choices=(1, 2, 3))
    parser.add_argument('--mode', choices=('semi', 'full'))
    args = parser.parse_args()
    for degree in ([args.degree] if args.degree else (1, 2, 3)):
        for mode in ([args.mode] if args.mode else ('semi', 'full')):
            export(degree, mode)
