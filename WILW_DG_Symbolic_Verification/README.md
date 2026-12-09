# Exact Routh–Bernstein verification for the WILW–DG boundary treatment (V2)

This supplement reproduces the spectral calculations in Theorems 2.1 and 2.2 for the two-cell inflow block in (2.25). The six text files give the complete first columns of the Routh tables. The [manuscript Table C.1](table_c1.md) gives the characteristic polynomial degree, the highest degree in each parameter and the total coefficient count for each case. The [detailed table](appendix_c_table.md) gives the bidegree and coefficient count for each polynomial used in the sign test.

## Reproduce the results

From this folder, run

```sh
conda env create -f environment.yml
conda run -n wilw-routh python reproduce.py
```

With the dependencies already installed, run `python reproduce.py`. The calculation was verified on macOS with an x86-64 Conda environment with CPython 3.9.7, SymPy 1.9 and gmpy2 2.0.8 linked to GMP 6.2.1. The program regenerates both tables and the six text files. It also regenerates the supplied `certificates/` with exact polynomial coefficients and Bernstein sign statistics and checks the results against `reference_sha256.json`. The final check reports 22,360 exact Bernstein coefficient signs and 42 Routh first-column entries.

To check the supplied Bernstein certificates directly using Python 3.9 and its standard library, run `python manuscript_audit/verify_bernstein.py`. This checks the signs against the supplied integer polynomial coefficients. The full command above also derives the polynomials from the DG boundary operator.

## The first-column entries of the Routh tables

| DG degree | Spectral degree | Rows per first column | Semidiscrete results | RK3 results | Bernstein coefficients (semidiscrete / RK3) |
|---:|---:|---:|:---|:---|---:|
| 1 | 4 | 5 | [TXT](P1/Routh_First_Column_Semi.txt) | [TXT](P1/Routh_First_Column_Full.txt) | 18 / 50 |
| 2 | 6 | 7 | [TXT](P2/Routh_First_Column_WILW_P2_Semi.txt) | [TXT](P2/Routh_First_Column_WILW_P2_Full.txt) | 439 / 3,369 |
| 3 | 8 | 9 | [TXT](P3/Routh_First_Column_WILW_P3_Semi.txt) | [TXT](P3/Routh_First_Column_WILW_P3_Full.txt) | 2,066 / 16,418 |

Each file starts with the symbolic first column and gives exact values at a reference point, followed by the integer coefficients needed to reconstruct every entry. In the output, `A0` and `Aend` are the leading and constant coefficients of the working polynomial, and `Dj` denotes its leading Hurwitz determinant of order $j$. The spectral degree is the degree in the eigenvalue variable. A sign-test polynomial of bidegree $(d,e)$ in the two parameters has $(d+1)(e+1)$ Bernstein coefficients. The count includes each named polynomial once per case. All 22,360 coefficients tested across the six cases were strictly positive.

## Parameters and normalization

The physical range is $0\leq\eta=\delta/h<1$ and $0<h\leq1$. For $k=1,2,3$, respectively, the RK3 calculations use the exact ratios $\lambda=\Delta t/h=1/3,1/5,13/100$. The second polynomial variable is $v=h^2$ throughout. The $k=1$ polynomials depend only on $\eta$.

For $k=3$, let $H$ be the $8\times8$ boundary block in (2.25) and $R(z)=1+z+z^2/2+z^3/6$. The RK3 update is $G=R((13/100)H)$. With $s=(z-1)/(z+1)$, the polynomial used for the Routh test is a scalar multiple of
$$
(1-s)^8\det\!\left(\frac{1+s}{1-s}I-G\right)=\det\!\left(I-G+s(I+G)\right).
$$
To construct it in integer arithmetic, write the denominator-cleared spatial characteristic polynomial as $P(q)=\sum_{i=0}^8 p_i(\eta,v)q^{8-i}$. The substitution $u=13q$ gives $13^8P(u/13)$. Eliminating $u$ between this polynomial and $u^3+300u^2+60{,}000u+6{,}000{,}000(1-z)$ gives the RK3 characteristic polynomial up to a scalar independent of $z$. The code applies the Möbius substitution and removes the common integer content. For the resulting polynomial $A_0s^8+\cdots+A_8$, let $D_j$ be its $j$th leading Hurwitz determinant. After division of the polynomial by $A_0$, the nine Routh first-column entries are
$$
1,\quad D_1/A_0,\quad D_j/(A_0D_{j-1})\ (2\leq j\leq7),\quad A_8/A_0 .
$$
The file for the fully discrete $k=3$ case gives all nine rows, including the integer coefficient arrays for $A_0$, $A_8$ and $D_1,\dots,D_7$. Positivity of their Bernstein coefficients on $[0,1]^2$ certifies positivity of the first column throughout the physical parameter range.

The Cayley polynomial retains degree eight because its leading coefficient is nonzero, so the transform excludes an amplification factor of $-1$. The strict Routh signs thus place all boundary-update eigenvalues in the open unit disk. At $\eta=0$ the two-cell spatial block is block lower triangular with two diagonal blocks $B$, which also certifies the interior update $R((13/100)B)$. The block lower triangular form of the full update after grouping the first two cells then gives the same spectral inclusion on each fixed grid.

The files use polynomials normalized to leading coefficient one. In Appendix D the five fully discrete entries for $k=1$ use the denominator-cleared transformed polynomial in (2.30). Divide each printed entry by the same positive first entry $R_{1,1}$ to obtain the corresponding entry in the supplement.

## Calculation and independent checks

- `backend_boundary.py` constructs the two-cell operator from the homogeneous DG weak form and the WILW reconstruction. For $k=2,3$, the prescribed boundary data are enforced exactly and each physical first-derivative integral residual is multiplied by $h^2$ before squaring.
- `compute_routh.py` forms the semidiscrete characteristic polynomial or the Möbius-transformed RK3 characteristic polynomial. It computes the Hurwitz determinants and checks the signs of the Bernstein coefficients in exact integer arithmetic. `write_first_column.py` exports the rows and polynomial coefficients.
- `check_columns.py` checks the 42 entries against direct Routh recursion at four rational parameter pairs. The scripts in `manuscript_audit/` independently check the manuscript matrices, characteristic polynomials, Hurwitz determinants and Bernstein signs. All checks run through `reproduce.py`.
