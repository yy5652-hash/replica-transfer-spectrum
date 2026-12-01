"""Exact rational checks of Theorems A and B on the source's k! x k! matrix.

For each fixture (k, d, D) the matrix C_k = W diag(d^c) G_D is built in exact
rational arithmetic, with W the Moore-Penrose inverse of G_{dD} (including the
singular order k = 5, d = D = 2).  We check, by exact ranks,
  * eigenvalue 1:  rank(C - I) = rank((C - I)^2) = k! - 1,
  * eigenvalue mu: rank(C - mu) = rank((C - mu)^2) = k! - binom(k,2),
  * k = 3, eigenvalue a: algebraic = geometric multiplicity 1,
  * k >= 4 and beta rational: rank(C - beta) = rank((C - beta)^2) = k! - binom(k,4),
so that each listed eigenvalue is semisimple with the stated multiplicity.
The remaining eigenvalues are then located numerically (float64) and shown to
have modulus below the third listed eigenvalue.  The script also checks the
singular-order column C e_id = e_id - sgn/120 at (k,d,D) = (5,2,2).
"""
import sys
from fractions import Fraction

import numpy as np

from common import (a_val, beta_exact_if_rational, beta_float, binom, mat_mul, mu,
                    rank, shift, sign, transfer_exact)

FIXTURES = [
    (2, 2, 2), (2, 2, 3), (2, 3, 2), (2, 3, 3),
    (3, 2, 2), (3, 2, 3), (3, 3, 2), (3, 3, 3), (3, 2, 4),
    (4, 2, 2), (4, 2, 3), (4, 3, 2), (4, 3, 3), (4, 2, 4), (4, 4, 2),
    (5, 2, 2), (5, 2, 3), (5, 3, 2),
]
if "--quick" in sys.argv:
    FIXTURES = [f for f in FIXTURES if f[0] <= 4]

failures = 0


def check(name, cond):
    global failures
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        failures += 1


def semisimple_mult(C, lam, mult):
    N = len(C)
    S = shift(C, lam)
    r1 = rank(S)
    r2 = rank(mat_mul(S, S))
    return r1 == N - mult and r2 == N - mult, (N - r1, N - r2)


for (k, d, D) in FIXTURES:
    C, group = transfer_exact(k, d, D)
    N = len(group)
    tag = f"k={k} d={d} D={D} (n={d*D}{', singular Gram' if k > d*D else ''})"
    claimed = [(Fraction(1), 1), (mu(d, D), binom(k, 2))]
    ok, got = semisimple_mult(C, Fraction(1), 1)
    check(f"{tag}: eigenvalue 1 semisimple, multiplicity 1 (geom, alg-bound) = {got}", ok)
    ok, got = semisimple_mult(C, mu(d, D), binom(k, 2))
    check(f"{tag}: eigenvalue mu = {mu(d, D)} semisimple, multiplicity {binom(k, 2)}; got {got}", ok)
    third = None
    if k == 3:
        third = float(a_val(d, D))
        ok, got = semisimple_mult(C, a_val(d, D), 1)
        check(f"{tag}: k=3 third eigenvalue a = {a_val(d, D)} semisimple, multiplicity 1; got {got}", ok)
        claimed.append((a_val(d, D), 1))
    if k >= 4:
        third = beta_float(d, D)
        bq = beta_exact_if_rational(d, D)
        if bq is not None:
            ok, got = semisimple_mult(C, bq, binom(k, 4))
            check(f"{tag}: beta = {bq} semisimple, multiplicity {binom(k, 4)}; got {got}", ok)
            claimed.append((bq, binom(k, 4)))
        else:
            claimed.append((None, binom(k, 4)))
    # numerical location of the rest of the spectrum
    Cf = np.array([[float(x) for x in row] for row in C])
    ev = list(np.linalg.eigvals(Cf))
    targets = [(float(lam) if lam is not None else third, m) for lam, m in claimed]
    rest = ev[:]
    okrm = True
    for lam, m in targets:
        rest.sort(key=lambda z: abs(z - lam))
        if not all(abs(z - lam) < 1e-7 for z in rest[:m]):
            okrm = False
        rest = rest[m:]
    bound = third if third is not None else float(mu(d, D))
    maxrest = max((abs(z) for z in rest), default=0.0)
    check(f"{tag}: numerically, after removing the listed eigenvalues, max |rest| = {maxrest:.6g} < {bound:.6g}",
          okrm and maxrest < bound - 1e-9)

# singular-order coordinate example
C, group = transfer_exact(5, 2, 2)
idx = group.index(tuple(range(5)))
col = [C[i][idx] for i in range(len(group))]
expected = [Fraction(int(i == idx)) - Fraction(sign(p), 120) for i, p in enumerate(group)]
check("k=5 d=D=2: C e_id = e_id - sgn/120 (so C_{id,id} = 119/120, C_{(04),id} = 1/120)", col == expected)

print(f"\n{len(FIXTURES)} fixtures; failures = {failures}")
sys.exit(1 if failures else 0)
