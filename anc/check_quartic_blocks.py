"""Symbolic verification of the grade-2, grade-3 and grade-4 blocks (Lemma 5.1).

The Weingarten function of S_m (m <= 4) is obtained WITHOUT character tables,
by solving the group-algebra equation  sum_tau n^{c(tau)} Wg(tau^{-1} pi) = [pi = e]
for a class function Wg, symbolically in n.  The formal matrix
    B_{pi,tau} = sum_sigma d^{c(sigma)} D^{c(pi^{-1} sigma)} Wg_n(sigma^{-1} tau)
is then formed on derangements pi, tau, with n = dD, and compared with the
closed forms stated in the paper:
  m=2: B = mu;
  m=3: eigenvalues a and a d^2 (D^2-4)/(n^2-4);
  m=4: det(t - B) = a^9 F(t/a) G(t/a)^2 (t/a - delta)^3 identically in d, D, t,
       with F(t) = t^2 - (1+b+e) t + b, G(t) = t^2 - tau t + delta.
Also: the surviving scalars on (Tr x^2)^2 at D = 2, 3, and the root location
facts F(0) = b, F(1) = -e, G(1) > 0, 2 - tau > 0 as rational identities.
"""
import sys
from itertools import permutations

import sympy as sp

from common import compose, cycles, inverse

d, D, t, nn = sp.symbols("d D t n", positive=True)
n = d * D
fails = 0


def check(name, cond):
    global fails
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fails += 1


def ctype(p):
    seen, out = set(), []
    for i in range(len(p)):
        if i not in seen:
            L, j = 0, i
            while j not in seen:
                seen.add(j); j = p[j]; L += 1
            out.append(L)
    return tuple(sorted(out, reverse=True))


def weingarten(m):
    group = list(permutations(range(m)))
    types = sorted({ctype(p) for p in group})
    w = {ty: sp.Symbol("w_" + "_".join(map(str, ty))) for ty in types}
    eqs = []
    for ty in types:
        pi = next(p for p in group if ctype(p) == ty)
        lhs = sum(nn ** cycles(tau) * w[ctype(compose(inverse(tau), pi))] for tau in group)
        eqs.append(sp.Eq(lhs, 1 if ty == (1,) * m else 0))
    sol = sp.solve(eqs, list(w.values()), dict=True)[0]
    return {ty: sp.factor(sol[w[ty]]) for ty in types}, group


def formal_block(m):
    wg, group = weingarten(m)
    der = [p for p in group if all(p[i] != i for i in range(m))]
    B = sp.zeros(len(der), len(der))
    for i, pi in enumerate(der):
        for j, tau in enumerate(der):
            B[i, j] = sp.cancel(sum(d ** cycles(s) * D ** cycles(compose(inverse(pi), s)) *
                                    wg[ctype(compose(inverse(s), tau))].subs(nn, n) for s in group))
    return B, der, wg


mu = d * (D**2 - 1) / (n**2 - 1)
a = (D**2 - 1) / (n**2 - 1)
den = (n**2 - 4) * (n**2 - 9)
b = d**3 * (D**2 - 4) * (D**2 - 9) / den
e = (d - 1)**2 * (d + 1) * (D**2 * d - 6) / den
delta = d * (D**2 - 4) / (n**2 - 4)
tau_ = (d + 1) * (n**2 - 2 * d**2 - 2) / (d * (n**2 - 4))

# Weingarten sanity: classical values for m = 2
wg2, _ = weingarten(2)
check("Wg_n(e) = 1/(n^2-1), Wg_n((12)) = -1/(n(n^2-1)) for S_2",
      sp.simplify(wg2[(1, 1)] - 1 / (nn**2 - 1)) == 0 and sp.simplify(wg2[(2,)] + 1 / (nn * (nn**2 - 1))) == 0)

B2, _, _ = formal_block(2)
check("grade 2: B = mu", sp.simplify(B2[0, 0] - mu) == 0)

B3, der3, _ = formal_block(3)
ev3 = [sp.simplify(B3[0, 0] + s * B3[0, 1]) for s in (1, -1)]
check("grade 3: B symmetric-circulant (B11 = B22, B12 = B21)",
      sp.simplify(B3[0, 0] - B3[1, 1]) == 0 and sp.simplify(B3[0, 1] - B3[1, 0]) == 0)
check("grade 3: eigenvalues a d^2(D^2-4)/(n^2-4) (symmetric) and a (alternating)",
      sp.simplify(ev3[0] - a * d**2 * (D**2 - 4) / (n**2 - 4)) == 0 and sp.simplify(ev3[1] - a) == 0)

B4, der4, _ = formal_block(4)
print("grade 4: 9 derangements:", der4)
# characteristic polynomial identity, via an exact constant change of basis
# adapted to the symmetry (S_3 on labels x inversion); rigorous over Q(d, D).
idx0 = {p: i for i, p in enumerate(der4)}
def sq0(p):
    return compose(p, p)
al0 = [p for p in der4 if ctype(p) == (2, 2)]
gm0 = [[p for p in der4 if ctype(p) == (4,) and sq0(p) == al][:2] for al in al0]
def vec(coeffs):
    v = [0] * 9
    for p, c in coeffs:
        v[idx0[p]] += c
    return v
cols = [vec([(x, 1) for x in al0]),
        vec([(g, 1) for pair in gm0 for g in pair]),
        vec([(al0[0], 1), (al0[1], -1)]), vec([(al0[0], 1), (al0[2], -1)]),
        vec([(gm0[0][0], 1), (gm0[0][1], 1), (gm0[1][0], -1), (gm0[1][1], -1)]),
        vec([(gm0[0][0], 1), (gm0[0][1], 1), (gm0[2][0], -1), (gm0[2][1], -1)]),
        vec([(gm0[0][0], 1), (gm0[0][1], -1)]), vec([(gm0[1][0], 1), (gm0[1][1], -1)]),
        vec([(gm0[2][0], 1), (gm0[2][1], -1)])]
Pm = sp.Matrix(cols).T
check("change of basis is invertible", Pm.det() != 0)
Bt = (Pm.inv() * B4 * Pm).applyfunc(sp.cancel)
print("Change of basis P (columns in the derangement order above):", Pm)
print("Symmetry-adapted matrix P^(-1) B P:", Bt)
groups = [range(0, 2), range(2, 6), range(6, 9)]
offblock_zero = all(Bt[i, j] == 0 for gi in groups for gj in groups if gi != gj for i in gi for j in gj)
check("B is block diagonal (2 + 4 + 3) in the symmetry-adapted basis", offblock_zero)
F = lambda x: x**2 - (1 + b + e) * x + b
G = lambda x: x**2 - tau_ * x + delta
def cpoly(rows):
    sub = Bt.extract(list(rows), list(rows))
    return sp.cancel((t * sp.eye(len(rows)) - sub).det(method="berkowitz"))
c1, c2, c3 = (cpoly(g) for g in groups)
ok1 = sp.cancel(c1 - a**2 * F(t / a)) == 0
ok2 = sp.cancel(c2 - a**4 * G(t / a)**2) == 0
ok3 = sp.cancel(c3 - (t - a * delta)**3) == 0
check("2-dim block: det(t - K) = a^2 F(t/a)", ok1)
check("4-dim block: det = a^4 G(t/a)^2", ok2)
check("3-dim block: det = (t - a delta)^3", ok3)
# det(t - B) is the product of the three block determinants (block diagonal after an
# invertible constant similarity), and a^2 F(t/a) * a^4 G(t/a)^2 * (t - a delta)^3
# = a^9 F(t/a) G(t/a)^2 (t/a - delta)^3 as polynomials in t.
check("grade 4: det(t - B) = a^9 F(t/a) G(t/a)^2 (t/a - delta)^3 identically in Q(d,D)[t]",
      offblock_zero and ok1 and ok2 and ok3)

# R31 block entries (trace/det of K, matrix S, odd scalar) as an extra cross-check
idx = {p: i for i, p in enumerate(der4)}
alphas = [p for p in der4 if ctype(p) == (2, 2)]
def sq(p):
    return compose(p, p)
gam = []
for al in alphas:
    cyc = [p for p in der4 if ctype(p) == (4,) and sq(p) == al]
    gam.append((cyc[0], cyc[1]))
row = lambda pi: [B4[idx[pi], j] for j in range(9)]
def uv(pi):
    r = row(pi)
    u = [r[idx[al]] for al in alphas]
    v = [r[idx[g[0]]] + r[idx[g[1]]] for g in gam]
    return u, v
uA, vA = uv(alphas[0])
uB, vB = uv(gam[0][0])
K = sp.Matrix([[sum(uA), sum(vA)], [sum(uB), sum(vB)]]).applyfunc(sp.cancel)
check("tr K = a(1+b+e)", sp.simplify(K.trace() - a * (1 + b + e)) == 0)
check("det K = a^2 b", sp.simplify(K.det() - a**2 * b) == 0)
S = sp.Matrix([[uA[0] - uA[1], vA[0] - vA[1]], [uB[0] - uB[1], vB[0] - vB[1]]]).applyfunc(sp.cancel)
S_claim = a / (n**2 - 4) * sp.Matrix([[n**2 - 2 * d**2 - 2, -4 * (d**2 - 1) / n],
                                       [-D * (d**2 - 1), (n**2 - 2 * d**2 - 2) / d]])
check("zero-sum block S equals the displayed matrix", (S - S_claim).applyfunc(sp.simplify) == sp.zeros(2, 2))
g1, g1i = gam[0]
odd = sp.simplify(B4[idx[g1], idx[g1]] - B4[idx[g1], idx[g1i]])
check("odd scalar = a delta", sp.simplify(odd - a * delta) == 0)

# root location identities
check("F(0) = b and F(1) = -e", sp.simplify(F(0) - b) == 0 and sp.simplify(F(1) + e) == 0)
G1 = sp.simplify(G(1) - 2 * (d - 1)**2 * (d + 1) / (d * (n**2 - 4)))
check("G(1) = 2(d-1)^2(d+1)/(d(n^2-4))", G1 == 0)
check("2 - tau = (d-1)(n^2+2d^2+4d-2)/(d(n^2-4))",
      sp.simplify(2 - tau_ - (d - 1) * (n**2 + 2 * d**2 + 4 * d - 2) / (d * (n**2 - 4))) == 0)
check("(n^2-4) - d(D^2-4) = (d-1)(dD^2+4)  [so delta < 1]",
      sp.expand((n**2 - 4) - d * (D**2 - 4) - (d - 1) * (d * D**2 + 4)) == 0)
check("tau^2 - 4 delta = (S11-S22)^2/a^2 + 4 S12 S21/a^2 [real roots of G]",
      sp.simplify(tau_**2 - 4 * delta - ((S[0, 0] - S[1, 1])**2 + 4 * S[0, 1] * S[1, 0]) / a**2) == 0)

# surviving scalar on (Tr x^2)^2 at D = 2, 3 (where Tr x^4 = (Tr x^2)^2 / 2)
for DD, claim in ((2, 15 * (d + 1) / (2 * (4 * d**2 - 1) * (2 * d + 3))),
                  (3, 40 * (2 * d + 1) / (3 * (9 * d**2 - 1) * (3 * d + 2)))):
    val = sp.simplify((K[0, 0] + K[0, 1] / 2).subs(D, DD))
    beta_DD = sp.simplify((a * (1 + b + e)).subs(D, DD))  # b = 0 at D = 2, 3
    check(f"D={DD}: action on (Tr x^2)^2 is K11 + K12/2 = {claim} = larger root a(1+e)",
          sp.simplify(val - claim) == 0 and sp.simplify(val - beta_DD) == 0
          and sp.simplify(b.subs(D, DD)) == 0)

print(f"\nfailures = {fails}")
sys.exit(1 if fails else 0)
