"""Shared helpers for the ancillary checks of PAPER_replica.

Conventions (as in the paper):
  permutations of {0,...,k-1} are tuples p with p[i] = image of i;
  (p*q)(i) = p[q[i]];  c(p) = number of cycles, fixed points included;
  G_s(sigma, theta) = s^{c(sigma^{-1} theta)};
  C_k = W diag(d^{c(sigma)}) G_D  with W a generalized inverse of G_{dD}.
No character tables are used anywhere in this file.
"""
from fractions import Fraction
from itertools import permutations
from math import comb

import numpy as np


def compose(p, q):
    return tuple(p[i] for i in q)


def inverse(p):
    r = [0] * len(p)
    for i, j in enumerate(p):
        r[j] = i
    return tuple(r)


def cycles(p):
    seen, c = set(), 0
    for i in range(len(p)):
        if i not in seen:
            c += 1
            j = i
            while j not in seen:
                seen.add(j)
                j = p[j]
    return c


def sign(p):
    return (-1) ** (len(p) - cycles(p))


def perms(k):
    return list(permutations(range(k)))


def gram(k, s, group=None):
    """Exact Gram matrix G_s as a list of lists of Fractions/ints."""
    group = group or perms(k)
    return [[Fraction(s) ** cycles(compose(inverse(a), b)) for b in group] for a in group]


# ---------------- exact linear algebra over Q ----------------
def mat_inv(A):
    n = len(A)
    M = [list(map(Fraction, row)) + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(A)]
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [x / pv for x in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                f = M[r][col]
                M[r] = [x - f * y for x, y in zip(M[r], M[col])]
    return [row[n:] for row in M]


def mat_mul(A, B):
    Bt = list(zip(*B))
    return [[sum(a * b for a, b in zip(row, col) if a and b) for col in Bt] for row in A]


def rank(A):
    M = [list(map(Fraction, row)) for row in A]
    rows, cols = len(M), len(M[0])
    r = 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if M[i][c] != 0), None)
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        pv = M[r][c]
        for i in range(r + 1, rows):
            if M[i][c] != 0:
                f = M[i][c] / pv
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        r += 1
        if r == rows:
            break
    return r


def shift(A, lam):
    return [[A[i][j] - (lam if i == j else 0) for j in range(len(A))] for i in range(len(A))]


def mp_inverse_gram(k, n, group):
    """Exact Moore-Penrose inverse of G_n.

    Invertible case k <= n: plain inverse.  Case k = n+1: the kernel of G_n is
    the sign line (only the partition (1^{n+1}) has more than n rows), so
    G^+ = (G + u u^T)^{-1} - u u^T with u = sgn / sqrt(k!).
    """
    G = gram(k, n, group)
    if k <= n:
        return mat_inv(G)
    if k == n + 1:
        N = len(group)
        s = [sign(p) for p in group]
        U = [[Fraction(s[i] * s[j], N) for j in range(N)] for i in range(N)]
        Ginv = mat_inv([[G[i][j] + U[i][j] for j in range(N)] for i in range(N)])
        return [[Ginv[i][j] - U[i][j] for j in range(N)] for i in range(N)]
    raise ValueError("exact MP inverse implemented only for k <= n+1")


def transfer_exact(k, d, D, W=None):
    group = perms(k)
    n = d * D
    if W is None:
        W = mp_inverse_gram(k, n, group)
    GD = gram(k, D, group)
    diag = [Fraction(d) ** cycles(p) for p in group]
    DG = [[diag[i] * GD[i][j] for j in range(len(group))] for i in range(len(group))]
    return mat_mul(W, DG), group


def transfer_float(k, d, D, W=None):
    group = perms(k)
    N = len(group)
    cyc = np.array([[cycles(compose(inverse(a), b)) for b in group] for a in group], dtype=float)
    Gn = float(d * D) ** cyc
    GD = float(D) ** cyc
    if W is None:
        W = np.linalg.pinv(Gn, rcond=1e-12, hermitian=True)
    diag = np.array([float(d) ** cycles(p) for p in group])
    return W @ (diag[:, None] * GD), Gn, group


# ---------------- closed forms of the paper ----------------
def mu(d, D):
    n = d * D
    return Fraction(d * (D * D - 1), n * n - 1)


def a_val(d, D):
    n = d * D
    return Fraction(D * D - 1, n * n - 1)


def b_e_delta(d, D):
    n = d * D
    den = (n * n - 4) * (n * n - 9)
    b = Fraction(d ** 3 * (D * D - 4) * (D * D - 9), den)
    e = Fraction((d - 1) ** 2 * (d + 1) * (D * D * d - 6), den)
    delta = Fraction(d * (D * D - 4), n * n - 4)
    return b, e, delta


def beta_float(d, D):
    a = float(a_val(d, D))
    b, e, _ = b_e_delta(d, D)
    b, e = float(b), float(e)
    return a / 2 * (1 + b + e + np.sqrt((1 + b + e) ** 2 - 4 * b))


def beta_exact_if_rational(d, D):
    """Return beta as a Fraction when the discriminant is a rational square."""
    a = a_val(d, D)
    b, e, _ = b_e_delta(d, D)
    disc = (1 + b + e) ** 2 - 4 * b
    num, den = disc.numerator, disc.denominator
    rn, rd = int(round(num ** 0.5)), int(round(den ** 0.5))
    for x in (rn - 1, rn, rn + 1):
        for y in (rd - 1, rd, rd + 1):
            if y > 0 and x >= 0 and x * x == num and y * y == den:
                return a / 2 * (1 + b + e + Fraction(x, y))
    return None


def binom(k, m):
    return comb(k, m)


# ---------------- Haar channels ----------------
def haar_isometry(rng, d, D):
    Z = (rng.standard_normal((d * D, D)) + 1j * rng.standard_normal((d * D, D))) / np.sqrt(2)
    Q, R = np.linalg.qr(Z)
    Q = Q * (np.diag(R) / np.abs(np.diag(R)))
    return Q.reshape(d, D, D)  # Kraus operators K_i = Q[i]


def traceless_basis(D):
    """Orthonormal (Hilbert-Schmidt) basis of traceless Hermitian D x D matrices."""
    B = []
    for i in range(D):
        for j in range(i + 1, D):
            X = np.zeros((D, D), complex); X[i, j] = X[j, i] = 1 / np.sqrt(2); B.append(X)
            Y = np.zeros((D, D), complex); Y[i, j] = -1j / np.sqrt(2); Y[j, i] = 1j / np.sqrt(2); B.append(Y)
    for l in range(1, D):
        Z = np.zeros((D, D), complex)
        for i in range(l):
            Z[i, i] = 1
        Z[l, l] = -l
        B.append(Z / np.sqrt(l * (l + 1)))
    return B


def channel_matrix(K, basis):
    """Real matrix of M = Phi restricted to traceless Hermitian matrices."""
    out = []
    for X in basis:
        Y = sum(k @ X @ k.conj().T for k in K)
        out.append([np.real(np.trace(Bj.conj().T @ Y)) for Bj in basis])
    return np.array(out).T
