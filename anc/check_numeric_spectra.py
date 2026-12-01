"""Floating-point spectra of C_k for k = 2..6 (NUMERICAL ONLY).

For each (d, D) and k the matrix C_k = W diag(d^c) G_D is diagonalized with
W = pinv(G_{dD}) (Moore-Penrose, float64).  Eigenvalues are clustered with
tolerance 1e-8 and the three largest distinct moduli with their multiplicities
are compared with (1, 1), (mu, binom(k,2)), and (beta, binom(k,4)) for k >= 4,
(a, 1) for k = 3.  Singular orders k > dD are included.  A second test replaces
W by a random generalized inverse W' = W + (I - W G) Y + Z (I - G W) (so that
G W' G = G) and checks that the nonzero spectrum is unchanged.
"""
import sys

import numpy as np

from common import a_val, beta_float, binom, mu, transfer_float

rng = np.random.default_rng(7)
fails = 0


def check(name, cond):
    global fails
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fails += 1


def distinct(ev, tol=1e-8):
    ev = sorted(ev, key=lambda z: -abs(z))
    out = []
    for z in ev:
        for c in out:
            if abs(z - c[0]) < tol:
                c[1] += 1
                break
        else:
            out.append([z, 1])
    return out


CASES = [(2, 2), (2, 3), (3, 2), (3, 3), (2, 4), (4, 2)]
for (d, D) in CASES:
    for k in range(2, 7):
        if k == 6 and d * D > 9:
            continue  # keep the run short
        C, Gn, _ = transfer_float(k, d, D)
        ev = np.linalg.eigvals(C)
        ds = [c for c in distinct(ev) if abs(c[0]) > 1e-9]
        expect = [(1.0, 1), (float(mu(d, D)), binom(k, 2))]
        if k == 3:
            expect.append((float(a_val(d, D)), 1))
        if k >= 4:
            expect.append((beta_float(d, D), binom(k, 4)))
        got = [(float(np.real(z)), m) for z, m in ds[:len(expect)]]
        ok = all(abs(g[0] - e[0]) < 1e-8 and g[1] == e[1] for g, e in zip(got, expect)) and len(got) == len(expect)
        nxt = abs(ds[len(expect)][0]) if len(ds) > len(expect) else 0.0
        sing = " singular" if k > d * D else ""
        check(f"d={d} D={D} k={k}{sing}: top distinct (value, mult) = "
              + ", ".join(f"({g[0]:.10f}, {g[1]})" for g in got) + f"; next |lambda| = {nxt:.6f}", ok)
        if k > d * D or (k == 5 and (d, D) == (2, 3)):
            N = Gn.shape[0]
            W = np.linalg.pinv(Gn, rcond=1e-12, hermitian=True)
            Y, Z = 1e-2 * rng.standard_normal((N, N)), 1e-2 * rng.standard_normal((N, N))  # small, for float conditioning
            W2 = W + (np.eye(N) - W @ Gn) @ Y + Z @ (np.eye(N) - Gn @ W)
            C2, _, _ = transfer_float(k, d, D, W=W2)
            e1 = np.sort_complex(np.round(ev[np.abs(ev) > 1e-7], 7))
            ev2 = np.linalg.eigvals(C2)
            e2 = np.sort_complex(np.round(ev2[np.abs(ev2) > 1e-7], 7))
            check(f"   generalized inverse W' (|GW'G-G| = {np.abs(Gn @ W2 @ Gn - Gn).max():.1e}): same nonzero spectrum",
                  len(e1) == len(e2) and np.allclose(e1, e2, atol=1e-6))

print(f"\nfailures = {fails}")
sys.exit(1 if fails else 0)
