"""Monte Carlo checks with sampled Haar isometries (NUMERICAL ONLY, fixed seeds).

 (1) E|Mx|^2 = mu |x|^2 for traceless x (Lemma 2.4), several (d,D);
 (2) D = 2: moments of the gain g = |M e| against phi_d(s) (Theorem E);
 (3) D = 2, 3: E (Tr (Mx)^2)^2 = beta (Tr x^2)^2 (one-dimensional quartic sector);
     D = 4: least-squares matrix of T on span{(Tr x^2)^2, Tr x^4}, eigenvalues vs beta;
 (4) per-step log growth of a long product: estimate of the top exponent lambda
     and comparison 2 lambda < log mu (Theorem D), at (d,D) = (2,2), (2,3), (3,3);
 (5) d = D = 2 circuits: the entrance is a qubit A maximally entangled with the
     bond, the readout is the identity; I_r computed exactly per sample; the
     pathwise bounds  (1/2)|<w,P_r v>|^2 <= I_r <= D ||X_r||^2 / m_r  are tested
     on every sample, and the sample mean ratio is compared with mu = 2/5.
"""
import sys

import numpy as np

from common import beta_float, channel_matrix, haar_isometry, mu, traceless_basis

rng = np.random.default_rng(20261130)
fails = 0


def check(name, cond):
    global fails
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fails += 1


def sample_M(d, D, basis):
    return channel_matrix(haar_isometry(rng, d, D), basis)


# (1)
for (d, D) in [(2, 2), (2, 3), (3, 3), (2, 4)]:
    basis = traceless_basis(D)
    N = len(basis)
    S = 20000
    vals = []
    x = rng.standard_normal(N); x /= np.linalg.norm(x)
    for _ in range(S):
        M = sample_M(d, D, basis)
        vals.append(np.sum((M @ x) ** 2))
    m, se = np.mean(vals), np.std(vals) / np.sqrt(S)
    check(f"(1) d={d} D={D}: E|Mx|^2 = {m:.5f} +- {se:.5f}  vs mu = {float(mu(d, D)):.5f}", abs(m - float(mu(d, D))) < 5 * se)

# (2)
def Kset(d):
    return list(range(3, 2 * d, 2)) + list(range(2 * d, 4 * d - 3, 2))
for d in (2, 3):
    basis = traceless_basis(2)
    S = 40000
    e0 = np.array([0, 0, 1.0])
    g = np.array([np.linalg.norm(sample_M(d, 2, basis) @ e0) for _ in range(S)])
    for s in (1.0, 2.0, 4.0, 0.5, -1.0):
        ph = np.prod([k / (k + s) for k in Kset(d)])
        m, se = np.mean(g ** s), np.std(g ** s) / np.sqrt(S)
        check(f"(2) D=2 d={d}: E g^{s} = {m:.5f} +- {se:.5f} vs phi_d({s}) = {ph:.5f}", abs(m - ph) < 5 * se)

# (3)
def tr2(X): return float(np.real(np.trace(X @ X)))
def tr4(X): Y = X @ X; return float(np.real(np.trace(Y @ Y)))
for (d, D) in [(2, 2), (3, 2), (2, 3), (3, 3)]:
    basis = traceless_basis(D)
    x = rng.standard_normal(len(basis)); x /= np.linalg.norm(x)
    S = 40000
    vals = []
    for _ in range(S):
        y = sample_M(d, D, basis) @ x
        vals.append(np.sum(y ** 2) ** 2)
    m, se = np.mean(vals), np.std(vals) / np.sqrt(S)
    check(f"(3) d={d} D={D}: E (Tr (Mx)^2)^2 = {m:.5f} +- {se:.5f} vs beta = {beta_float(d, D):.5f}",
          abs(m - beta_float(d, D)) < 5 * se)
for (d, D) in [(2, 4)]:
    basis = traceless_basis(D)
    xs = []
    for _ in range(6):
        x = rng.standard_normal(len(basis)); x /= np.linalg.norm(x); xs.append(x)
    S = 30000
    rows, rhs = [], []
    acc = np.zeros((len(xs), 2))
    for _ in range(S):
        M = sample_M(d, D, basis)
        for i, x in enumerate(xs):
            Y = sum(c * B for c, B in zip(M @ x, basis))
            acc[i] += [tr2(Y) ** 2, tr4(Y)]
    acc /= S
    A = []
    for x in xs:
        X = sum(c * B for c, B in zip(x, basis))
        A.append([tr2(X) ** 2, tr4(X)])
    A = np.array(A)
    T = np.linalg.lstsq(A, acc, rcond=None)[0].T  # [h4, p4](Mx) ~ T @ [h4, p4](x)
    ev = np.sort(np.real(np.linalg.eigvals(T)))
    check(f"(3) d={d} D={D}: fitted quartic eigenvalues {ev[1]:.4f}, {ev[0]:.4f}; beta = {beta_float(d, D):.4f}",
          abs(ev[1] - beta_float(d, D)) < 0.01)

# (4)
for (d, D, R) in [(2, 2, 40000), (2, 3, 40000), (3, 3, 20000)]:
    basis = traceless_basis(D)
    v = rng.standard_normal(len(basis)); v /= np.linalg.norm(v)
    logs = []
    for _ in range(R):
        v = sample_M(d, D, basis) @ v
        nv = np.linalg.norm(v); logs.append(np.log(nv)); v /= nv
    logs = np.array(logs)
    lam, se = logs.mean(), logs.std() / np.sqrt(R)
    lm = np.log(float(mu(d, D)))
    extra = "  (exact 2*lambda = -7/6 at d=D=2)" if (d, D) == (2, 2) else ""
    check(f"(4) d={d} D={D}: 2*lambda ~ {2*lam:.4f} +- {2*se:.4f}{extra}  <  log mu = {lm:.4f}", 2 * lam + 10 * se < lm)

# (5)
def vn(rho):
    w = np.linalg.eigvalsh(rho); w = w[w > 1e-15]
    return float(-np.sum(w * np.log(w)))
def mutual_info(rho, dA, dB):
    R = rho.reshape(dA, dB, dA, dB)
    rA = np.einsum("ijkj->ik", R); rB = np.einsum("ijil->jl", R)
    return vn(rA) + vn(rB) - vn(rho)
d = D = 2
basis = traceless_basis(D)
phi_plus = np.zeros(4, complex); phi_plus[0] = phi_plus[3] = 1 / np.sqrt(2)
tau0 = np.outer(phi_plus, phi_plus.conj())
a_marg = np.eye(2) / 2
# v: Tr_A[(F x I) Delta] with F = sigma_z;  w: traceless part of the readout pullback of G = sigma_z
sz = np.diag([1.0, -1.0])
Delta0 = tau0 - np.kron(a_marg, np.eye(2) / 2)
vmat = np.einsum("ijkl,ki->jl", Delta0.reshape(2, 2, 2, 2), sz)  # Tr_A[(sz x I) Delta]
vvec = np.array([np.real(np.trace(B.conj().T @ vmat)) for B in basis])
wvec = np.array([np.real(np.trace(B.conj().T @ sz)) for B in basis])
S, R = 3000, 10
I = np.zeros((S, R))
ok_bounds = True
for sidx in range(S):
    rho = tau0.copy(); P = np.eye(3)
    for r in range(R):
        K = haar_isometry(rng, d, D)
        rho = sum(np.kron(np.eye(2), k) @ rho @ np.kron(np.eye(2), k).conj().T for k in K)
        P = channel_matrix(K, basis) @ P
        Ir = mutual_info(rho, 2, 2)
        I[sidx, r] = Ir
        lower = 0.5 * (wvec @ P @ vvec) ** 2
        bmarg = np.einsum("ijil->jl", rho.reshape(2, 2, 2, 2))
        mr = np.linalg.eigvalsh(bmarg)[0]
        X = np.kron(np.diag(1 / np.sqrt(np.diag(a_marg))), np.eye(2))
        Xr = X @ (rho - np.kron(a_marg, bmarg)) @ X
        upper = D * np.linalg.norm(Xr, 2) ** 2 / mr
        if not (lower <= Ir * (1 + 1e-9) + 1e-14 and Ir <= upper * (1 + 1e-9) + 1e-14):
            ok_bounds = False
check(f"(5) d=D=2: Pinsker lower and chi-square upper bounds hold on all {S*R} sampled (circuit, r) pairs", ok_bounds)
means = I.mean(axis=0)
ratios = means[4:] / means[3:-1]
print("   sample means E I_r, r=1..10:", " ".join(f"{m:.3e}" for m in means))
print("   successive ratios r=5..10:", " ".join(f"{x:.3f}" for x in ratios), " (mu = 0.4)")
print("   median of log(I_r)/r at r=10:", f"{np.median(np.log(I[:, -1])) / 10:.3f}",
      " (typical slope -7/6 = -1.167 up to O(log r / r))")
check("(5) late successive mean ratios within 0.1 of mu = 2/5 (numerical)", np.all(np.abs(ratios - 0.4) < 0.1))

print(f"\nfailures = {fails}")
sys.exit(1 if fails else 0)
