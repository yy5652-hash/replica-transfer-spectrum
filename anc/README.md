# Ancillary files for PAPER_replica

Scripts reproducing every computational check cited in the paper. Python 3 with
numpy, sympy and mpmath (versions recorded in `outputs/environment.txt`). No network access.

From the manuscript directory, verify the supplied files before reproducing the
checks. The runner overwrites the outputs and checksum manifest.

    shasum -a 256 -c anc/SHA256SUMS
    sh anc/run_all.sh

| script | type | what it checks | paper |
|---|---|---|---|
| `check_quartic_blocks.py` | exact, symbolic in d, D | Weingarten of S_m (m<=4) by solving the class equation (no character tables); grade-2/3/4 formal blocks; det(t-B) = a^9 F(t/a) G(t/a)^2 (t/a-delta)^3 in Q(d,D)[t]; K, S, odd scalar; root-location identities; surviving scalars at D=2,3 | Lemma 5.1 |
| `check_spectrum_exact.py` | exact rational ranks (+ float location of the rest) | k!xk! matrix C_k for 18 fixtures k<=5, incl. singular (5,2,2) with exact Moore-Penrose inverse: 1, mu, a (k=3), beta (rational cases) semisimple with multiplicities 1, C(k,2), 1, C(k,4); singular-order column e_id - sgn/120 | Thms A, B; Remark 2.2 |
| `check_D2_gain_law.py` | exact + 40-digit | Jacobi spacing moments = prod k/(k+s); Selberg ratio; phi_d(2)=mu, phi_d(4)=beta for d<=40; a_2=7/6, v_2=25/36; power law | Lemma 7.1, Thm E |
| `check_numeric_spectra.py` | float64 (numerical only) | spectra of C_k, k<=6, incl. singular orders; random generalized inverse leaves the nonzero spectrum unchanged | Thms A, B; Lemma 2.1 |
| `check_haar_mc.py` | Monte Carlo, fixed seed (numerical only) | E|Mx|^2 = mu; D=2 gain moments; quartic eigenvalue beta at D=2,3,4; Lyapunov estimates 2*lambda < log mu; pathwise MI bounds on d=D=2 circuits; mean ratio ~ 2/5 | Lemma 2.4, Thms C-E |

`common.py` holds shared helpers (permutations, Gram matrices, exact linear algebra,
closed forms, Haar isometry sampling). Conventions are stated at the top of that file.
Exact checks certify finite statements only; the theorems follow from the proofs in the paper.
