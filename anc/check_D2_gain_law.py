"""Bond dimension two: the gain law and the exact moment function (Theorem E).

Checks
 (1) exact rational integrals of the Jacobi spacing density
       p(l,u) ~ (u-l)^2 [l(1-l)u(1-u)]^(d-2),  0<l<u<1,
     give E g^s = prod_{k in K_d} k/(k+s) for d = 2..6 and s = 1..6;
 (2) the Selberg-ratio expression agrees with the product for real s
     (including negative s > -3), via mpmath at 40 digits;
 (3) phi_d(2) = mu(d,2) and phi_d(4) = beta(d,2) exactly for d = 2..40;
 (4) a_2 = 7/6, v_2 = 25/36, and the strict typical/mean gap
     -a_d < log phi_d(2) for d = 2..40;
 (5) the power law: s^{2(d-1)} phi_d(s) -> prod K_d.
"""
import sys
from fractions import Fraction
from math import prod

import mpmath as mp
import sympy as sp

from common import a_val, b_e_delta, beta_exact_if_rational, mu

fails = 0


def check(name, cond):
    global fails
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fails += 1


def Kset(d):
    return list(range(3, 2 * d, 2)) + list(range(2 * d, 4 * d - 3, 2))


def phi(d, s):
    return prod(Fraction(k) / (k + s) for k in Kset(d))


l, u = sp.symbols("l u")
for d in range(2, 7):
    w = (l * (1 - l) * u * (1 - u)) ** (d - 2)
    def moment(s):
        return sp.integrate(sp.integrate(sp.expand((u - l) ** (2 + s) * w), (l, 0, u)), (u, 0, 1))
    Z = moment(0)
    ok = all(sp.Rational(moment(s) / Z) == sp.Rational(phi(d, s).numerator, phi(d, s).denominator)
             for s in range(1, 7))
    check(f"d={d}: exact E g^s = prod_K k/(k+s) for s=1..6, K_d={Kset(d)}", ok)

mp.mp.dps = 40
def selberg(alpha, c):  # unordered two-variable Selberg integral, equal endpoint parameters
    return (mp.gamma(alpha) ** 2 * mp.gamma(alpha + c) ** 2 * mp.gamma(1 + 2 * c)
            / (mp.gamma(2 * alpha + c) * mp.gamma(2 * alpha + 2 * c) * mp.gamma(1 + c)))
worst = mp.mpf(0)
for d in range(2, 9):
    for s in [mp.mpf(x) for x in ("-2.9", "-1.5", "0.3", "2.5", "7.1", "19.25")]:
        lhs = selberg(d - 1, 1 + s / 2) / selberg(d - 1, 1)
        rhs = mp.fprod([mp.mpf(k) / (k + s) for k in Kset(d)])
        worst = max(worst, abs(lhs / rhs - 1))
check(f"Selberg ratio = product formula for real s, d=2..8 (max rel. error {mp.nstr(worst, 3)})", worst < mp.mpf(10) ** -30)

ok2 = ok4 = True
for d in range(2, 41):
    ok2 &= phi(d, 2) == mu(d, 2)
    bq = beta_exact_if_rational(d, 2)
    ok4 &= bq is not None and phi(d, 4) == bq
check("phi_d(2) = mu(d,2) = 3d/(4d^2-1) for d=2..40", ok2)
check("phi_d(4) = beta(d,2) = a(1+e) for d=2..40", ok4)

a2 = 2 * sum(Fraction(1, k) for k in Kset(2))
v2 = 4 * sum(Fraction(1, k * k) for k in Kset(2))
check(f"a_2 = {a2} = 7/6 and v_2 = {v2} = 25/36", a2 == Fraction(7, 6) and v2 == Fraction(25, 36))
gap_ok = True
for d in range(2, 41):
    ad = 2 * sum(1 / k for k in Kset(d))
    gap_ok &= -ad < mp.log(float(phi(d, 2)))
check("typical rate -a_d < log phi_d(2) (mean rate) for d=2..40", gap_ok)
print(f"   d=2: typical -7/6 = {-7/6:.6f},  mean log(2/5) = {float(mp.log(0.4)):.6f}")

ok_pl = True
for d in range(2, 9):
    s = mp.mpf(10) ** 8
    val = s ** (2 * (d - 1)) * mp.fprod([mp.mpf(k) / (k + s) for k in Kset(d)])
    ok_pl &= abs(val / prod(Kset(d)) - 1) < 1e-5
check("power law: s^{2(d-1)} phi_d(s) / prod K_d -> 1 (checked at s=1e8, d=2..8)", ok_pl)

print(f"\nfailures = {fails}")
sys.exit(1 if fails else 0)
