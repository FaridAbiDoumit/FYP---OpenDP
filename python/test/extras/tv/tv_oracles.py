"""Independent reference implementations for the TV accountant tests.

None of these share code with ``opendp.extras.tv``: they are written straight
from the paper's definitions in 100-digit mpmath arithmetic.

* :func:`brute_force_delta` (oracle 1, trusted) enumerates the k-fold
  dominating mechanism and applies Definition 1 directly.
* :func:`closed_form_delta` (oracle 2) is the paper's eq. (5).
* :func:`kairouz_closed_form` is Kairouz et al.'s eq. (6).
"""

from __future__ import annotations

import itertools
from functools import lru_cache

import mpmath as mp

mp.mp.dps = 100


def dominating_pair(epsilon, delta, eta):
    """Eq. (43)-(44) in mpmath: outcome probabilities under H0 and H1."""
    e = mp.e ** mp.mpf(epsilon)
    delta, eta = mp.mpf(delta), mp.mpf(eta)
    if epsilon == 0:
        alpha = mp.mpf(1)
    else:
        alpha = 1 - (eta - delta) * (1 + e) / ((1 - delta) * (e - 1))
        # a float eta at its cap can exceed the exact cap by an ulp: clamp, like check_params
        alpha = max(alpha, mp.mpf(0))
    keep = 1 - delta
    p0 = [delta, keep * (1 - alpha) * e / (1 + e), keep * alpha, keep * (1 - alpha) / (1 + e), mp.mpf(0)]
    p1 = [mp.mpf(0), keep * (1 - alpha) / (1 + e), keep * alpha, keep * (1 - alpha) * e / (1 + e), delta]
    return p0, p1


def brute_force_delta(triples, eps_prime, literal_limit=6):
    """delta(eps') = sum_s max(0, P0(s) - e^eps' P1(s)) over output sequences s.

    ``triples`` is a list of (epsilon, delta, eta), one per mechanism. With at
    most ``literal_limit`` mechanisms every sequence is enumerated literally;
    longer homogeneous lists are enumerated by type (counts of each outcome),
    weighting each type by its multinomial coefficient.
    """
    pairs = [dominating_pair(*t) for t in triples]
    e = mp.e ** mp.mpf(eps_prime)
    total = mp.mpf(0)
    if len(triples) <= literal_limit:
        for seq in itertools.product(range(5), repeat=len(triples)):
            a = mp.fprod(pairs[i][0][x] for i, x in enumerate(seq))
            b = mp.fprod(pairs[i][1][x] for i, x in enumerate(seq))
            if a > e * b:
                total += a - e * b
        return total
    if len(set(map(tuple, triples))) != 1:
        raise ValueError("type enumeration needs identical triples")
    p0, p1 = pairs[0]
    k = len(triples)
    for counts in _compositions(k, 5):
        coef = mp.factorial(k) / mp.fprod(mp.factorial(c) for c in counts)
        a = coef * mp.fprod(p ** c for p, c in zip(p0, counts))
        b = coef * mp.fprod(p ** c for p, c in zip(p1, counts))
        if a > e * b:
            total += a - e * b
    return total


@lru_cache(maxsize=None)
def _compositions(k, parts):
    if parts == 1:
        return ((k,),)
    return tuple((i,) + rest for i in range(k + 1) for rest in _compositions(k - i, parts - 1))


def closed_form_delta_j(epsilon, delta, eta, k, j):
    """Eq. (5): delta_j, so the composition is (j eps, 1 - (1-delta)^k (1 - delta_j))-DP."""
    e = mp.e ** mp.mpf(epsilon)
    delta, eta = mp.mpf(delta), mp.mpf(eta)
    alpha = 1 - (eta - delta) * (1 + e) / ((1 - delta) * (e - 1))
    total = mp.mpf(0)
    for a in range(0, k - j):
        inner = mp.mpf(0)
        for ell in range(0, int(mp.ceil(mp.mpf(k - j - a) / 2))):
            inner += mp.binomial(k - a, ell) * (
                mp.e ** ((k - ell - a) * mp.mpf(epsilon)) - mp.e ** ((ell + j) * mp.mpf(epsilon))
            )
        total += mp.binomial(k, a) * ((1 - alpha) / (1 + e)) ** (k - a) * alpha**a * inner
    return total


def closed_form_delta(epsilon, delta, eta, k, j):
    """Composed delta at eps' = j * epsilon from eq. (5)."""
    dj = closed_form_delta_j(epsilon, delta, eta, k, j)
    keep = (1 - mp.mpf(delta)) ** k
    return 1 - keep * (1 - dj)


def kairouz_closed_form(epsilon, delta, k, j):
    """Kairouz et al. eq. (6), for j with the same parity as k."""
    e = mp.e ** mp.mpf(epsilon)
    dj = mp.mpf(0)
    for ell in range(0, (k - j) // 2):
        dj += mp.binomial(k, ell) * (mp.e ** ((k - ell) * mp.mpf(epsilon)) - mp.e ** ((ell + j) * mp.mpf(epsilon)))
    dj /= (1 + e) ** k
    return 1 - (1 - mp.mpf(delta)) ** k * (1 - dj)


def gdp_delta_mp(mu, eps):
    """Exact mu-GDP profile in mpmath."""
    mu, eps = mp.mpf(mu), mp.mpf(eps)
    return mp.ncdf(-eps / mu + mu / 2) - mp.e**eps * mp.ncdf(-eps / mu - mu / 2)


def rr_composed_delta(prob, k, eps_prime):
    """Exact k-fold profile of boolean randomized response, by binomial enumeration."""
    p = mp.mpf(prob)
    lam = mp.log(p / (1 - p))
    total = mp.mpf(0)
    for u in range(k + 1):
        loss = (2 * u - k) * lam
        if loss > eps_prime:
            total += mp.binomial(k, u) * p**u * (1 - p) ** (k - u) * (1 - mp.e ** (mp.mpf(eps_prime) - loss))
    return total


def staircase_loss_masses(epsilon, gamma):
    """Exact P0 masses of the staircase's privacy loss {+eps, 0, -eps} (unit sensitivity).

    Integrates the piecewise-constant densities f0 and f1(x) = f0(x - 1) on
    [-M, M]; beyond M the loss is exactly -eps (right) or +eps (left).
    """
    eps, gamma = mp.mpf(epsilon), mp.mpf(gamma)
    b = mp.e**-eps
    a = (1 - b) / (2 * (gamma + b * (1 - gamma)))

    def f0(x):
        x = abs(x)
        k = mp.floor(x)
        r = x - k
        return a * b**k * (1 if r < gamma else b)

    big = 4
    points = set()
    for k in range(-big - 1, big + 2):
        for off in (0, gamma, -gamma, 1, 1 + gamma, 1 - gamma):
            x = k + off
            if -big <= x <= big:
                points.add(mp.mpf(x))
    points.update([mp.mpf(-big), mp.mpf(big)])
    points = sorted(points)
    masses = {1: mp.mpf(0), 0: mp.mpf(0), -1: mp.mpf(0)}
    for lo, hi in itertools.pairwise(points):
        if hi <= lo:
            continue
        mid = (lo + hi) / 2
        v0, v1 = f0(mid), f0(mid - 1)
        ratio = mp.log(v0 / v1) / eps
        cls = int(mp.nint(ratio))
        assert abs(ratio - cls) < mp.mpf(10) ** -50 and cls in (-1, 0, 1)
        masses[cls] += v0 * (hi - lo)
    tail = b**big / 2
    masses[-1] += tail
    masses[1] += tail
    return masses
