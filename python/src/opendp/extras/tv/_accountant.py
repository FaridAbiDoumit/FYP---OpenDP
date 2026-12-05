r"""Composition of (epsilon, delta, eta) mechanisms (Ghazi & Issa, Theorem 2).

The k-fold composition of (epsilon_i, delta_i, eta_i) mechanisms is dominated
by the composition of their dominating mechanisms. Each one has privacy loss

* :math:`+\infty` with probability :math:`\delta_i`,
* :math:`+\epsilon_i, 0, -\epsilon_i` with probabilities :math:`(1 - \delta_i)`
  times :math:`(1 - \alpha_i)e^{\epsilon_i}/(1 + e^{\epsilon_i})`, :math:`\alpha_i`,
  :math:`(1 - \alpha_i)/(1 + e^{\epsilon_i})`.

The finite parts are convolved on a lattice :math:`g\mathbb{Z}` (mixed
epsilons are rounded *up* to multiples of g, which keeps the bound valid),
giving a law P, and then

.. math::

    \delta(\epsilon') = 1 - \prod_i (1 - \delta_i)
        + \prod_i (1 - \delta_i) \sum_{L > \epsilon'} P(L) (1 - e^{\epsilon' - L}).

The paper's closed form (eq. 5) is never evaluated: it overflows and cancels.

Two engines compute P:

* ``"direct"``: exact log-space convolution, one three-point step at a time.
  Relative error is a few ulps per step, everywhere in the tails.
* ``"fft"``: for large k. Each query exponentially tilts the steps so the
  tilted law is centred on the query (a saddlepoint), convolves by FFT, and
  untilts. This keeps relative accuracy in the tail that the query needs.
  A bound on the FFT rounding error is added to every result.
"""

from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache
from typing import Iterable, Optional, Sequence, Union

import numpy as np

from opendp.extras.tv._numerics import ULP, TVParameterError, check_nonneg, check_unit, up
from opendp.extras.tv._region import TVParams, check_params, dominating_probs

__all__ = ["TVAccountant", "compose_tv", "kairouz_delta"]

# Element-updates allowed for the direct engine before switching to FFT.
_DIRECT_BUDGET = 4 * 10**7
_MAX_FFT_SIZE = 2**24


class _Group:
    """One distinct (epsilon, delta, eta) triple, repeated ``count`` times."""

    __slots__ = ("count", "log_probs", "n", "params")

    def __init__(self, params: TVParams, count: int):
        self.params = params
        self.count = count
        self.n = 0  # lattice multiple, set when the grid is chosen
        self.log_probs = (-math.inf, 0.0, -math.inf)  # (+n, 0, -n)


def _log(x: float) -> float:
    return math.log(x) if x > 0.0 else -math.inf


def _log_binom_pmf(u, m, p: float) -> np.ndarray:
    """log P(Bin(m, p) = u), vectorized, exact at p in {0, 1}."""
    from scipy.special import gammaln, xlog1py, xlogy  # type: ignore[import-untyped]

    u, m = np.asarray(u, dtype=float), np.asarray(m, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = gammaln(m + 1) - gammaln(u + 1) - gammaln(m - u + 1) + xlogy(u, p) + xlog1py(m - u, -p)
    return np.where((u < 0) | (u > m), -np.inf, out)


class TVAccountant:
    r"""Accountant for compositions of (epsilon, delta, eta) mechanisms.

    :param grid: lattice spacing for the privacy loss. ``None`` picks the
        common epsilon when all epsilons are integer multiples of the
        smallest one, and otherwise a spacing that fits ``max_support``.
        Every grid gives a valid bound. Pass an explicit grid to compare two
        accountants: the automatic grid depends on all epsilons, so it can
        round the other mechanisms differently.
    :param max_support: when epsilons are not multiples of a common value, the
        automatic grid is chosen so the composed loss has at most this many
        lattice points. Larger is tighter and slower.
    :param method: ``"auto"``, ``"direct"`` or ``"fft"``.

    >>> from opendp.extras.tv import TVAccountant
    >>> acct = TVAccountant().add(epsilon=1.0, delta=0.0, eta=0.3, count=5)
    >>> acct.tv() < TVAccountant().add(1.0, 0.0, None, count=5).tv()
    True
    >>> round(acct.delta(acct.epsilon(1e-3)), 6) <= 1e-3
    True
    """

    def __init__(self, grid: Optional[float] = None, max_support: int = 2**14 + 1, method: str = "auto"):
        if grid is not None:
            grid = check_nonneg("grid", grid)
            if grid == 0.0 or math.isinf(grid):
                raise TVParameterError("grid must be positive and finite")
        if method not in ("auto", "direct", "fft", "binomial"):
            raise TVParameterError("method must be 'auto', 'direct', 'fft' or 'binomial'")
        if int(max_support) < 3:
            raise TVParameterError("max_support must be at least 3")
        self._grid_arg = grid
        self._max_support = int(max_support)
        self._method = method
        self._groups: dict[TVParams, _Group] = {}
        self._built: Optional[_Built] = None

    # --- building -----------------------------------------------------------

    def add(self, epsilon: float, delta: float = 0.0, eta: Optional[float] = None, count: int = 1) -> "TVAccountant":
        """Record ``count`` mechanisms that are (epsilon, delta)-DP with eta-TV.

        ``eta=None`` means no TV information (eta is set to its maximum), which
        reproduces Kairouz et al.'s (epsilon, delta)-only composition.
        Parameters are validated: eta < delta, epsilon < 0, delta or eta
        outside [0, 1] raise :class:`TVParameterError`; eta above its maximum is clamped.
        """
        if isinstance(count, bool) or int(count) != count or count < 0:
            raise TVParameterError(f"count ({count}) must be a non-negative integer")
        params = check_params(epsilon, delta, eta)
        if count == 0:
            return self
        group = self._groups.get(params)
        if group is None:
            self._groups[params] = _Group(params, int(count))
        else:
            group.count += int(count)
        self._built = None
        return self

    def extend(self, triples: Iterable[Sequence[float]]) -> "TVAccountant":
        """Add each (epsilon, delta, eta) triple once."""
        for triple in triples:
            self.add(*triple)
        return self

    @property
    def steps(self) -> int:
        """Number of composed mechanisms."""
        return sum(g.count for g in self._groups.values())

    @property
    def grid(self) -> float:
        """Lattice spacing actually used (0.0 when every loss is zero or infinite)."""
        return self._build().grid

    def _build(self) -> "_Built":
        if self._built is None:
            self._built = _Built(list(self._groups.values()), self._grid_arg, self._max_support, self._method)
        return self._built

    # --- queries ------------------------------------------------------------

    def delta(self, epsilon: Union[float, Sequence[float], np.ndarray]):
        r"""Upper bound on :math:`\delta(\epsilon)` for the composition. Accepts arrays."""
        built = self._build()
        if np.ndim(epsilon) == 0:
            return built.delta(check_nonneg("epsilon", float(epsilon)))  # type: ignore[arg-type]
        return np.array([built.delta(check_nonneg("epsilon", float(e))) for e in np.asarray(epsilon).ravel()])

    def tv(self) -> float:
        """Composed total variation, :math:`\\delta(0)`: a bound on membership-inference advantage."""
        return self._build().delta(0.0)

    def epsilon(self, delta: float) -> float:
        """Smallest epsilon (up to bisection tolerance, rounded up) with delta(epsilon) <= ``delta``."""
        return self._build().epsilon(check_unit("delta", delta))

    def tradeoff_curve(self) -> tuple[np.ndarray, np.ndarray]:
        """Vertices (type I, type II) of the composed tradeoff curve, by increasing type I.

        The curve is the convex piecewise-linear interpolation of these vertices.
        """
        return self._build().tradeoff_curve()

    def tradeoff(self, t: Union[float, np.ndarray]):
        """Evaluate the composed tradeoff curve f(t) by linear interpolation of its vertices."""
        type_i, type_ii = self.tradeoff_curve()
        return np.interp(t, type_i, type_ii)

    def profile(self):
        """The privacy profile as a Python callable epsilon -> delta."""
        return lambda epsilon: self.delta(epsilon)

    def __repr__(self) -> str:
        parts = ", ".join(f"{g.count}x{tuple(g.params)}" for g in self._groups.values())
        return f"TVAccountant([{parts}])"


def compose_tv(triples: Iterable[Sequence[float]], **kwargs) -> TVAccountant:
    """Build a :class:`TVAccountant` from (epsilon, delta, eta) triples."""
    return TVAccountant(**kwargs).extend(triples)


def kairouz_delta(epsilon: float, delta: float, k: int, eps_prime: float) -> float:
    """Kairouz et al.'s optimal (epsilon, delta)-only composition (eta at its maximum)."""
    return TVAccountant().add(epsilon, delta, None, k).delta(eps_prime)


# --- engines ------------------------------------------------------------------


class _Built:
    """Everything derived from a fixed set of groups."""

    def __init__(self, groups: list[_Group], grid_arg, max_support: int, method: str):
        # infinite-loss part: 1 - prod (1 - delta_i)
        log_keep = 0.0
        for g in groups:
            if g.params.delta == 1.0:
                log_keep = -math.inf
                break
            log_keep += g.count * math.log1p(-g.params.delta)
        self.log_keep = log_keep
        self.keep_up = min(1.0, up(math.exp(log_keep), 4)) if log_keep > -math.inf else 0.0
        if log_keep == -math.inf:
            self.delta_inf = 1.0
        elif log_keep == 0.0:
            self.delta_inf = 0.0
        else:
            self.delta_inf = min(1.0, up(-math.expm1(log_keep), 4))

        self.finite = [g for g in groups if dominating_probs(*g.params)[0] > 0.0]
        self.steps = sum(g.count for g in self.finite)
        self.grid = 0.0
        self.j_max = 0
        if not self.finite or self.keep_up == 0.0:
            self.engine = "trivial"
            return
        self._choose_grid(grid_arg, max_support)
        for g in self.finite:
            eps_grid = g.n * self.grid
            p_plus, p_zero, p_minus = dominating_probs(eps_grid, g.params.delta, min(g.params.eta, 1.0))
            g.log_probs = (_log(p_plus), _log(p_zero), _log(p_minus))
        self.j_max = sum(g.count * g.n for g in self.finite)
        cost = self._direct_cost()
        single = len(self.finite) == 1 and self.finite[0].params.epsilon >= 1e-3
        if method == "binomial" or (method == "auto" and single and self.steps > 256):
            if not single:
                raise TVParameterError("the binomial engine needs one repeated triple with epsilon >= 1e-3")
            self.engine = "binomial"
            self._setup_binomial()
        elif method == "direct" or (method == "auto" and cost <= _DIRECT_BUDGET):
            self.engine = "direct"
            self._run_direct()
        else:
            self.engine = "fft"
            self.fft_size = 1 << int(math.ceil(math.log2(2 * self.j_max + 1)))
            if self.fft_size > _MAX_FFT_SIZE:
                raise TVParameterError(
                    f"composed loss support ({2 * self.j_max + 1}) is too large; pass a coarser grid"
                )
            self._tilted = lru_cache(maxsize=256)(self._tilted_pmf)

    # --- grid ---------------------------------------------------------------

    def _choose_grid(self, grid_arg, max_support: int):
        epsilons = [g.params.epsilon for g in self.finite]
        if grid_arg is not None:
            grid = float(grid_arg)
            mults = [max(1, math.ceil(e / grid)) for e in epsilons]
        else:
            e_min = min(epsilons)
            room = (max_support - 1) // 2
            mults = None
            # exact lattice: a common divisor e_min / q of every epsilon, if one fits
            for q in range(1, 1001):
                ratios = [q * e / e_min for e in epsilons]
                if all(abs(r - round(r)) <= 1e-9 * r for r in ratios):
                    cand = [int(round(r)) for r in ratios]
                    size = sum(g.count * n for g, n in zip(self.finite, cand))
                    if size <= max(room, 64 * sum(g.count for g in self.finite)):
                        mults = cand
                    break
            if mults is None:
                # n_i <= eps_i / g + 1, so sum c_i n_i <= total / g + sum c_i; pick g so the
                # support 2 sum c_i n_i + 1 fits, but never finer than e_min / 1000
                total = sum(g.count * g.params.epsilon for g in self.finite)
                room = (max_support - 1) // 2 - sum(g.count for g in self.finite)
                grid = max(e_min / 1000.0, total / room) if room > 0 else max(epsilons)
                mults = [max(1, math.ceil(e / grid)) for e in epsilons]
            # smallest spacing that still rounds every epsilon up
            grid = max(e / n for e, n in zip(epsilons, mults))
        # n * grid must be at least epsilon in exact arithmetic, so the grid only rounds up
        for n, e in zip(mults, epsilons):
            while Fraction(n) * Fraction(grid) < Fraction(e):
                grid = math.nextafter(grid, math.inf)
        for g, n in zip(self.finite, mults):
            g.n = n
        self.grid = grid

    def _direct_cost(self) -> int:
        width, cost = 1, 0
        for g in self.finite:
            # cost of g.count steps starting from the current width
            cost += g.count * width + g.n * g.count * (g.count + 1)
            width += 2 * g.n * g.count
        return cost

    # --- direct engine ------------------------------------------------------

    def _run_direct(self):
        logp = np.zeros(1)
        with np.errstate(invalid="ignore"):
            for g in self.finite:
                lp, l0, lm = g.log_probs
                n = g.n
                for _ in range(g.count):
                    size = logp.size
                    new = np.full(size + 2 * n, -np.inf)
                    new[:size] = logp + lm
                    new[n : n + size] = np.logaddexp(new[n : n + size], logp + l0)
                    new[2 * n :] = np.logaddexp(new[2 * n :], logp + lp)
                    logp = new
        self.log_pmf = logp  # index i <-> J = i - j_max
        self.rel_pad = (4 * self.steps + 16) * ULP

    def _delta_direct(self, eps_prime: float) -> float:
        j = np.arange(-self.j_max, self.j_max + 1)
        losses = j * self.grid
        mask = losses > eps_prime
        if not mask.any():
            return 0.0
        with np.errstate(divide="ignore"):
            log_w = np.log(-np.expm1(eps_prime - losses[mask]))
        terms = self.log_pmf[mask] + log_w
        top = terms.max()
        if top == -np.inf:
            return 0.0
        total = math.exp(top) * float(np.exp(terms - top).sum())
        return total * (1.0 + self.rel_pad)

    # --- binomial engine (one repeated triple) ---------------------------------
    #
    # With k steps, the number of nonzero steps is N ~ Bin(k, 1 - alpha), and
    # given N = m the number of +eps steps is U ~ Bin(m, q), q = e^eps/(1 + e^eps).
    # Since q^u (1-q)^(m-u) e^{-eps(2u - m)} = (1-q)^u q^(m-u),
    #   E[(1 - e^{eps' - L})_+ | N = m] = SF(u0-1; m, q) - e^{eps'} SF(u0-1; m, 1-q)
    # over u >= u0, the smallest u with eps (2u - m) > eps'. The first term
    # (u = u0) is split off so the remaining difference has every factor at
    # least 1 - e^{-2 eps}, bounding the cancellation.

    def _setup_binomial(self):
        g = self.finite[0]
        lp, l0, lm = g.log_probs
        self.bin_k = g.count
        # beta = p+ + p-, not 1 - p0: the subtraction cancels when beta is small.
        # Rounding beta up is conservative: the composed profile grows with eta.
        self.bin_beta = min(1.0, up(math.exp(lp) + math.exp(lm), 4)) if l0 > -math.inf else 1.0
        self.bin_q = math.exp(lp - np.logaddexp(lp, lm))
        self.bin_eps = g.n * self.grid
        k = g.count
        # scipy's incomplete beta is accurate to ~1e-14; log-gamma differences lose ~ulp * k log k
        self.rel_pad = 1e-12 * (2.0 + 1.0 / -math.expm1(-2.0 * self.bin_eps)) + 16 * ULP * (k + 1) * math.log(k + 2)
        m = np.arange(k + 1)
        log_w = _log_binom_pmf(m, k, self.bin_beta)
        # keep every mixture weight that a float can hold; the rest (below
        # e^-745 each) is bounded by its total mass (each inner expectation is at most 1).
        # A tighter cutoff would put a floor under delta and make epsilon(tiny delta) loose.
        top = log_w.max()
        keep = log_w >= top - 750.0
        self.bin_m, self.bin_log_w = m[keep], log_w[keep]
        dropped = log_w[~keep]
        self.bin_dropped = float(np.exp(dropped).sum()) if dropped.size else 0.0

    def _delta_binomial(self, eps_prime: float) -> float:
        from scipy.special import bdtrc  # type: ignore[import-untyped]

        q, eps = self.bin_q, self.bin_eps
        m, log_w = self.bin_m, self.bin_log_w
        t = eps_prime / eps
        u0 = np.floor((m + t) / 2.0).astype(np.int64) + 1
        # guard the strict inequality eps (2 u0 - m) > eps' against rounding
        u0 = np.where(eps * (2 * (u0 - 1) - m) > eps_prime, u0 - 1, u0)
        u0 = np.where(eps * (2 * u0 - m) > eps_prime, u0, u0 + 1)
        valid = u0 <= m
        if not valid.any():
            # the dropped mixture weights may still reach eps', so keep their bound
            return self.bin_dropped
        m, u0, log_w = m[valid], u0[valid], log_w[valid]
        with np.errstate(divide="ignore", invalid="ignore"):
            first = _log_binom_pmf(u0, m, q) + np.log(-np.expm1(eps_prime - eps * (2 * u0 - m)))
            sf_q = np.log(bdtrc(u0, m, q))  # P(U > u0) = P(U >= u0 + 1)
            sf_r = np.log(bdtrc(u0, m, 1.0 - q))
            rest = sf_q + np.log(np.maximum(-np.expm1(eps_prime + sf_r - sf_q), 0.0))
            rest = np.where(np.isfinite(sf_q), rest, -np.inf)
            inner = np.logaddexp(first, rest)
        terms = log_w + inner
        top = terms.max()
        if top == -np.inf:
            return self.bin_dropped
        total = math.exp(top) * float(np.exp(terms - top).sum())
        return total * (1.0 + self.rel_pad) + self.bin_dropped

    def _binomial_log_pmf(self) -> np.ndarray:
        k, q = self.bin_k, self.bin_q
        out = np.full(2 * k + 1, -np.inf)
        for mi, lw in zip(self.bin_m, self.bin_log_w):
            u = np.arange(mi + 1)
            j = 2 * u - mi
            out[j + k] = np.logaddexp(out[j + k], lw + _log_binom_pmf(u, mi, q))
        return out

    # --- fft engine ---------------------------------------------------------

    def _tilt_terms(self, theta: float):
        """Per-group tilted log-probabilities and log m_i(theta)."""
        out = []
        for g in self.finite:
            lp, l0, lm = g.log_probs
            a = np.array([lp + theta * g.n, l0, lm - theta * g.n])
            log_m = float(np.logaddexp.reduce(a))
            out.append((a - log_m, log_m))
        return out

    def _tilted_mean(self, theta: float) -> float:
        mean = 0.0
        for g, (a, _) in zip(self.finite, self._tilt_terms(theta)):
            mean += g.count * g.n * (math.exp(a[0]) - math.exp(a[2]))
        return mean

    def _saddle(self, j_star: float) -> float:
        if self._tilted_mean(0.0) >= j_star:
            return 0.0
        lo, hi = 0.0, 1.0
        while self._tilted_mean(hi) < j_star:
            lo, hi = hi, hi * 2.0
            if hi > 1e4:
                return hi
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if self._tilted_mean(mid) < j_star:
                lo = mid
            else:
                hi = mid
        return lo

    def _tilted_pmf(self, theta: float):
        n_fft = self.fft_size
        spectrum = np.ones(n_fft // 2 + 1, dtype=complex)
        log_c = 0.0
        for g, (a, log_m) in zip(self.finite, self._tilt_terms(theta)):
            kernel = np.zeros(n_fft)
            q = np.exp(a)
            kernel[g.n % n_fft] += q[0]
            kernel[0] += q[1]
            kernel[(-g.n) % n_fft] += q[2]
            spectrum *= np.fft.rfft(kernel) ** g.count
            log_c += g.count * log_m
        pmf = np.fft.irfft(spectrum, n_fft)
        idx = np.arange(-self.j_max, self.j_max + 1) % n_fft
        tau = (8 * self.steps + 16 * math.log2(n_fft) + 32) * ULP
        return np.maximum(pmf[idx], 0.0), log_c, tau

    def _delta_fft(self, eps_prime: float) -> float:
        j_star = eps_prime / self.grid
        if j_star >= self.j_max:
            return 0.0
        theta = self._saddle(j_star)
        theta = float(np.round(theta, 6))  # share cached FFTs between nearby queries
        pmf, log_c, tau = self._tilted(theta)
        j = np.arange(-self.j_max, self.j_max + 1)
        mask = j * self.grid > eps_prime
        jm = j[mask]
        with np.errstate(divide="ignore"):
            log_w = np.log(-np.expm1(eps_prime - jm * self.grid))
            log_scale = log_c - theta * jm
            terms = log_scale + np.log(pmf[mask]) + log_w
            err_terms = log_scale + math.log(tau)
        top = max(terms.max(), err_terms.max())
        total = float(np.exp(terms - top).sum() + np.exp(err_terms - top).sum())
        return min(1.0, math.exp(top) * total * (1.0 + 1e-12))

    # --- shared queries -----------------------------------------------------

    def delta(self, eps_prime: float) -> float:
        if self.engine == "trivial":
            return self.delta_inf
        if self.engine == "direct":
            fin = self._delta_direct(eps_prime)
        elif self.engine == "binomial":
            fin = self._delta_binomial(eps_prime)
        else:
            fin = self._delta_fft(eps_prime)
        if fin == 0.0:
            return self.delta_inf
        return min(1.0, up(self.delta_inf + up(self.keep_up * fin, 2), 2))

    def max_loss(self) -> float:
        return self.j_max * self.grid

    def epsilon(self, target: float) -> float:
        if target >= 1.0:
            return 0.0
        if self.delta(0.0) <= target:
            return 0.0
        if self.delta_inf > target:
            return math.inf
        lo, hi = 0.0, up(self.max_loss(), 2)
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            if mid in (lo, hi):
                break
            if self.delta(mid) <= target:
                hi = mid
            else:
                lo = mid
        return hi

    def tradeoff_curve(self) -> tuple[np.ndarray, np.ndarray]:
        keep = 0.0 if self.log_keep == -math.inf else math.exp(self.log_keep)
        atom = 1.0 - keep
        if self.engine == "trivial":
            p0 = np.array([1.0])
            losses = np.array([0.0])
        elif self.engine in ("direct", "binomial"):
            log_pmf = self.log_pmf if self.engine == "direct" else self._binomial_log_pmf()
            p0 = np.exp(log_pmf)
            losses = np.arange(-self.j_max, self.j_max + 1) * self.grid
        else:
            pmf, _, _ = self._tilted(0.0)
            p0 = pmf / pmf.sum()
            losses = np.arange(-self.j_max, self.j_max + 1) * self.grid
        p1 = p0 * np.exp(-losses)
        # accept H0 on the largest losses first; +inf (prob. atom under P0) comes first
        order = np.argsort(-losses, kind="stable")
        type_i = np.concatenate([[1.0, 1.0 - atom], 1.0 - atom - keep * np.cumsum(p0[order]), [0.0]])
        type_ii = np.concatenate([[0.0, 0.0], keep * np.cumsum(p1[order]), [1.0]])
        type_i = np.clip(type_i, 0.0, 1.0)
        type_ii = np.clip(type_ii, 0.0, 1.0)
        type_i[-2] = 0.0
        # one vertex per type I, with the smallest type II (drops dominated corners)
        order = np.lexsort((type_ii, type_i))
        type_i, type_ii = type_i[order], type_ii[order]
        first = np.concatenate([[True], np.diff(type_i) > 0])
        return type_i[first].copy(), type_ii[first].copy()
