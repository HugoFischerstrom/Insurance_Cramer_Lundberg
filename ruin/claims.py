"""Claim-size distributions for the Cramér–Lundberg model.

Each distribution exposes what the three estimators and the analytical
benchmarks need:

* ``sample``             -- ordinary claim sizes (path simulation)
* ``sample_equilibrium`` -- the integrated-tail ("ladder height") law used by
                            the Pollaczek–Khinchine representation
* ``sample_tilted``      -- the Esscher-tilted law used by importance sampling
* ``mgf`` / ``mgf_prime``-- for the Lundberg equation and Cramér's constant
* ``integrated_tail``    -- int_u^inf  P(X > x) dx = E[(X - u)^+]

Two wrappers turn a gross claim distribution into the insurer's *retained*
claim distribution under reinsurance:

* ``Scaled``  -- quota-share / proportional:   Y = a X
* ``Capped``  -- excess-of-loss with retention: Y = min(X, M)
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy import integrate, special, stats


class ClaimDistribution(ABC):
    """Abstract positive claim-size distribution."""

    name: str = "claims"

    # ---- moments -----------------------------------------------------------
    @property
    @abstractmethod
    def mean(self) -> float: ...

    # ---- distribution functions -------------------------------------------
    @abstractmethod
    def pdf(self, x): ...

    @abstractmethod
    def sf(self, x):
        """Survival function P(X > x)."""

    @abstractmethod
    def integrated_tail(self, u):
        """int_u^inf P(X > x) dx  ( = E[(X-u)^+] )."""

    # ---- moment generating function ---------------------------------------
    @property
    def r_sup(self) -> float:
        """Right end of the mgf's domain. 0 means heavy-tailed (no mgf)."""
        return 0.0

    def mgf(self, r: float) -> float:
        raise ValueError(f"{self.name} has no moment generating function")

    def mgf_prime(self, r: float) -> float:
        raise ValueError(f"{self.name} has no moment generating function")

    # ---- samplers ----------------------------------------------------------
    @abstractmethod
    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray: ...

    @abstractmethod
    def sample_equilibrium(self, rng: np.random.Generator, size: int) -> np.ndarray:
        """Sample the integrated-tail law with density P(X > y) / E[X]."""

    def sample_tilted(self, rng: np.random.Generator, size: int, r: float) -> np.ndarray:
        """Sample the Esscher transform with density e^{r y} f(y) / M_X(r)."""
        raise ValueError(f"{self.name} cannot be exponentially tilted")

    @property
    def is_light_tailed(self) -> bool:
        return self.r_sup > 0


# ---------------------------------------------------------------------------
# Gross claim distributions
# ---------------------------------------------------------------------------
class Exponential(ClaimDistribution):
    """Exponential claims with rate ``beta`` (mean 1/beta)."""

    def __init__(self, mean: float = 1.0):
        self.beta = 1.0 / mean
        self.name = f"Exponential(mean={mean:g})"

    @property
    def mean(self):
        return 1.0 / self.beta

    @property
    def r_sup(self):
        return self.beta

    def pdf(self, x):
        x = np.asarray(x, dtype=float)
        return np.where(x >= 0, self.beta * np.exp(-self.beta * x), 0.0)

    def sf(self, x):
        return np.exp(-self.beta * np.maximum(x, 0.0))

    def integrated_tail(self, u):
        return self.sf(u) / self.beta

    def mgf(self, r):
        return np.inf if r >= self.beta else self.beta / (self.beta - r)

    def mgf_prime(self, r):
        return np.inf if r >= self.beta else self.beta / (self.beta - r) ** 2

    def sample(self, rng, size):
        return rng.exponential(self.mean, size)

    def sample_equilibrium(self, rng, size):
        # The exponential is its own integrated-tail law (memorylessness).
        return self.sample(rng, size)

    def sample_tilted(self, rng, size, r):
        return rng.exponential(1.0 / (self.beta - r), size)


class Gamma(ClaimDistribution):
    """Gamma claims with shape ``k`` and given mean (rate beta = k / mean).

    shape < 1 gives claims more variable than exponential, shape > 1 less.
    """

    def __init__(self, shape: float, mean: float = 1.0):
        self.k = shape
        self.beta = shape / mean
        self.name = f"Gamma(shape={shape:g}, mean={mean:g})"

    @property
    def mean(self):
        return self.k / self.beta

    @property
    def r_sup(self):
        return self.beta

    def pdf(self, x):
        return stats.gamma.pdf(x, self.k, scale=1.0 / self.beta)

    def sf(self, x):
        return stats.gamma.sf(x, self.k, scale=1.0 / self.beta)

    def integrated_tail(self, u):
        # E[(X-u)^+] = E[X] P(X_{k+1} > u) - u P(X_k > u)
        u = np.asarray(u, dtype=float)
        return self.mean * special.gammaincc(self.k + 1, self.beta * u) - u * special.gammaincc(
            self.k, self.beta * u
        )

    def mgf(self, r):
        return np.inf if r >= self.beta else (self.beta / (self.beta - r)) ** self.k

    def mgf_prime(self, r):
        if r >= self.beta:
            return np.inf
        return self.k * self.beta**self.k / (self.beta - r) ** (self.k + 1)

    def sample(self, rng, size):
        return rng.gamma(self.k, 1.0 / self.beta, size)

    def sample_equilibrium(self, rng, size):
        # Integrated-tail law = U * (size-biased X); size-biased Gamma(k) is Gamma(k+1).
        return rng.uniform(size=size) * rng.gamma(self.k + 1, 1.0 / self.beta, size)

    def sample_tilted(self, rng, size, r):
        return rng.gamma(self.k, 1.0 / (self.beta - r), size)


class Pareto(ClaimDistribution):
    """Pareto type II (Lomax) claims:  P(X > x) = (s / (s + x))^alpha.

    Heavy-tailed: no moment generating function exists, so there is no
    adjustment coefficient and the Lundberg bound does not apply.
    """

    def __init__(self, alpha: float, mean: float = 1.0):
        if alpha <= 1:
            raise ValueError("alpha must exceed 1 for a finite mean")
        self.alpha = alpha
        self.s = mean * (alpha - 1)
        self.name = f"Pareto(alpha={alpha:g}, mean={mean:g})"

    @property
    def mean(self):
        return self.s / (self.alpha - 1)

    def pdf(self, x):
        x = np.asarray(x, dtype=float)
        return np.where(
            x >= 0, self.alpha / self.s * (self.s / (self.s + np.maximum(x, 0))) ** (self.alpha + 1), 0.0
        )

    def sf(self, x):
        return (self.s / (self.s + np.maximum(x, 0.0))) ** self.alpha

    def integrated_tail(self, u):
        return self.mean * (self.s / (self.s + np.maximum(u, 0.0))) ** (self.alpha - 1)

    def sample(self, rng, size):
        return self.s * (rng.uniform(size=size) ** (-1.0 / self.alpha) - 1.0)

    def sample_equilibrium(self, rng, size):
        # Integrated tail of Lomax(alpha, s) is Lomax(alpha - 1, s).
        return self.s * (rng.uniform(size=size) ** (-1.0 / (self.alpha - 1)) - 1.0)


# ---------------------------------------------------------------------------
# Retained-claim wrappers (reinsurance)
# ---------------------------------------------------------------------------
class Scaled(ClaimDistribution):
    """Quota share: the cedant retains a fraction ``a`` of every claim, Y = a X."""

    def __init__(self, base: ClaimDistribution, a: float):
        if not 0 < a <= 1:
            raise ValueError("retained share must lie in (0, 1]")
        self.base, self.a = base, a
        self.name = f"{a:.0%} of {base.name}"

    @property
    def mean(self):
        return self.a * self.base.mean

    @property
    def r_sup(self):
        return self.base.r_sup / self.a

    def pdf(self, x):
        return self.base.pdf(np.asarray(x) / self.a) / self.a

    def sf(self, x):
        return self.base.sf(np.asarray(x) / self.a)

    def integrated_tail(self, u):
        return self.a * self.base.integrated_tail(np.asarray(u) / self.a)

    def mgf(self, r):
        return self.base.mgf(self.a * r)

    def mgf_prime(self, r):
        return self.a * self.base.mgf_prime(self.a * r)

    def sample(self, rng, size):
        return self.a * self.base.sample(rng, size)

    def sample_equilibrium(self, rng, size):
        return self.a * self.base.sample_equilibrium(rng, size)

    def sample_tilted(self, rng, size, r):
        return self.a * self.base.sample_tilted(rng, size, self.a * r)


def _rejection(rng, size, propose, accept_prob):
    """Vectorised rejection sampling: draw from ``propose``, keep with ``accept_prob``."""
    out = np.empty(size)
    filled, batch = 0, max(size, 1024)
    while filled < size:
        y = propose(batch)
        y = y[rng.uniform(size=y.size) < accept_prob(y)]
        take = min(y.size, size - filled)
        out[filled : filled + take] = y[:take]
        filled += take
    return out


class Capped(ClaimDistribution):
    """Excess-of-loss with retention ``M``: the cedant pays Y = min(X, M) per claim.

    Capping makes every claim bounded, so the retained claims always have a
    finite mgf -- even when the gross claims are heavy-tailed.
    """

    def __init__(self, base: ClaimDistribution, M: float):
        self.base, self.M = base, M
        self.name = f"min({base.name}, {M:g})"
        self._mgf_cache: dict[float, tuple[float, float]] = {}

    @property
    def mean(self):
        return self.base.mean - float(self.base.integrated_tail(self.M))

    @property
    def r_sup(self):
        return np.inf

    def pdf(self, x):
        # Density of the continuous part only (there is an atom at M).
        x = np.asarray(x, dtype=float)
        return np.where(x < self.M, self.base.pdf(x), 0.0)

    def sf(self, x):
        x = np.asarray(x, dtype=float)
        return np.where(x < self.M, self.base.sf(x), 0.0)

    def integrated_tail(self, u):
        u = np.asarray(u, dtype=float)
        return np.where(
            u < self.M, self.base.integrated_tail(u) - self.base.integrated_tail(self.M), 0.0
        )

    def _mgf_pair(self, r):
        if r not in self._mgf_cache:
            f, M = self.base.pdf, self.M
            atom = float(self.base.sf(M))
            body0 = integrate.quad(lambda x: np.exp(r * x) * f(x), 0, M, limit=200)[0]
            body1 = integrate.quad(lambda x: x * np.exp(r * x) * f(x), 0, M, limit=200)[0]
            self._mgf_cache[r] = (
                body0 + np.exp(r * M) * atom,
                body1 + M * np.exp(r * M) * atom,
            )
        return self._mgf_cache[r]

    def mgf(self, r):
        return self._mgf_pair(r)[0]

    def mgf_prime(self, r):
        return self._mgf_pair(r)[1]

    def sample(self, rng, size):
        return np.minimum(self.base.sample(rng, size), self.M)

    def sample_equilibrium(self, rng, size):
        # The retained survival function equals the gross one below M, so the
        # retained integrated-tail law is the gross one truncated to [0, M).
        return _rejection(
            rng, size, lambda n: self.base.sample_equilibrium(rng, n), lambda y: (y < self.M).astype(float)
        )

    def sample_tilted(self, rng, size, r):
        # Tilted law = mixture of an atom at M and a tilted body on [0, M).
        m = self.mgf(r)
        p_atom = np.exp(r * self.M) * float(self.base.sf(self.M)) / m
        is_atom = rng.uniform(size=size) < p_atom
        out = np.full(size, float(self.M))
        n_body = int((~is_atom).sum())
        if n_body:
            if r < self.base.r_sup:  # tilt the gross law, keep values below M
                propose = lambda n: self.base.sample_tilted(rng, n, r)  # noqa: E731
                accept = lambda y: (y < self.M).astype(float)  # noqa: E731
            else:  # heavy-tailed gross law: tilt by rejection on [0, M)
                propose = lambda n: self.base.sample(rng, n)  # noqa: E731
                accept = lambda y: np.where(y < self.M, np.exp(r * (y - self.M)), 0.0)  # noqa: E731
            out[~is_atom] = _rejection(rng, n_body, propose, accept)
        return out
