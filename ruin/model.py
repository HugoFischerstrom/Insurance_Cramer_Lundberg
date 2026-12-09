"""The Cramér–Lundberg surplus process and reinsurance treaties.

    U(t) = u + c t - sum_{i=1}^{N(t)} X_i

N is a Poisson process with intensity ``lam``; X_i are iid claims; ``c`` is the
premium rate. The insurer is *ruined* if U(t) < 0 for some t.
"""

from __future__ import annotations

from dataclasses import dataclass

from .claims import Capped, ClaimDistribution, Scaled


@dataclass(frozen=True)
class CramerLundberg:
    lam: float
    claims: ClaimDistribution
    c: float

    @classmethod
    def from_loading(cls, lam: float, claims: ClaimDistribution, theta: float) -> "CramerLundberg":
        """Premium set by the expected-value principle: c = (1 + theta) lam E[X]."""
        return cls(lam, claims, (1 + theta) * lam * claims.mean)

    @property
    def expected_claims_rate(self) -> float:
        return self.lam * self.claims.mean

    @property
    def theta(self) -> float:
        """Effective safety loading c / (lam E[X]) - 1."""
        return self.c / self.expected_claims_rate - 1

    @property
    def rho(self) -> float:
        """Traffic intensity lam E[X] / c  (= psi(0))."""
        return self.expected_claims_rate / self.c

    def check_net_profit(self) -> None:
        if self.c <= self.expected_claims_rate:
            raise ValueError(
                f"Net profit condition fails (theta = {self.theta:.3f} <= 0): ruin is certain."
            )


# ---------------------------------------------------------------------------
# Reinsurance: the cedant's net position
# ---------------------------------------------------------------------------
def quota_share(gross: CramerLundberg, retention: float, xi: float) -> CramerLundberg:
    """Proportional reinsurance: cede (1 - retention) of every claim.

    The reinsurer charges by the expected-value principle with loading ``xi``,
    so the cedant's net premium rate is c - (1 + xi) lam (1 - a) E[X].
    """
    ceded_mean = (1 - retention) * gross.claims.mean
    c_net = gross.c - (1 + xi) * gross.lam * ceded_mean
    return CramerLundberg(gross.lam, Scaled(gross.claims, retention), c_net)


def excess_of_loss(gross: CramerLundberg, retention: float, xi: float) -> CramerLundberg:
    """Per-risk excess-of-loss: the reinsurer pays (X - M)^+ on every claim."""
    ceded_mean = float(gross.claims.integrated_tail(retention))
    c_net = gross.c - (1 + xi) * gross.lam * ceded_mean
    return CramerLundberg(gross.lam, Capped(gross.claims, retention), c_net)


def reinsurance_premium(gross: CramerLundberg, net: CramerLundberg) -> float:
    """Premium rate paid away to the reinsurer."""
    return gross.c - net.c
