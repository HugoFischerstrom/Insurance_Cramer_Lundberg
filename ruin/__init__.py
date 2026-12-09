"""Ruin theory in the Cramér–Lundberg model: simulation vs. classical bounds."""

from .claims import Capped, Exponential, Gamma, Pareto, Scaled
from .model import CramerLundberg, excess_of_loss, quota_share, reinsurance_premium
from .simulation import (
    RuinEstimate,
    finite_horizon,
    importance_sampling,
    pollaczek_khinchine,
    sample_paths,
)
from .theory import (
    adjustment_coefficient,
    capital_for_target,
    cramer_constant,
    cramer_lundberg_approx,
    exact_ruin_exponential,
    lundberg_bound,
    subexponential_approx,
)

__all__ = [
    "Capped", "Exponential", "Gamma", "Pareto", "Scaled",
    "CramerLundberg", "excess_of_loss", "quota_share", "reinsurance_premium",
    "RuinEstimate", "finite_horizon", "importance_sampling", "pollaczek_khinchine", "sample_paths",
    "adjustment_coefficient", "capital_for_target", "cramer_constant", "cramer_lundberg_approx",
    "exact_ruin_exponential", "lundberg_bound", "subexponential_approx",
]
