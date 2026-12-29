"""Endpoint registry and challenge-level constants."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Scale = Literal["log10", "linear", "tier"]


@dataclass(frozen=True)
class Endpoint:
    key: str
    label: str
    units: str
    scale: Scale
    positive: bool = False
    lo: float | None = None
    hi: float | None = None


# Regression endpoints for the "ADME & RPTEC Regression" track.
REGRESSION_ENDPOINTS: tuple[Endpoint, ...] = (
    Endpoint("HLM_CLint", "Microsomal clearance", "uL/min/mg", "log10", positive=True),
    Endpoint("MDCK-MDR1_Papp", "MDCK-MDR1 permeability", "1e-6 cm/s", "log10", positive=True),
    Endpoint("PPB_fu", "Plasma protein binding (fu)", "fraction unbound", "log10", positive=True, lo=0.0, hi=1.0),
    Endpoint("RPTEC_Cytotoxicity", "RPTEC cytotoxicity", "% cell death", "linear", lo=0.0, hi=100.0),
)

HERG_ENDPOINT = Endpoint("hERG_Tier", "hERG tier", "tier", "tier", lo=0, hi=2)

# Tier thresholds from the challenge brief.
TIER_LOW_MAX = 30.0     # < 30% inhibition   -> tier 0
TIER_HIGH_MIN = 70.0    # >= 70% inhibition  -> tier 2


def endpoint_by_key(key: str) -> Endpoint:
    for ep in (*REGRESSION_ENDPOINTS, HERG_ENDPOINT):
        if ep.key == key:
            return ep
    raise KeyError(f"Unknown endpoint: {key}")


def derive_tier(inhibition: float) -> int:
    """Map percent hERG inhibition to the 3-tier scheme."""
    if inhibition < TIER_LOW_MAX:
        return 0
    if inhibition >= TIER_HIGH_MIN:
        return 2
    return 1
