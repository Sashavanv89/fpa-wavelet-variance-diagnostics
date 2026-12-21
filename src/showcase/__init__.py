"""Public benchmark testbed, U.S. Census EITS macro loaders, and legacy FP&A baselines."""

from showcase.baselines import (
    holt_winters_causal,
    static_materiality_yoy,
    stl_trailing_ma_causal,
)
from showcase.census_loader import (
    DEFAULT_SERIES,
    CensusSeriesSpec,
    fetch_census_series,
    load_all_census,
)
from showcase.synthetic_pnl import generate_broken_pnl, save_broken_pnl

__all__ = [
    "DEFAULT_SERIES",
    "CensusSeriesSpec",
    "fetch_census_series",
    "generate_broken_pnl",
    "holt_winters_causal",
    "load_all_census",
    "save_broken_pnl",
    "static_materiality_yoy",
    "stl_trailing_ma_causal",
]