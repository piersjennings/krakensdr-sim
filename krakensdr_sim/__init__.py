"""krakensdr-sim — a signal-level KrakenSDR direction-finding simulator.

Runs the same DSP chain a real KrakenSDR runs (coherent IQ -> spatial
covariance -> forward-backward averaging -> MUSIC / Bartlett / Capon / MEM,
via pyArgus) so that bearing error EMERGES from SNR, array geometry, and
multipath rather than being injected by a parametric formula.

Public API:
    simulate_bearing(...)         -> BearingResult   (core callable)
    simulate_blended_bearing(...) -> (bearing, conf) (co-channel blend)
    k_factor_from_conditions(...)                    (LOS condition -> K)
    DspConfig                                         (device settings)
"""
from .config import DspConfig
from .engine import (
    BearingResult,
    EmitterChannel,
    k_factor_from_conditions,
    simulate_bearing,
    simulate_blended_bearing,
)

__all__ = [
    "DspConfig",
    "BearingResult",
    "EmitterChannel",
    "simulate_bearing",
    "simulate_blended_bearing",
    "k_factor_from_conditions",
]

__version__ = "0.1.0"
