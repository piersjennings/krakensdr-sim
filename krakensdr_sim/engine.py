"""Top-level signal-level DF: synthesise a wavefront, run the device DSP.

`simulate_bearing` is the single top-level callable. Given a true bearing,
an SNR, and the propagation K-factor, it builds the multipath wavefront,
forms the coherent covariance, runs the configured estimator, and returns
the estimated bearing — the error emerges from the physics rather than
being injected from a formula.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .array import radius_wavelengths
from .arrivals import Arrival, generate_arrivals, synthesize_snapshots
from .config import DspConfig
from .estimators import estimate_doa


@dataclass
class EmitterChannel:
    """One co-channel emitter as seen by a receiver, for blended DF."""
    true_bearing_deg: float
    rx_power_dbm: float
    k_linear: float
    los_blocked: bool = False


@dataclass
class BearingResult:
    estimated_bearing_deg: float
    confidence: float                 # 0..100, from peak prominence
    true_bearing_deg: float
    error_deg: float                  # signed, wrapped to [-180, 180]
    snr_db: float
    k_linear: float
    spectrum: np.ndarray
    thetas_deg: np.ndarray


def k_factor_from_conditions(distance_m: float, obstacles_count: int,
                             los_blocked: bool) -> float:
    """Rician K (linear) from propagation conditions.

    A simple mapping from range / obstruction to the LOS-to-scatter ratio.
    Tune the thresholds to your environment, or supply K directly.
    """
    if los_blocked:
        return 0.5
    if obstacles_count >= 3 or distance_m > 8000:
        return 2.0
    if obstacles_count >= 1 or distance_m > 3000:
        return 6.0
    return 12.0


def _wrap180(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


def simulate_bearing(
    true_bearing_deg: float,
    snr_db: float,
    k_linear: float,
    radius_m: float,
    freq_mhz: float,
    rng: np.random.RandomState,
    config: DspConfig | None = None,
    los_blocked: bool = False,
    rng_dynamic: np.random.RandomState | None = None,
) -> BearingResult:
    """Simulate one bearing estimate.

    `rng` is the STATIC stream — multipath geometry + calibration, the
    things that persist for a fixed link and do NOT average out. Seed it
    per (TX, RX, freq).

    `rng_dynamic` is the per-observation stream — thermal noise + finite
    snapshots, which DO average out across repeated observations. Seed it
    per timestamp. If omitted it defaults to `rng`, reproducing the
    original "freeze everything" behaviour (used by the explorer and the
    static validation sweeps).
    """
    cfg = config or DspConfig()
    M = cfg.n_elements
    r_lambda = radius_wavelengths(radius_m, freq_mhz)
    if rng_dynamic is None:
        rng_dynamic = rng

    arrivals = generate_arrivals(
        true_bearing_deg, k_linear, rng,
        los_blocked=los_blocked, n_scatter=cfg.n_scatter,
    )
    X = synthesize_snapshots(
        arrivals, M, r_lambda, cfg.n_snapshots, snr_db, rng, rng_dynamic,
        calib_phase_std_deg=cfg.calib_phase_std_deg,
    )
    thetas = cfg.scan_grid()
    peak, conf, spec, thetas = estimate_doa(
        X, M, r_lambda, thetas,
        algorithm=cfg.algorithm, n_sources=cfg.n_sources,
        fb_averaging=cfg.fb_averaging,
    )

    return BearingResult(
        estimated_bearing_deg=peak,
        confidence=conf,
        true_bearing_deg=true_bearing_deg % 360.0,
        error_deg=_wrap180(peak - true_bearing_deg),
        snr_db=snr_db,
        k_linear=k_linear,
        spectrum=spec,
        thetas_deg=thetas,
    )


def simulate_blended_bearing(
    emitters: list[EmitterChannel],
    radius_m: float,
    freq_mhz: float,
    rng: np.random.RandomState,
    config: DspConfig | None = None,
    rng_dynamic: np.random.RandomState | None = None,
):
    """Co-channel blended bearing: ONE bearing from several simultaneous emitters.

    A real DF array on a shared channel forms a single covariance containing
    every emitter present, so MUSIC returns one bearing pulled between them
    (power-weighted), not a clean bearing per emitter. Each emitter is an
    independent source group with its own multipath; its arrivals are scaled
    by its received voltage amplitude relative to the strongest emitter, so a
    weaker co-channel signal pulls the estimate in proportion to its power.

    Returns (bearing_deg, confidence). Falls back to a single emitter
    transparently (identical to simulate_bearing for len==1).
    """
    cfg = config or DspConfig()
    M = cfg.n_elements
    r_lambda = radius_wavelengths(radius_m, freq_mhz)
    if rng_dynamic is None:
        rng_dynamic = rng
    if not emitters:
        raise ValueError("simulate_blended_bearing requires at least one emitter")

    strongest_dbm = max(e.rx_power_dbm for e in emitters)
    snr_db = strongest_dbm - cfg.noise_floor_dbm

    arrivals: list[Arrival] = []
    for gi, em in enumerate(emitters):
        rel_amp = 10.0 ** ((em.rx_power_dbm - strongest_dbm) / 20.0)  # voltage ratio
        em_arrivals = generate_arrivals(
            em.true_bearing_deg, em.k_linear, rng,
            los_blocked=em.los_blocked, n_scatter=cfg.n_scatter,
        )
        for a in em_arrivals:
            arrivals.append(Arrival(a.angle_deg, a.amplitude * rel_amp,
                                    a.coherent, group=gi))

    X = synthesize_snapshots(
        arrivals, M, r_lambda, cfg.n_snapshots, snr_db, rng, rng_dynamic,
        calib_phase_std_deg=cfg.calib_phase_std_deg,
    )
    thetas = cfg.scan_grid()
    peak, conf, _spec, _thetas = estimate_doa(
        X, M, r_lambda, thetas,
        algorithm=cfg.algorithm, n_sources=cfg.n_sources,
        fb_averaging=cfg.fb_averaging,
    )
    return peak % 360.0, conf
