"""Multipath arrival model — the source of bearing realism.

A DOA estimator is only as realistic as the wavefronts you feed it. Give
MUSIC one clean steering vector and it is just a CRLB calculator. The
realistic effects (NLOS bias, peak splitting, co-channel capture) come
from feeding it a *direct* arrival plus *coherent specular* reflections.

This model is driven by a Rician K-factor — the LOS-to-scatter power ratio
implied by the propagation environment — so one physical parameter governs
the angular structure of the wavefront (and, if you also model amplitude
fading, that too):

    high K (clean LOS)  -> one dominant arrival, tight unbiased bearing
    low  K (cluttered)  -> strong scatter at an angular spread, biased bearing
    LOS fully blocked   -> direct suppressed, MUSIC locks the strongest
                           reflection -> large bias emerges naturally

Specular reflections are modelled as *coherent* with the direct path
(they carry the same symbol stream, scaled by a complex gain). This
correlation is exactly what degrades MUSIC and what forward-backward
averaging / spatial smoothing partially undo — letting the explorer show
that trade-off live.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .array import steering_vector


@dataclass
class Arrival:
    angle_deg: float       # direction of arrival
    amplitude: float       # voltage amplitude (sqrt of power)
    coherent: bool         # True => shares its group's symbol stream
    group: int = 0         # independent-source id. Specular reflections of one
                           # emitter share a group (coherent); different emitters
                           # (co-channel) get different groups (uncorrelated).


def _angular_spread_deg(k_linear: float) -> float:
    """Angular spread of the scatter cluster as a function of K.

    Clean LOS (K large) -> near-zero spread. Heavy clutter (K small) ->
    tens of degrees. The 1/(1+K) scaling matches the scatter power
    fraction so the spread grows as the scattered energy grows.
    """
    return 40.0 / (1.0 + k_linear)


def generate_arrivals(
    true_bearing_deg: float,
    k_linear: float,
    rng: np.random.RandomState,
    los_blocked: bool = False,
    n_scatter: int = 3,
) -> list[Arrival]:
    """Build the set of arrivals for one (TX, RX, freq) observation.

    Power is split between a direct component (fraction K/(1+K)) and
    `n_scatter` coherent specular reflections (sharing fraction 1/(1+K)).
    When the LOS is blocked the direct component is suppressed by 12 dB so
    a reflection dominates and the estimated bearing is pulled off truth.
    """
    arrivals: list[Arrival] = []

    direct_power = k_linear / (1.0 + k_linear)
    scatter_power = 1.0 / (1.0 + k_linear)

    if los_blocked:
        direct_power *= 10.0 ** (-12.0 / 10.0)   # -12 dB on the direct ray

    if direct_power > 0:
        arrivals.append(
            Arrival(true_bearing_deg, float(np.sqrt(direct_power)), coherent=False)
        )

    spread = _angular_spread_deg(k_linear)
    if n_scatter > 0 and scatter_power > 0:
        # Laplacian angular offsets around the LOS — heavier tails than a
        # Gaussian, matching measured power-azimuth spectra.
        offsets = rng.laplace(loc=0.0, scale=max(spread, 1e-3), size=n_scatter)
        per_power = scatter_power / n_scatter
        for off in offsets:
            ang = (true_bearing_deg + float(off)) % 360.0
            arrivals.append(Arrival(ang, float(np.sqrt(per_power)), coherent=True))

    return arrivals


def synthesize_snapshots(
    arrivals: list[Arrival],
    M: int,
    r_lambda: float,
    n_snapshots: int,
    snr_db: float,
    rng_static: np.random.RandomState,
    rng_dynamic: np.random.RandomState,
    calib_phase_std_deg: float = 0.0,
) -> np.ndarray:
    """Synthesise an M x N coherent IQ snapshot matrix.

    Two RNGs separate what physically persists from what re-rolls:

    * `rng_static`  — calibration error. A fixed property of the array
      (slow drift), so it must be the SAME every time a given link is
      observed, otherwise it would average away when the engine combines
      bearings over time. Seed it per (TX, RX, freq).
    * `rng_dynamic` — symbol streams and thermal receiver noise. These
      genuinely differ every integration window, so they SHOULD average
      down across repeated observations of a static link. Seed it per
      observation (per timestamp).

    The multipath *geometry* (scatter angles) is also static, but that is
    fixed upstream in `generate_arrivals` (also seeded per link). So the
    only error that survives temporal averaging is multipath bias +
    calibration — exactly as in the field.
    """
    n = int(n_snapshots)

    # One shared symbol stream per coherent group — DYNAMIC (the modulation
    # differs every window; only the manifold is fixed). Each emitter is its
    # own group, so co-channel emitters are uncorrelated; an emitter's
    # specular reflections share its group stream.
    coherent_groups = sorted({arr.group for arr in arrivals if arr.coherent})
    group_symbols = {
        g: (rng_dynamic.randn(n) + 1j * rng_dynamic.randn(n)) / np.sqrt(2.0)
        for g in coherent_groups
    }

    # Calibration error is a fixed property of the ARRAY — STATIC. Draw one
    # per-element residual phase and apply the same manifold distortion to
    # every wavefront this observation.
    if calib_phase_std_deg > 0:
        calib = np.exp(1j * np.radians(calib_phase_std_deg) * rng_static.randn(M))
    else:
        calib = np.ones(M, dtype=complex)

    X = np.zeros((M, n), dtype=complex)
    sig_power = 0.0
    for arr in arrivals:
        a = steering_vector(M, r_lambda, arr.angle_deg) * calib
        if arr.coherent:
            sym = group_symbols[arr.group]
        else:
            sym = (rng_dynamic.randn(n) + 1j * rng_dynamic.randn(n)) / np.sqrt(2.0)
        X += arr.amplitude * np.outer(a, sym)
        sig_power += arr.amplitude ** 2

    # Receiver thermal noise sized to the requested SNR — DYNAMIC.
    snr_lin = 10.0 ** (snr_db / 10.0)
    noise_power = sig_power / max(snr_lin, 1e-12)
    sigma = np.sqrt(noise_power / 2.0)
    noise = sigma * (rng_dynamic.randn(M, n) + 1j * rng_dynamic.randn(M, n))
    X += noise
    return X
