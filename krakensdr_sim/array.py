"""Uniform circular array (UCA) geometry and steering vectors.

This mirrors the conventions used by pyArgus' `gen_uca_scanning_vectors`
(which is what the real KrakenSDR DoA DSP uses) so that an arrival
synthesised here and a scanning vector used by the estimator share the
same angular reference. The consequence is that, at high SNR with a
single arrival, the MUSIC peak lands exactly on the injected bearing —
no calibration offset between "truth" and "estimate".

The KrakenSDR default is a 5-element UCA. The physical radius is taken
from the receiver's `array_aperture_m` (band-specific: VHF arrays are
physically larger than UHF arrays), and normalised to wavelengths for
the steering-vector phase term.
"""
from __future__ import annotations

import numpy as np

C_M_PER_US = 299.792458  # speed of light, m per microsecond (== m*MHz / 1e0)


def wavelength_m(freq_mhz: float) -> float:
    """Free-space wavelength in metres for a frequency in MHz."""
    return 300.0 / float(freq_mhz)


def radius_wavelengths(radius_m: float, freq_mhz: float) -> float:
    """UCA radius expressed in wavelengths (the form the phase term needs)."""
    return float(radius_m) / wavelength_m(freq_mhz)


def steering_vector(M: int, r_lambda: float, theta_deg: float) -> np.ndarray:
    """Array response (M-vector) for a plane wave from `theta_deg`.

    Uses the identical phase convention as pyArgus' UCA scanning vectors:
        a_j(theta) = exp(j * 2*pi * r_lambda * cos(theta - j*360/M))
    with element j positioned at angular offset j*360/M around the ring.
    """
    j = np.arange(M)
    phase = 2.0 * np.pi * r_lambda * np.cos(
        np.radians(theta_deg - j * (360.0 / M))
    )
    return np.exp(1j * phase)


def scanning_vectors(M: int, r_lambda: float, thetas_deg: np.ndarray) -> np.ndarray:
    """M x P matrix of steering vectors over the scan grid `thetas_deg`.

    Equivalent to pyArgus.gen_uca_scanning_vectors but vectorised. Kept
    here so the package has no hard import-time dependency on pyArgus for
    the geometry (the estimators still call pyArgus for the DOA maths).
    """
    thetas_deg = np.asarray(thetas_deg, dtype=float)
    j = np.arange(M)[:, None]                      # M x 1
    th = thetas_deg[None, :]                        # 1 x P
    phase = 2.0 * np.pi * r_lambda * np.cos(
        np.radians(th - j * (360.0 / M))
    )
    return np.exp(1j * phase)                       # M x P
