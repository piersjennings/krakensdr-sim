"""DOA estimators — pyArgus (the real device's DSP) with a numpy fallback.

The KrakenSDR DoA firmware is built on pyArgus, so when pyArgus runs we
call it directly: the simulator then runs the *same* Bartlett / Capon /
MUSIC / MEM code the hardware does. pyArgus, however, relies on the
deprecated `np.matrix` and can break on newer NumPy. To stay robust we
provide vectorised numpy-native equivalents
of the same four estimators and select them automatically when pyArgus is
unavailable or incompatible. The native path is cross-validated against
pyArgus (same peak, matching spectrum) and is also faster — the spectrum
is evaluated over the whole scan grid at once instead of in a Python loop.
"""
from __future__ import annotations

import numpy as np

from .array import scanning_vectors

ALGORITHMS = ("MUSIC", "Bartlett", "Capon", "MEM")


# --- pyArgus availability probe (run once) -------------------------------
def _probe_pyargus():
    try:
        from pyargus import directionEstimation as de
        # Tiny end-to-end probe — newer NumPy makes DOA_MUSIC raise on the
        # np.matrix scalar conversion, so exercise it rather than just import.
        M = 5
        X = (np.random.RandomState(0).randn(32, M)
             + 1j * np.random.RandomState(1).randn(32, M))
        R = de.corr_matrix_estimate(X, imp="mem_eff")
        sv = de.gen_uca_scanning_vectors(M, 0.37, np.arange(0, 360, 10.0))
        de.DOA_MUSIC(R, sv, signal_dimension=1)
        return de
    except Exception:
        return None


_DE = _probe_pyargus()
USING_PYARGUS = _DE is not None


# --- numpy-native estimators (vectorised over the scan grid) -------------
def _corr(X: np.ndarray) -> np.ndarray:
    """Spatial covariance from an M x N snapshot matrix."""
    n = X.shape[1]
    return (X @ X.conj().T) / n


def _quad(sv: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Per-angle Hermitian form diag(SV^H A SV) over an M x P scan matrix."""
    # einsum: for each column p, conj(sv_p)^T A sv_p
    return np.einsum("mp,mn,np->p", sv.conj(), A, sv)


def _native_spectrum(R, sv, algorithm, n_sources):
    M = R.shape[0]
    if algorithm == "Bartlett":
        return np.abs(_quad(sv, R))
    if algorithm == "Capon":
        Rinv = np.linalg.pinv(R)
        return 1.0 / np.abs(_quad(sv, Rinv))
    if algorithm == "MUSIC":
        evals, evecs = np.linalg.eigh(R)          # ascending eigenvalues
        En = evecs[:, : M - n_sources]            # noise subspace
        EEH = En @ En.conj().T
        return 1.0 / np.abs(_quad(sv, EEH))
    if algorithm == "MEM":
        Rinv = np.linalg.pinv(R)
        r = Rinv[:, 0]                            # column_select=0, as pyArgus
        proj = np.einsum("mp,m->p", sv.conj(), r)
        return 1.0 / np.abs(proj) ** 2
    raise ValueError(f"unknown algorithm {algorithm!r}; choose from {ALGORITHMS}")


def _pyargus_spectrum(R, sv, algorithm, n_sources):
    if algorithm == "MUSIC":
        return np.abs(_DE.DOA_MUSIC(R, sv, signal_dimension=n_sources))
    if algorithm == "Bartlett":
        return np.abs(_DE.DOA_Bartlett(R, sv))
    if algorithm == "Capon":
        return np.abs(_DE.DOA_Capon(R, sv))
    if algorithm == "MEM":
        return np.abs(_DE.DOA_MEM(R, sv))
    raise ValueError(f"unknown algorithm {algorithm!r}; choose from {ALGORITHMS}")


def estimate_doa(
    X: np.ndarray,
    M: int,
    r_lambda: float,
    thetas_deg: np.ndarray,
    algorithm: str = "MUSIC",
    n_sources: int = 1,
    fb_averaging: bool = False,
):
    """Estimate bearing from an M x N snapshot matrix.

    Returns (peak_bearing_deg, confidence_0_100, spectrum, thetas_deg).
    """
    thetas_deg = np.asarray(thetas_deg, dtype=float)
    sv = scanning_vectors(M, r_lambda, thetas_deg)

    if USING_PYARGUS:
        R = _DE.corr_matrix_estimate(X.T, imp="mem_eff")
        if fb_averaging:
            R = _DE.forward_backward_avg(R)
        spec = _pyargus_spectrum(R, sv, algorithm, n_sources)
    else:
        R = _corr(X)
        if fb_averaging:
            J = np.fliplr(np.eye(M))
            R = 0.5 * (R + J @ R.conj() @ J)
        spec = _native_spectrum(R, sv, algorithm, n_sources)

    spec = np.real(spec).astype(float)
    peak_idx = int(np.argmax(spec))
    peak_bearing = float(thetas_deg[peak_idx])

    # Confidence from peak prominence above the spectrum median.
    s = spec - spec.min()
    smax = s.max()
    if smax <= 0:
        conf = 0.0
    else:
        s = s / smax
        prominence = 1.0 - float(np.median(s))
        conf = float(np.clip(100.0 * prominence ** 2, 0.0, 100.0))

    return peak_bearing, conf, spec, thetas_deg
