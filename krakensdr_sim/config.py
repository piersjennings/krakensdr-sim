"""Device configuration — mirrors the real KrakenSDR's tunable settings."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DspConfig:
    """Signal-level DF configuration.

    Defaults reproduce a stock 5-element KrakenSDR running MUSIC. Every
    field maps to something a real operator can change, which is what
    makes the explorer useful: flip `algorithm`, toggle `fb_averaging`,
    drop `n_snapshots`, and watch the bearing quality respond.
    """
    n_elements: int = 5                 # KrakenSDR is a 5-channel coherent receiver
    algorithm: str = "MUSIC"            # MUSIC | Bartlett | Capon | MEM
    n_sources: int = 1                  # MUSIC signal-subspace dimension
    n_snapshots: int = 128              # coherent integration depth
    # Forward-backward averaging is only valid for centro-symmetric arrays
    # (e.g. ULAs). On a UCA the index reversal is a mirror reflection, so
    # pyArgus' forward_backward_avg folds the spectrum about the mirror
    # axis and biases the bearing. Left off by default; proper UCA
    # decorrelation needs a phase-mode/beamspace transform (future work).
    fb_averaging: bool = False
    scan_resolution_deg: float = 1.0    # pseudospectrum angular grid
    calib_phase_std_deg: float = 8.0    # residual per-channel phase miscalibration
                                        # (sets the calibration-limited bearing
                                        #  floor ~2-3 deg, matching the docs
                                        #  clean-LOS envelope)
    n_scatter: int = 3                  # specular multipath components
    noise_floor_dbm: float = -110.0     # thermal floor; SNR = rx_power - this

    def scan_grid(self):
        import numpy as np
        step = max(self.scan_resolution_deg, 1e-3)
        return np.arange(0.0, 360.0, step)
