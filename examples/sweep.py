"""Sweep bearing error vs SNR and multipath, to see the physics emerge.

    python examples/sweep.py

Shows that clean line-of-sight is calibration-limited (roughly SNR-flat
until near the detection floor), while lower K (clutter / NLOS) introduces
a growing, un-averageable bias.
"""
import numpy as np

from krakensdr_sim import simulate_bearing, DspConfig

VHF_RADIUS_M = 1.595   # KrakenSDR VHF array aperture
FREQ_MHZ = 70.0


def rms(xs):
    return float(np.sqrt(np.mean(np.square(xs))))


def main():
    cfg = DspConfig()
    print(f"{'condition':22s} {'SNR':>5s} {'K':>5s}  {'bias':>7s} {'std':>6s} {'rms':>6s}")
    print("-" * 56)
    cases = [
        ("clean LOS, hot", 30, 12.0),
        ("clean LOS, weak", 6, 12.0),
        ("one obstacle", 30, 6.0),
        ("heavy clutter", 30, 2.0),
        ("NLOS blocked", 30, 0.5),
    ]
    for label, snr, k in cases:
        errs = []
        for t in range(300):
            rng = np.random.RandomState(1000 + t)
            true_b = (t * 1.21) % 360
            res = simulate_bearing(true_b, snr, k, VHF_RADIUS_M, FREQ_MHZ,
                                   rng, cfg, los_blocked=(k <= 0.5))
            errs.append(res.error_deg)
        e = np.array(errs)
        print(f"{label:22s} {snr:>5d} {k:>5.1f}  {e.mean():+7.2f} {e.std():6.2f} {rms(e):6.2f}")


if __name__ == "__main__":
    main()
