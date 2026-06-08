"""Live KrakenSDR DF explorer.

Run interactively to see, in real time, how the estimated bearing and the
DOA pseudospectrum respond to SNR, multipath (K-factor), the chosen
algorithm, snapshot count, and calibration error — i.e. play with the
same knobs a real operator has and watch the consequences.

    python -m krakensdr_sim.explorer

Headless use (for tests/docs) — render one configuration to a PNG:

    from krakensdr_sim.explorer import save_figure
    save_figure("doa.png", true_bearing=90, snr_db=10, k_linear=2.0)
"""
from __future__ import annotations

import numpy as np

from .config import DspConfig
from .engine import simulate_bearing
from .estimators import ALGORITHMS

# A representative VHF Kraken array radius (array_aperture_m) and frequency.
DEFAULT_RADIUS_M = 1.5949702656600748
DEFAULT_FREQ_MHZ = 70.0


def _compute(true_bearing, snr_db, k_linear, cfg, los_blocked, seed=0):
    rng = np.random.RandomState(seed)
    return simulate_bearing(
        true_bearing, snr_db, k_linear,
        DEFAULT_RADIUS_M, DEFAULT_FREQ_MHZ, rng, cfg,
        los_blocked=los_blocked,
    )


def _draw(ax, res, cfg):
    ax.clear()
    spec_db = 10.0 * np.log10(res.spectrum / res.spectrum.max() + 1e-9)
    ax.plot(res.thetas_deg, spec_db, lw=1.4, color="tab:blue",
            label=f"{cfg.algorithm} pseudospectrum")
    ax.axvline(res.true_bearing_deg, color="tab:green", ls="--", lw=1.5,
               label=f"true {res.true_bearing_deg:.0f}°")
    ax.axvline(res.estimated_bearing_deg, color="tab:red", ls="-", lw=1.5,
               label=f"est {res.estimated_bearing_deg:.0f}°")
    ax.set_xlim(0, 360)
    ax.set_ylim(-40, 2)
    ax.set_xlabel("bearing (deg)")
    ax.set_ylabel("normalised power (dB)")
    ax.set_title(
        f"err={res.error_deg:+.1f}°   conf={res.confidence:.0f}   "
        f"SNR={res.snr_db:.0f}dB   K={res.k_linear:.1f}   "
        f"snap={cfg.n_snapshots}   calib={cfg.calib_phase_std_deg:.0f}°"
    )
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)


def save_figure(path, true_bearing=90.0, snr_db=10.0, k_linear=2.0,
                los_blocked=False, config=None, seed=0):
    """Render one DOA configuration to an image file (headless)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = config or DspConfig()
    res = _compute(true_bearing, snr_db, k_linear, cfg, los_blocked, seed)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    _draw(ax, res, cfg)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return res


def launch():
    """Open the interactive explorer window."""
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider, RadioButtons, CheckButtons, Button

    state = {
        "true": 90.0, "snr": 10.0, "k": 6.0,
        "los_blocked": False, "seed": 0,
        "cfg": DspConfig(),
    }

    fig, ax = plt.subplots(figsize=(10, 6))
    plt.subplots_adjust(left=0.30, bottom=0.30)

    def recompute():
        res = _compute(state["true"], state["snr"], state["k"],
                       state["cfg"], state["los_blocked"], state["seed"])
        _draw(ax, res, state["cfg"])
        fig.canvas.draw_idle()

    # --- sliders ---
    ax_true = plt.axes([0.30, 0.20, 0.60, 0.03])
    ax_snr = plt.axes([0.30, 0.15, 0.60, 0.03])
    ax_k = plt.axes([0.30, 0.10, 0.60, 0.03])
    ax_snap = plt.axes([0.30, 0.05, 0.60, 0.03])
    s_true = Slider(ax_true, "true bearing", 0, 359, valinit=state["true"])
    s_snr = Slider(ax_snr, "SNR (dB)", -10, 40, valinit=state["snr"])
    s_k = Slider(ax_k, "K-factor", 0.1, 15, valinit=state["k"])
    s_snap = Slider(ax_snap, "snapshots", 16, 512, valinit=state["cfg"].n_snapshots,
                    valstep=16)

    def on_true(v): state["true"] = v; recompute()
    def on_snr(v): state["snr"] = v; recompute()
    def on_k(v): state["k"] = v; recompute()
    def on_snap(v):
        state["cfg"].n_snapshots = int(v); recompute()
    s_true.on_changed(on_true)
    s_snr.on_changed(on_snr)
    s_k.on_changed(on_k)
    s_snap.on_changed(on_snap)

    # --- algorithm radio ---
    ax_algo = plt.axes([0.02, 0.55, 0.22, 0.25])
    r_algo = RadioButtons(ax_algo, ALGORITHMS, active=ALGORITHMS.index("MUSIC"))
    ax_algo.set_title("algorithm", fontsize=9)

    def on_algo(label):
        state["cfg"].algorithm = label; recompute()
    r_algo.on_clicked(on_algo)

    # --- toggles ---
    ax_chk = plt.axes([0.02, 0.35, 0.22, 0.15])
    chk = CheckButtons(ax_chk, ["LOS blocked", "FB averaging"],
                       [state["los_blocked"], state["cfg"].fb_averaging])

    def on_chk(label):
        if label == "LOS blocked":
            state["los_blocked"] = not state["los_blocked"]
        elif label == "FB averaging":
            state["cfg"].fb_averaging = not state["cfg"].fb_averaging
        recompute()
    chk.on_clicked(on_chk)

    # --- reroll noise ---
    ax_btn = plt.axes([0.02, 0.25, 0.22, 0.05])
    b_roll = Button(ax_btn, "reroll noise")

    def on_roll(_):
        state["seed"] += 1; recompute()
    b_roll.on_clicked(on_roll)

    recompute()
    plt.show()


if __name__ == "__main__":
    launch()
