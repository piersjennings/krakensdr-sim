# krakensdr-sim

A signal-level **direction-finding simulator for the [KrakenSDR](https://www.krakenrf.com/)** —
a 5-channel coherent SDR. Instead of modelling bearing *error* with a
formula, it runs the same DSP chain the real device runs and lets the error
**emerge** from the physics:

```
coherent IQ  ->  spatial covariance R = X Xᴴ / N  ->  (FB averaging)
             ->  MUSIC / Bartlett / Capon / MEM    ->  peak search  ->  bearing
```

The direction-of-arrival estimators come from
[pyArgus](https://github.com/petotamas/pyArgus) — the library the real
KrakenSDR DoA DSP is built on — so where pyArgus runs you are running the
same algorithms the hardware does. A vectorised NumPy fallback is selected
automatically when pyArgus is unavailable or incompatible, and is
cross-validated against pyArgus (identical peak, matching spectrum).

## Why

A real array has no "error parameter". Its bearing accuracy is set by SNR,
array geometry, calibration, and multipath. This package models all of
those so you can study realistic behaviour — including the effects a simple
additive-noise model misses:

- **SNR dependence** of bearing accuracy (emerges from the noise on the IQ).
- **Multipath / NLOS bias** — feed MUSIC a direct ray plus coherent
  reflections (driven by a Rician K-factor) and the bearing is pulled off
  truth, just like in the field.
- **Co-channel capture** — when several emitters share a channel the array
  forms one covariance over all of them, so the reported bearing is pulled
  between them (power-weighted), not a clean bearing per emitter.
- **Calibration floor** — a residual per-element phase error sets a
  bearing-accuracy floor independent of SNR.

## Install

```bash
pip install numpy pyargus       # core
pip install matplotlib          # optional, for the live explorer
```

Then add this repo to your path or `pip install -e .`.

## Quick start

```python
import numpy as np
from krakensdr_sim import simulate_bearing, DspConfig

cfg = DspConfig()                     # stock 5-element KrakenSDR, MUSIC
rng = np.random.RandomState(0)
res = simulate_bearing(
    true_bearing_deg=137.0,
    snr_db=20.0,
    k_linear=6.0,                     # propagation K-factor (clutter)
    radius_m=1.595,                   # array radius (VHF Kraken aperture)
    freq_mhz=70.0,
    rng=rng,
    config=cfg,
)
print(res.estimated_bearing_deg, res.error_deg)
```

Co-channel blend:

```python
from krakensdr_sim import simulate_blended_bearing, EmitterChannel

emitters = [
    EmitterChannel(true_bearing_deg=80.0,  rx_power_dbm=-60.0, k_linear=12.0),
    EmitterChannel(true_bearing_deg=120.0, rx_power_dbm=-66.0, k_linear=12.0),
]
bearing, conf = simulate_blended_bearing(emitters, radius_m=1.595,
                                         freq_mhz=70.0, rng=np.random.RandomState(0))
```

## Live explorer

```bash
python -m krakensdr_sim.explorer
```

Sliders for true bearing, SNR, K-factor and snapshot count; a radio button
to switch algorithm (MUSIC / Bartlett / Capon / MEM); toggles for
LOS-blocked and forward-backward averaging; and a "reroll noise" button —
so you can watch the pseudospectrum and the estimated bearing respond in
real time. See `examples/` for headless usage.

## Configuration

`DspConfig` mirrors the device's tunable settings: number of elements,
algorithm, signal-subspace dimension, snapshot count, calibration phase
error, scatter count, and the noise floor. See `krakensdr_sim/config.py`.

## Notes

- Forward-backward averaging is **off by default**: it is only valid for
  centro-symmetric arrays (e.g. ULAs). On a uniform circular array the index
  reversal is a mirror reflection that biases the bearing. Proper UCA
  decorrelation needs a phase-mode / beamspace transform.
- The multipath model is statistical (a Rician K-factor drives the number,
  angles and power of scattered arrivals). It is not a geometric ray tracer.

## Licence

Apache-2.0 — see [LICENSE](LICENSE).

pyArgus is by Tamás Pető and is licensed separately (GPLv3); it is an
optional runtime dependency, not bundled here.
