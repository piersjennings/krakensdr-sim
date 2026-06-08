"""Launch the interactive DF explorer.

    python examples/explore.py

Sliders for true bearing, SNR, K-factor and snapshot count; switch the
algorithm live; toggle LOS-blocked and FB averaging; reroll the noise.
Requires matplotlib (`pip install matplotlib`).
"""
from krakensdr_sim.explorer import launch

if __name__ == "__main__":
    launch()
