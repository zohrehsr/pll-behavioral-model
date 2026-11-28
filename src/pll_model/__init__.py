"""PLL Behavioral Model — Public API.

A Python library for behavioral simulation and analysis of
Phase-Locked Loops (PLL).

Modules
-------
phase_detector : Phase detector models (XOR, multiplier, charge pump)
loop_filter    : Loop filter models (passive RC, active PI)
vco            : VCO behavioral model with Kvco and phase noise
divider        : Integer-N and fractional-N frequency dividers
pll            : Top-level PLL system integrating all blocks
analysis       : Open/closed-loop transfer functions, Bode, stability
plotting       : Visualization utilities

Typical usage
-------------
>>> from pll_model import PLL, PLLConfig
>>> cfg = PLLConfig(f_ref=10e6, N=100, Kd=1e-3, Kvco=200e6, f_center=1e9)
>>> pll = PLL(cfg)
>>> result = pll.simulate(t_end=20e-6)

"""

__version__ = "0.1.0"

from .loop_filter import ActivePIFilter, PassiveRCFilter
from .phase_detector import ChargePumpPD, MultiplierPD, XorPD
from .pll import PLL, PLLConfig, SimulationResult
from .vco import VCO

__all__ = [
    "__version__",
    # Phase detectors
    "XorPD",
    "MultiplierPD",
    "ChargePumpPD",
    # Loop filters
    "PassiveRCFilter",
    "ActivePIFilter",
    # VCO
    "VCO",
    # Top-level
    "PLL",
    "PLLConfig",
    "SimulationResult",
]
