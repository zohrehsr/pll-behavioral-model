# PLL Behavioral Model

[![CI](https://github.com/Zohrehsr/pll-behavioral-model/actions/workflows/ci.yml/badge.svg)](https://github.com/Zohrehsr/pll-behavioral-model/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

A Python library for **behavioral modeling, transient simulation, and stability analysis of Phase-Locked Loops (PLLs)**.

Designed for integrated circuit (IC) designers and mixed-signal researchers, this tool simulates closed-loop lock acquisition in the phase domain, evaluates open/closed-loop frequency responses, models Leeson phase noise shaping, and incorporates physical non-idealities such as phase detector dead zones and charge-pump current mismatch.

---

## Features

* **Phase Detectors:** Behavioral implementations of XOR gates, analog four-quadrant multipliers, and Charge-Pump Phase-Frequency Detectors (PFD/CP) with configurable dead-zone thresholds and UP/DOWN branch mismatch.
* **Loop Filter Synthesis:** Passive second-order lead-lag RC networks and active PI (Type-2) filters with automated bilinear discrete mapping ($z$-transform).
* **VCO Behavioral Modeling:** Linear voltage-to-frequency tuning, hard clipping limits, and phase integration via trapezoidal accumulation.
* **Transient Lock Acquisition:** Fast sample-by-sample phase-domain solver with automated lock-time detection and frequency settling criteria.
* **Frequency-Domain Stability:** Open-loop, closed-loop, and error transfer functions with phase margin ($\text{PM}$), gain crossover, and damping factor ($\zeta$) computation.
* **Phase Noise Decomposition:** Reference noise low-pass filtering and VCO phase noise high-pass shaping using classical linear loop theory.
* **CLI & Post-Processing:** Terminal executable `pll-sim` with direct CSV export for lab and MATLAB data exchange.

---

## Quick Start

### Installation

```bash
git clone https://github.com/Zohrehsr/pll-behavioral-model.git
cd pll-behavioral-model
pip install -e ".[dev]"
```

### Basic Simulation Example

```python
from pll_model import PLL, PLLConfig

# 1 GHz integer-N charge-pump PLL
cfg = PLLConfig(
    f_ref=10e6,         # 10 MHz reference clock
    N=100,              # Divider ratio (f_out = 1.0 GHz)
    Kd=1e-3,            # Charge pump gain I_cp / (2*pi) [A/rad]
    Kvco=200e6,         # VCO tuning sensitivity [Hz/V]
    f_center=1e9,       # VCO nominal center frequency [Hz]
    R1=10e3,            # Loop filter resistor R1 = 10 kOhm
    C1=10e-9,           # Primary integrating capacitor C1 = 10 nF
    C2=1e-9,            # Secondary ripple-suppression capacitor C2 = 1 nF
)

print(cfg)
# PLLConfig(f_ref=10.000 MHz, N=100, f_target=1.0000 GHz, ωn=11.21 krad/s, ζ=0.502, BW≈3.25 kHz)

# Run closed-loop transient simulation
pll = PLL(cfg)
result = pll.simulate(t_end=50e-6, num_points=10_000)

print(f"Lock status: {result.is_locked()}")
print(f"Lock acquisition time: {result.lock_time * 1e6:.2f} µs")
print(f"Steady-state frequency error: {result.steady_state_freq_error_hz:.2f} Hz")
```

---

## PLL Architecture & Loop Dynamics

```
              ┌─────────────────────────────────────────────────────────────┐
              │                                                             │
φ_ref(t) ───►(+)──►[ Phase Detector ]──►[ Loop Filter F(s) ]──►[ VCO ]───► φ_vco(t)
              ▲          (Kd)                     (Z_LF)       (Kvco/s)     │
              │                                                             │
              └───────────────[ ÷N Frequency Divider ]──────────────────────┘
```

### Mathematical Formulation

1. **Open-Loop Transfer Function:**
   For a charge-pump PLL driving a second-order passive loop filter ($R_1, C_1, C_2$):
   $$G(s) = \frac{K_d \cdot K_{\text{VCO}} \cdot F(s)}{s \cdot N}$$
   where the loop filter impedance is:
   $$F(s) = \frac{1 + s R_1 C_1}{s (C_1 + C_2) \left( 1 + s R_1 \frac{C_1 C_2}{C_1 + C_2} \right)} \approx \frac{1 + s \tau_2}{s (C_1 + C_2) (1 + s \tau_1)}$$

2. **Loop Filter Pole-Zero Strategy:**
   * **Integrator Pole ($s=0$):** Provided by $C_1$ to ensure zero steady-state phase error for frequency steps.
   * **Stabilizing Zero ($\omega_z = 1 / (R_1 C_1)$):** Introduces phase lead around the gain crossover frequency to establish an adequate phase margin ($\text{PM} > 45^\circ$).
   * **Secondary Pole ($\omega_{p2} \approx 1 / (R_1 C_2)$):** Located at least $5\times$ above the loop bandwidth to absorb discrete charge-pump current pulses and suppress reference spur feedthrough without degrading loop stability.

3. **Closed-Loop Transfer Function:**
   $$H(s) = \frac{\Phi_{\text{out}}(s)}{\Phi_{\text{ref}}(s)} = \frac{G(s)}{1 + G(s)}$$

---

## Physical Non-Idealities

Real silicon implementations deviate from textbook models. This package models key physical imperfections:

* **PFD Dead Zone (`dead_zone_rad`):** Finite gate propagation delays in the PFD reset path can cause tiny phase errors to slip through without triggering charge-pump current pulses. This effect can be configured to observe elevated close-in phase jitter.
* **Charge-Pump Mismatch (`current_mismatch`):** Imbalances between $I_{\text{UP}}$ and $I_{\text{DOWN}}$ current mirrors (due to channel-length modulation and threshold voltage variations) cause systematic control voltage ripple and periodic phase modulation.

```python
from pll_model.phase_detector import ChargePumpPD

# Instantiate PFD with 0.02 rad dead-zone and 3% UP/DOWN current mismatch
pfd_realistic = ChargePumpPD(
    charge_pump_current=150e-6,
    dead_zone_rad=0.02,
    current_mismatch=0.03,
)
```

---

## Command-Line Interface (CLI)

The package installs the `pll-sim` command for fast terminal-driven parameter sweeps:

```bash
# Transient lock acquisition simulation with CSV export
pll-sim simulate --f-ref 10e6 -N 100 --t-end 50e-6 --export sim_results.csv --save-plot lockup.png

# Open-loop and closed-loop Bode stability analysis
pll-sim analyze --f-ref 10e6 -N 100 --fmin 100 --fmax 50e6 --export bode_results.csv
```

---

## Module Overview

| Module | Core Responsibility |
|---|---|
| `phase_detector.py` | Implementation of `XorPD`, `MultiplierPD`, and `ChargePumpPD` (with non-idealities) |
| `loop_filter.py` | Transfer functions and state-space mappings for `PassiveRCFilter` and `ActivePIFilter` |
| `vco.py` | `VCO` behavioral block with linear tuning, saturation, and Leeson phase noise |
| `pll.py` | Top-level `PLL` integrating all blocks into a discrete-time phase-domain solver |
| `analysis.py` | Analytical Bode, stability margins, and noise shaping transfer functions |
| `plotting.py` | Publication-ready visualizers for transient, Bode, and phase noise data |
| `cli.py` | Console entry point `pll-sim` |

---

## Test Suite & Verification

The library is verified with an automated suite of 87 unit tests covering analytical transfer functions, conservation of phase, stability boundaries, and numerical tolerances:

```bash
pytest -v
pytest --cov=pll_model --cov-report=term-missing
```

Expected output:
```
collected 87 items
tests/test_cli.py              ...                           [  3%]
tests/test_phase_detector.py   ............................  [ 35%]
tests/test_pll.py              .........................     [ 64%]
tests/test_vco_and_filters.py  ............................. [100%]

87 passed in 3.10s (100% passing)
```

---

## References

1. **Behzad Razavi**, *Design of Integrated Circuits for Optical Communications*, McGraw-Hill, 2012.
2. **Behzad Razavi**, *RF Microelectronics* (2nd Edition), Prentice Hall, 2011.
3. **Floyd M. Gardner**, *Phaselock Techniques* (3rd Edition), John Wiley & Sons, 2005.
4. **Dean Banerjee**, *PLL Performance, Simulation, and Design* (5th Edition), National Semiconductor / Texas Instruments, 2006.

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## Author

**Zohreh Sedighrad** — M.Sc. in Integrated Circuits (Electronic Engineering)  
Research Focus: Analog/Mixed-Signal Behavioral Modeling & VCO-based ADC Calibration
