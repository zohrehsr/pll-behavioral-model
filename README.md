# PLL Behavioral Model

[![CI](https://github.com/zohrehsr/pll-behavioral-model/actions/workflows/ci.yml/badge.svg)](https://github.com/zohrehsr/pll-behavioral-model/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

A Python library for **behavioral simulation and analysis of Phase-Locked Loops (PLL)**.  
Models all building blocks — phase detector, loop filter, VCO — and simulates the **complete lock acquisition transient** with Bode analysis and phase noise estimation.

> Part of a portfolio in **analog IC design** and **ML for analog circuits**.  
> Related: [analog-circuit-simulator](https://github.com/zohrehsr/analog-circuit-simulator) | 🔜 VCO-based ADC Simulator

---

## ✨ Features

| Feature | Description |
|---|---|
| 📡 **Phase detectors** | XOR, analog multiplier, charge-pump PFD |
| 🔁 **Loop filters** | Passive lead-lag RC, active PI (type-2 integrator) |
| 🎚️ **VCO model** | Linear tuning, range clamping, phase noise (Leeson model) |
| ⏱️ **Lock simulation** | Phase-domain time-domain simulation with lock detection |
| 📊 **Bode analysis** | Open-loop, closed-loop, and error transfer functions |
| 📐 **Stability metrics** | Phase margin, gain margin, natural frequency, damping ratio |
| 🔉 **Phase noise** | Reference and VCO noise shaping through PLL |
| 🖥️ **CLI Tool** | `pll-sim simulate` and `pll-sim analyze` with CSV export |
| 📈 **Plotting** | Lock acquisition, Bode, phase noise, parameter sweep |

---

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/zohrehsr/pll-behavioral-model.git
cd pll-behavioral-model
pip install -e ".[dev]"
```

### Basic Example

```python
from pll_model import PLL, PLLConfig

# Configure a 1 GHz integer-N PLL
cfg = PLLConfig(
    f_ref  = 10e6,    # 10 MHz reference oscillator
    N      = 100,     # Divide by 100 → f_out = 1 GHz
    Kd     = 1e-3,    # Phase detector gain [A/rad]
    Kvco   = 200e6,   # VCO sensitivity [Hz/V]
    f_center = 1e9,   # VCO center frequency
    R1 = 10e3,        # Loop filter R1 = 10 kΩ
    C1 = 10e-9,       # Loop filter C1 = 10 nF
    C2 = 1e-9,        # Loop filter C2 = 1 nF (zero)
)

print(cfg)
# PLLConfig(f_ref=10.000 MHz, N=100, f_target=1.0000 GHz,
#           ωn=1.78 krad/s, ζ=0.874, BW≈500.00 kHz)

# Run time-domain simulation
pll = PLL(cfg)
result = pll.simulate(t_end=50e-6, num_points=10_000)

print(f"Lock time: {result.lock_time * 1e6:.2f} µs")  # → ~15 µs
print(f"Locked:    {result.is_locked()}")               # → True
```

---

## 📐 PLL Architecture

```
φ_ref ──► [Phase Detector] ──► [Loop Filter F(s)] ──► [VCO] ──► φ_out
               ▲                                              │
               └──────────── [÷N Divider] ◄──────────────────┘
```

### Transfer Functions

**Open-loop** (charge-pump PLL with passive lead-lag filter):

$$G(s) = \frac{K_d \cdot K_{VCO} \cdot F(s)}{s \cdot N}, \quad F(s) = \frac{1 + s\tau_2}{1 + s(\tau_1 + \tau_2)}$$

**Closed-loop** (phase-to-phase):

$$H(s) = \frac{G(s)}{1 + G(s)}$$

**Loop parameters**:

$$\omega_n = \sqrt{\frac{K_d K_{VCO}}{N \tau_1}}, \quad \zeta = \frac{\omega_n}{2}\left(\tau_2 + \frac{N}{K_d K_{VCO}}\right)$$

---

## 📊 Analysis Examples

### Stability Analysis

```python
from pll_model.analysis import compute_stability_metrics, analyze_open_loop_bode

metrics = compute_stability_metrics(cfg)
print(f"Phase margin : {metrics.phase_margin_deg:.1f}°")
print(f"Gain margin  : {metrics.gain_margin_db:.1f} dB")
print(f"Stable       : {metrics.is_stable}")

bode = analyze_open_loop_bode(cfg)
```

### Phase Noise

```python
from pll_model.analysis import compute_phase_noise_spectrum

pn = compute_phase_noise_spectrum(
    cfg,
    vco_phase_noise_dbc=-120.0,  # VCO: -120 dBc/Hz @ 1 MHz
    ref_phase_noise_dbc=-155.0,  # Reference: -155 dBc/Hz @ 1 MHz
)
# pn["pn_total"] — total output phase noise [dBc/Hz]
```

---

## 🖥️ Command-Line Interface (CLI)

The library provides `pll-sim` for rapid terminal simulations and CSV exports:

```bash
# Time-domain lock acquisition simulation
pll-sim simulate --f-ref 10e6 -N 100 --t-end 50e-6 --export sim_data.csv --save-plot lock_plot.png

# Frequency-domain Bode stability and phase margin analysis
pll-sim analyze --f-ref 10e6 -N 100 --export bode_data.csv --save-plot bode_plot.png
```

---

## 🏛️ Architecture & Design Decisions

* **Phase-Domain Behavioral Simulation:** Rather than resolving gigahertz RF voltage waveforms with sub-picosecond SPICE time steps, this simulator runs in the **instantaneous phase domain** ($\phi_{\text{ref}}, \phi_{\text{vco}}$). This reduces simulation times from minutes down to milliseconds while accurately capturing non-linear lock acquisition and cycle slipping.
* **Bilinear Transform for Loop Filters:** Continuous loop filter transfer functions $F(s)$ are mapped to discrete IIR states using bilinear $z$-transforms, enabling exact single-sample recursive updates (`scipy.signal.lfilter`) inside the feedback loop.
* **Phase Noise Shaping:** Implements Leeson's phase noise model for free-running VCOs and filters it through high-pass error transfer functions $H_e(s)$ and low-pass closed-loop transfer functions $H(s)$ to predict locked output spectral purity.
* **Modern Packaging (`src-layout`):** Uses an isolated `src/` hierarchy to prevent local path shadowing during test runs.

---

## 🧩 Module Overview

| Module | Contents |
|---|---|
| `phase_detector.py` | `XorPD`, `MultiplierPD`, `ChargePumpPD` |
| `loop_filter.py` | `PassiveRCFilter` (lead-lag), `ActivePIFilter` (PI type-2) |
| `vco.py` | `VCO` with Kvco, range clamping, phase noise |
| `pll.py` | `PLL`, `PLLConfig`, `SimulationResult` |
| `analysis.py` | Bode, stability, phase noise transfer functions |
| `plotting.py` | Lock acquisition, Bode, phase noise, comparison plots |
| `cli.py` | `pll-sim` terminal executable interface |

---

## 📂 Project Structure

```
pll-behavioral-model/
├── src/pll_model/
│   ├── __init__.py
│   ├── phase_detector.py   # XOR / multiplier / charge-pump PD
│   ├── loop_filter.py      # Passive RC & Active PI filters
│   ├── vco.py              # VCO behavioral model
│   ├── pll.py              # Top-level PLL + PLLConfig
│   ├── analysis.py         # Bode, stability, phase noise
│   ├── plotting.py         # Visualization
│   └── cli.py              # Command-line interface
├── tests/
│   ├── test_phase_detector.py
│   ├── test_vco_and_filters.py
│   ├── test_pll.py
│   └── test_cli.py
├── examples/
│   └── basic_pll_lockup.py
├── pyproject.toml
└── README.md
```

---

## 🧪 Running Tests

```bash
pytest -v                               # run all 84 unit tests
pytest --cov=pll_model --cov-report=term-missing  # coverage report
```

Expected output:
```
collected 84 items
tests/test_cli.py              ...                           [  3%]
tests/test_phase_detector.py   .........................     [ 33%]
tests/test_pll.py              .........................     [ 63%]
tests/test_vco_and_filters.py  ............................. [100%]

84 passed in 3.17s (100% passing)
```

---

## 🔭 Roadmap

```
analog-circuit-simulator  ✅  (RC/RL/RLC, Bode, step response)
pll-behavioral-model      ✅  (this project)
signal-processing-toolkit 🔜  (FFT, SNR, SFDR, ENOB)
vco-based-adc-simulator   🔜  (VCO-ADC open-loop + closed-loop)
adc-calibration-classical 🔜  (LMS, polynomial calibration)
vco-adc-ml-calibration    🔜  (ML-based calibration — post publication)
```

---

## 📄 License

MIT — see [LICENSE](LICENSE).

---

## 👩‍💻 Author

**Zohreh Sedighrad** — M.Sc. Integrated Circuits | VCO-based ADC & ML for Analog Circuits

> *This project demonstrates PLL expertise directly related to my M.Sc. thesis on VCO-based ADC calibration using PLL feedback.*
