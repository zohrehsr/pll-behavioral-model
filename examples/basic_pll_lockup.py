"""Example: Basic PLL Lock Acquisition
======================================

Demonstrates complete simulation of a 1 GHz integer-N charge-pump PLL:
  - Configuration with PLLConfig
  - Lock acquisition from zero offset
  - Lock acquisition from a 20 MHz frequency offset (pull-in)
  - Bode plot analysis (open-loop + closed-loop)
  - Phase noise spectrum estimation
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pll_model import PLL, PLLConfig
from pll_model.analysis import (
    analyze_closed_loop_bode,
    analyze_open_loop_bode,
    compute_phase_noise_spectrum,
    compute_stability_metrics,
)
from pll_model.plotting import (
    plot_bandwidth_comparison,
    plot_lock_acquisition,
    plot_phase_noise,
    plot_pll_bode,
)

OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


def main() -> None:
    print("=" * 65)
    print("  Integer-N Charge-Pump PLL Behavioral Simulation")
    print("=" * 65)

    # -----------------------------------------------------------------------
    # 1. Configure the PLL
    # -----------------------------------------------------------------------
    cfg = PLLConfig(
        f_ref=10e6,          # 10 MHz reference
        N=100,               # Divide ratio → f_target = 1 GHz
        Kd=1e-3,             # Charge-pump: Icp/(2π) ≈ 159 µA
        Kvco=200e6,          # VCO gain: 200 MHz/V
        f_center=1e9,        # VCO center = target (no initial offset)
        R1=10e3,             # 10 kΩ
        C1=10e-9,            # 10 nF
        C2=1e-9,             # 1 nF (lead compensation)
        lock_threshold_hz=10e3,
    )

    print(f"\n{cfg}")
    print(f"\n  VCO target frequency : {cfg.f_vco_target / 1e9:.4f} GHz")
    print(f"  Natural frequency    : {cfg.natural_frequency / (2e3 * np.pi):.2f} kHz")
    print(f"  Damping ratio ζ      : {cfg.damping_ratio:.4f}")
    print(f"  Loop bandwidth       : {cfg.bandwidth_hz / 1e3:.2f} kHz")

    # -----------------------------------------------------------------------
    # 2. Simulate lock acquisition (no initial offset)
    # -----------------------------------------------------------------------
    print("\n--- Simulation 1: Lock acquisition (no initial offset) ---")
    pll = PLL(cfg)
    result = pll.simulate(t_end=50e-6, num_points=10_000)

    if result.is_locked():
        print(f"  ✓ Lock achieved at t = {result.lock_time * 1e6:.2f} µs")
    else:
        print("  ✗ Lock NOT achieved within simulation window")

    print(f"  Steady-state Δf = {result.steady_state_freq_error_hz:.2f} Hz")
    print(f"  Steady-state Δφ = {result.steady_state_phase_error_rad:.4f} rad")

    lock_path = str(OUTPUT_DIR / "pll_lock_acquisition.png")
    plot_lock_acquisition(result, save_path=lock_path, show=False)
    print(f"  Plot saved → {lock_path}")

    # -----------------------------------------------------------------------
    # 3. Simulate pull-in from 20 MHz offset
    # -----------------------------------------------------------------------
    print("\n--- Simulation 2: Pull-in from +20 MHz initial offset ---")
    cfg_offset = PLLConfig(
        f_ref=10e6, N=100, Kd=1e-3, Kvco=200e6,
        f_center=980e6,       # center is 20 MHz below target
        R1=10e3, C1=10e-9, C2=1e-9,
        lock_threshold_hz=10e3,
    )
    pll2 = PLL(cfg_offset)
    result2 = pll2.simulate(t_end=100e-6, num_points=20_000,
                             initial_freq_offset_hz=0.0)

    if result2.is_locked():
        print(f"  ✓ Lock achieved at t = {result2.lock_time * 1e6:.2f} µs")
    else:
        print("  ✗ Lock NOT achieved (may need longer simulation)")

    pullin_path = str(OUTPUT_DIR / "pll_pullin.png")
    plot_lock_acquisition(result2, save_path=pullin_path, show=False)
    print(f"  Plot saved → {pullin_path}")

    # -----------------------------------------------------------------------
    # 4. Stability analysis
    # -----------------------------------------------------------------------
    print("\n--- Stability Analysis ---")
    metrics = compute_stability_metrics(cfg)
    print(f"  Gain crossover freq  : {metrics.gain_crossover_hz / 1e3:.2f} kHz")
    print(f"  Phase margin         : {metrics.phase_margin_deg:.2f}°")
    print(f"  Gain margin          : {metrics.gain_margin_db:.2f} dB")
    print(f"  Loop is stable       : {metrics.is_stable}")

    # Bode plots
    ol_bode = analyze_open_loop_bode(cfg, freq_start=1e3, freq_stop=50e6)
    cl_bode = analyze_closed_loop_bode(cfg, freq_start=1e3, freq_stop=50e6)
    bode_path = str(OUTPUT_DIR / "pll_bode.png")
    plot_pll_bode(ol_bode, cl_bode, stability=metrics,
                  title="PLL Bode Analysis (f_ref=10 MHz, N=100)",
                  save_path=bode_path, show=False)
    print(f"  Bode plot saved → {bode_path}")

    # -----------------------------------------------------------------------
    # 5. Phase noise analysis
    # -----------------------------------------------------------------------
    print("\n--- Phase Noise Analysis ---")
    pn_data = compute_phase_noise_spectrum(
        cfg,
        vco_phase_noise_dbc=-120.0,   # VCO PN @ 1 MHz offset: -120 dBc/Hz
        ref_phase_noise_dbc=-155.0,   # Reference PN @ 1 MHz: -155 dBc/Hz
    )
    pn_path = str(OUTPUT_DIR / "pll_phase_noise.png")
    plot_phase_noise(pn_data, title="PLL Output Phase Noise Spectrum",
                     save_path=pn_path, show=False)
    print(f"  Phase noise plot saved → {pn_path}")
    # Find PN at 1 MHz offset
    idx_1mhz = np.searchsorted(pn_data["freqs"], 1e6)
    print(f"  Output PN @ 1 MHz   : {pn_data['pn_total'][idx_1mhz]:.1f} dBc/Hz")

    # -----------------------------------------------------------------------
    # 6. Bandwidth comparison sweep
    # -----------------------------------------------------------------------
    print("\n--- Loop Bandwidth Sweep ---")
    comparison = []
    for c1_val, label in [
        (100e-9, "BW ≈ narrow (C1=100nF)"),
        (10e-9,  "BW ≈ medium (C1=10nF)"),
        (1e-9,   "BW ≈ wide (C1=1nF)"),
    ]:
        cfg_bw = PLLConfig(
            f_ref=10e6, N=100, Kd=1e-3, Kvco=200e6,
            f_center=980e6, R1=10e3, C1=c1_val, C2=c1_val / 10,
            lock_threshold_hz=10e3,
        )
        pll_bw = PLL(cfg_bw)
        res_bw = pll_bw.simulate(t_end=200e-6, num_points=20_000)
        lock_str = f"{res_bw.lock_time * 1e6:.1f} µs" if res_bw.is_locked() else "—"
        print(f"  {label}: BW={cfg_bw.bandwidth_hz/1e3:.1f} kHz, lock={lock_str}")
        comparison.append({"result": res_bw, "label": f"{label} (BW={cfg_bw.bandwidth_hz/1e3:.1f} kHz)"})

    cmp_path = str(OUTPUT_DIR / "pll_bw_comparison.png")
    plot_bandwidth_comparison(comparison, title="PLL Lock Speed vs. Loop Bandwidth",
                               save_path=cmp_path, show=False)
    print(f"\n  Comparison plot saved → {cmp_path}")
    print("\nDone! ✓")


if __name__ == "__main__":
    main()
