"""Publication-quality plotting utilities for PLL simulation results.

All functions return a :class:`matplotlib.figure.Figure` and accept an
optional ``save_path`` for saving to file and ``show`` flag for
interactive display.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

try:
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    matplotlib.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )
    _MPL_OK = True
except ImportError:
    _MPL_OK = False


def _check() -> None:
    if not _MPL_OK:
        raise ImportError("matplotlib is required: pip install matplotlib")


# ---------------------------------------------------------------------------
# Lock acquisition plot
# ---------------------------------------------------------------------------


def plot_lock_acquisition(
    result: "SimulationResult",  # noqa: F821  (avoid circular import)
    save_path: Optional[str] = None,
    show: bool = True,
) -> "Figure":
    """Plot the PLL lock acquisition transient.

    Shows four subplots:
    1. VCO frequency vs. time (with target line)
    2. Frequency error |Δf| vs. time
    3. Phase error vs. time
    4. Control voltage vs. time (with target line)

    Args:
        result: :class:`~pll_model.pll.SimulationResult` from PLL simulation.
        save_path: Optional file path to save the figure.
        show: If True, call plt.show().

    Returns:
        Matplotlib Figure instance.
    """
    _check()
    cfg = result.config
    t_us = result.time * 1e6  # convert to µs for display

    fig, axes = plt.subplots(4, 1, figsize=(12, 14), sharex=True)
    fig.suptitle(
        f"PLL Lock Acquisition  |  f_ref={cfg.f_ref / 1e6:.1f} MHz, N={cfg.N}, "
        f"f_target={cfg.f_vco_target / 1e9:.4f} GHz",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # --- 1. VCO Frequency ---
    ax = axes[0]
    ax.plot(t_us, result.f_vco / 1e9, color="#2563EB", linewidth=1.8, label="f_VCO")
    ax.axhline(
        cfg.f_vco_target / 1e9,
        color="#16A34A",
        linestyle="--",
        linewidth=1.2,
        label=f"Target = {cfg.f_vco_target / 1e9:.4f} GHz",
    )
    if result.lock_time is not None:
        ax.axvline(
            result.lock_time * 1e6,
            color="#DC2626",
            linestyle=":",
            linewidth=1.5,
            label=f"Lock @ {result.lock_time * 1e6:.2f} µs",
        )
    ax.set_ylabel("VCO Frequency (GHz)")
    ax.legend(loc="lower right")

    # --- 2. Frequency Error ---
    ax = axes[1]
    ax.semilogy(t_us, np.abs(result.freq_error) + 1, color="#7C3AED", linewidth=1.5)
    ax.axhline(
        cfg.lock_threshold_hz,
        color="#DC2626",
        linestyle="--",
        linewidth=1.0,
        label=f"Lock threshold = {cfg.lock_threshold_hz:.0f} Hz",
    )
    ax.set_ylabel("|Freq. Error| (Hz)")
    ax.legend()

    # --- 3. Phase Error ---
    ax = axes[2]
    ax.plot(t_us, result.phase_error, color="#EA580C", linewidth=1.5)
    ax.axhline(0, color="#6B7280", linewidth=0.8, alpha=0.5)
    ax.set_ylabel("Phase Error (rad)")

    # --- 4. Control Voltage ---
    ax = axes[3]
    ax.plot(t_us, result.v_ctrl, color="#0891B2", linewidth=1.8, label="V_ctrl")
    ax.axhline(
        cfg.v_ctrl_target,
        color="#16A34A",
        linestyle="--",
        linewidth=1.2,
        label=f"V_target = {cfg.v_ctrl_target:.3f} V",
    )
    ax.set_ylabel("Control Voltage (V)")
    ax.set_xlabel("Time (µs)")
    ax.legend()

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path)
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# Bode plots
# ---------------------------------------------------------------------------


def plot_pll_bode(
    open_loop: "BodePlotData",  # noqa: F821
    closed_loop: Optional["BodePlotData"] = None,
    stability: Optional["StabilityMetrics"] = None,
    title: str = "PLL Bode Plot",
    save_path: Optional[str] = None,
    show: bool = True,
) -> "Figure":
    """Plot open-loop (and optionally closed-loop) Bode diagrams.

    Args:
        open_loop: Open-loop Bode data from :func:`~pll_model.analysis.analyze_open_loop_bode`.
        closed_loop: Optional closed-loop Bode data to overlay.
        stability: Optional stability metrics to annotate phase margin.
        title: Figure title.
        save_path: Optional path to save the figure.
        show: If True, call plt.show().

    Returns:
        Matplotlib Figure instance.
    """
    _check()
    fig, (ax_mag, ax_phase) = plt.subplots(2, 1, figsize=(11, 9), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    # Magnitude
    ax_mag.semilogx(
        open_loop.frequencies / 1e6,
        open_loop.magnitude_db,
        color="#2563EB",
        linewidth=2.0,
        label="Open-loop |G(jf)|",
    )
    if closed_loop is not None:
        ax_mag.semilogx(
            closed_loop.frequencies / 1e6,
            closed_loop.magnitude_db,
            color="#16A34A",
            linewidth=2.0,
            linestyle="--",
            label="Closed-loop |H(jf)|",
        )
    ax_mag.axhline(
        0, color="#6B7280", linewidth=0.8, linestyle=":", alpha=0.6, label="0 dB"
    )
    ax_mag.axhline(
        -3, color="#DC2626", linewidth=0.8, linestyle=":", alpha=0.6, label="-3 dB"
    )

    if stability is not None and not np.isnan(stability.gain_crossover_hz):
        ax_mag.axvline(
            stability.gain_crossover_hz / 1e6,
            color="#EA580C",
            linewidth=1.2,
            linestyle="--",
            alpha=0.8,
            label=f"GC = {stability.gain_crossover_hz / 1e3:.1f} kHz",
        )

    ax_mag.set_ylabel("Magnitude (dB)")
    ax_mag.legend(loc="lower left")

    # Phase
    ax_phase.semilogx(
        open_loop.frequencies / 1e6,
        open_loop.phase_deg,
        color="#7C3AED",
        linewidth=2.0,
        label="Open-loop ∠G(jf)",
    )
    ax_phase.axhline(-180, color="#DC2626", linewidth=0.8, linestyle=":", alpha=0.6)
    ax_phase.set_ylabel("Phase (degrees)")
    ax_phase.set_xlabel("Frequency (MHz)")

    if stability is not None and not np.isnan(stability.phase_margin_deg):
        ax_phase.annotate(
            f"PM = {stability.phase_margin_deg:.1f}°",
            xy=(stability.gain_crossover_hz / 1e6, -180 + stability.phase_margin_deg),
            xytext=(stability.gain_crossover_hz / 1e6 * 2, -160),
            fontsize=10,
            color="#EA580C",
            arrowprops={"arrowstyle": "->", "color": "#EA580C"},
        )

    ax_phase.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path)
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# Phase noise plot
# ---------------------------------------------------------------------------


def plot_phase_noise(
    phase_noise_data: dict,
    title: str = "PLL Output Phase Noise",
    save_path: Optional[str] = None,
    show: bool = True,
) -> "Figure":
    """Plot PLL output phase noise spectrum.

    Args:
        phase_noise_data: Dict from
            :func:`~pll_model.analysis.compute_phase_noise_spectrum`
            with keys ``"freqs"``, ``"pn_vco_shaped"``,
            ``"pn_ref_shaped"``, ``"pn_total"``.
        title: Figure title.
        save_path: Optional file path to save the figure.
        show: If True, call plt.show().

    Returns:
        Matplotlib Figure instance.
    """
    _check()
    freqs = phase_noise_data["freqs"]

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.semilogx(
        freqs / 1e6,
        phase_noise_data["pn_vco_shaped"],
        color="#7C3AED",
        linewidth=1.5,
        linestyle="--",
        label="VCO noise (shaped by |He|²)",
    )
    ax.semilogx(
        freqs / 1e6,
        phase_noise_data["pn_ref_shaped"],
        color="#2563EB",
        linewidth=1.5,
        linestyle="--",
        label="Reference noise (shaped by N²|H|²)",
    )
    ax.semilogx(
        freqs / 1e6,
        phase_noise_data["pn_total"],
        color="#DC2626",
        linewidth=2.5,
        label="Total output phase noise",
    )

    ax.set_xlabel("Frequency Offset (MHz)")
    ax.set_ylabel("Phase Noise (dBc/Hz)")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path)
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# Comparison plot (parameter sweep)
# ---------------------------------------------------------------------------


def plot_bandwidth_comparison(
    results: list[dict],
    title: str = "PLL Bandwidth Comparison",
    save_path: Optional[str] = None,
    show: bool = True,
) -> "Figure":
    """Compare lock acquisition for multiple PLL configurations.

    Args:
        results: List of dicts with keys ``"result"`` (SimulationResult)
            and ``"label"`` (str).
        title: Figure title.
        save_path: Optional file path.
        show: If True, call plt.show().

    Returns:
        Matplotlib Figure instance.
    """
    _check()
    colors = ["#2563EB", "#DC2626", "#16A34A", "#7C3AED", "#EA580C"]

    fig, (ax_freq, ax_phase) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for i, entry in enumerate(results):
        result = entry["result"]
        label = entry["label"]
        color = colors[i % len(colors)]
        t_us = result.time * 1e6

        ax_freq.plot(t_us, result.f_vco / 1e9, color=color, linewidth=1.8, label=label)
        ax_phase.semilogy(
            t_us, np.abs(result.freq_error) + 1, color=color, linewidth=1.5, label=label
        )

    # Reference target line
    if results:
        f_target = results[0]["result"].config.f_vco_target / 1e9
        ax_freq.axhline(
            f_target,
            color="#6B7280",
            linestyle="--",
            linewidth=1.0,
            alpha=0.7,
            label="Target",
        )

    ax_freq.set_ylabel("VCO Frequency (GHz)")
    ax_freq.legend(loc="lower right")
    ax_phase.set_ylabel("|Freq. Error| (Hz)")
    ax_phase.set_xlabel("Time (µs)")
    ax_phase.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path)
    if show:
        plt.show()
    return fig
