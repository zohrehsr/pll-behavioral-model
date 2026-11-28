"""Command-line interface (CLI) for PLL Behavioral Model.

Provides ``pll-sim`` with two subcommands:
  * ``simulate`` — Time-domain lock acquisition simulation
  * ``analyze``  — Frequency-domain Bode stability and phase noise analysis
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

import numpy as np

from . import __version__
from .analysis import (
    analyze_closed_loop_bode,
    analyze_open_loop_bode,
    compute_stability_metrics,
)
from .pll import PLL, PLLConfig

_BANNER = rf"""
    ╔═══════════════════════════════════════════════╗
    ║   PLL Behavioral Model  v{__version__:<17}║
    ║   Phase-Locked Loop Simulation & Analysis     ║
    ╚═══════════════════════════════════════════════╝
"""


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pll-sim",
        description="Phase-Locked Loop (PLL) Behavioral Simulator & Analyzer.",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # ── simulate ──────────────────────────────────────────────────
    sim_parser = subparsers.add_parser(
        "simulate",
        help="Simulate time-domain lock acquisition transient of a PLL.",
    )
    _add_pll_args(sim_parser)
    sim_parser.add_argument(
        "--t-end",
        type=float,
        default=50e-6,
        help="Simulation duration in seconds (default: 50 us).",
    )
    sim_parser.add_argument(
        "--num-points",
        type=int,
        default=5000,
        help="Number of time points (default: 5000).",
    )
    sim_parser.add_argument(
        "--freq-offset",
        type=float,
        default=0.0,
        help="Initial frequency offset from target in Hz (default: 0).",
    )
    sim_parser.add_argument(
        "--export",
        type=str,
        default=None,
        help="Optional path to export simulation curves to CSV.",
    )
    sim_parser.add_argument(
        "--save-plot",
        type=str,
        default=None,
        help="Optional path to save plot image.",
    )
    sim_parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Do not display plot window.",
    )

    # ── analyze ───────────────────────────────────────────────────
    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Analyze open/closed-loop Bode stability and phase margin.",
    )
    _add_pll_args(analyze_parser)
    analyze_parser.add_argument(
        "--fmin",
        type=float,
        default=100.0,
        help="Minimum frequency in Hz (default: 100).",
    )
    analyze_parser.add_argument(
        "--fmax",
        type=float,
        default=100e6,
        help="Maximum frequency in Hz (default: 100 MHz).",
    )
    analyze_parser.add_argument(
        "--export",
        type=str,
        default=None,
        help="Optional path to export Bode data to CSV.",
    )
    analyze_parser.add_argument(
        "--save-plot",
        type=str,
        default=None,
        help="Optional path to save plot image.",
    )
    analyze_parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Do not display plot window.",
    )

    return parser


def _add_pll_args(parser: argparse.ArgumentParser) -> None:
    """Add standard PLL configuration arguments."""
    parser.add_argument(
        "--f-ref",
        type=float,
        default=10e6,
        help="Reference frequency in Hz (default: 10 MHz).",
    )
    parser.add_argument(
        "-N",
        "--divider",
        type=int,
        default=100,
        help="Feedback divider integer-N ratio (default: 100).",
    )
    parser.add_argument(
        "--Kd",
        type=float,
        default=1e-3,
        help="Phase detector gain [A/rad] (default: 1e-3).",
    )
    parser.add_argument(
        "--Kvco",
        type=float,
        default=200e6,
        help="VCO tuning gain [Hz/V] (default: 200 MHz/V).",
    )
    parser.add_argument(
        "--f-center",
        type=float,
        default=None,
        help="VCO center frequency in Hz (default: f_ref * N).",
    )
    parser.add_argument(
        "--R1",
        type=float,
        default=10e3,
        help="Loop filter R1 [Ohms] (default: 10 kOhm).",
    )
    parser.add_argument(
        "--C1",
        type=float,
        default=10e-9,
        help="Loop filter C1 [F] (default: 10 nF).",
    )
    parser.add_argument(
        "--C2",
        type=float,
        default=1e-9,
        help="Loop filter C2 [F] (default: 1 nF).",
    )


def _build_config(args: argparse.Namespace) -> PLLConfig:
    f_center = (
        args.f_center if args.f_center is not None else (args.f_ref * args.divider)
    )
    return PLLConfig(
        f_ref=args.f_ref,
        N=args.divider,
        Kd=args.Kd,
        Kvco=args.Kvco,
        f_center=f_center,
        R1=args.R1,
        C1=args.C1,
        C2=args.C2,
    )


def _handle_simulate(args: argparse.Namespace) -> None:
    cfg = _build_config(args)
    print(f"Configuring PLL: {cfg}")
    pll = PLL(cfg)

    print(f"Simulating lock acquisition up to {args.t_end * 1e6:.1f} us...")
    result = pll.simulate(
        t_end=args.t_end,
        num_points=args.num_points,
        initial_freq_offset_hz=args.freq_offset,
    )

    if result.is_locked():
        print(f"✓ Lock achieved at t = {result.lock_time * 1e6:.2f} us")
    else:
        print("✗ Lock not achieved within simulation window")

    print(f"Final frequency error: {result.freq_error[-1]:.2f} Hz")
    print(f"Final control voltage: {result.v_ctrl[-1] * 1e3:.2f} mV")

    if args.export:
        data = np.column_stack(
            (
                result.time,
                result.f_vco,
                result.freq_error,
                result.v_ctrl,
                result.phase_error,
            )
        )
        np.savetxt(
            args.export,
            data,
            delimiter=",",
            header="time_s,f_vco_hz,freq_error_hz,v_ctrl_v,phase_error_rad",
            comments="",
        )
        print(f"Simulation data exported to '{args.export}'")

    if not args.no_plot:
        from .plotting import plot_lock_acquisition

        plot_lock_acquisition(
            result,
            save_path=args.save_plot,
            show=args.save_plot is None,
        )

    print("Simulation complete.")


def _handle_analyze(args: argparse.Namespace) -> None:
    cfg = _build_config(args)
    print(f"Analyzing PLL Loop: {cfg}")

    metrics = compute_stability_metrics(cfg)
    print(f"  Loop Natural Frequency : {metrics.natural_frequency_hz / 1e3:.2f} kHz")
    print(f"  Damping Ratio (ζ)      : {metrics.damping_ratio:.4f}")
    print(f"  Closed-Loop Bandwidth  : {metrics.bandwidth_hz / 1e3:.2f} kHz")
    print(f"  Gain Crossover Freq    : {metrics.gain_crossover_hz / 1e3:.2f} kHz")
    print(f"  Phase Margin           : {metrics.phase_margin_deg:.2f}°")
    print(f"  Loop is Stable         : {metrics.is_stable}")

    ol_bode = analyze_open_loop_bode(cfg, freq_start=args.fmin, freq_stop=args.fmax)
    cl_bode = analyze_closed_loop_bode(cfg, freq_start=args.fmin, freq_stop=args.fmax)

    if args.export:
        data = np.column_stack(
            (
                ol_bode.frequencies,
                ol_bode.magnitude_db,
                ol_bode.phase_deg,
                cl_bode.magnitude_db,
                cl_bode.phase_deg,
            )
        )
        np.savetxt(
            args.export,
            data,
            delimiter=",",
            header="freq_hz,ol_mag_db,ol_phase_deg,cl_mag_db,cl_phase_deg",
            comments="",
        )
        print(f"Bode data exported to '{args.export}'")

    if not args.no_plot:
        from .plotting import plot_pll_bode

        plot_pll_bode(
            ol_bode,
            cl_bode,
            stability=metrics,
            save_path=args.save_plot,
            show=args.save_plot is None,
        )

    print("Analysis complete.")


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for ``pll-sim``."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    print(_BANNER)

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    handlers = {
        "simulate": _handle_simulate,
        "analyze": _handle_analyze,
    }
    handlers[args.command](args)


if __name__ == "__main__":
    main()
