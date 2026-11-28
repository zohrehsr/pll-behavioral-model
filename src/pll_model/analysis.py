"""Open-loop and closed-loop transfer function analysis for PLL systems.

Provides analytical Bode plots, stability metrics, and noise transfer
functions for a 2nd-order charge-pump PLL.

Theory
------
For a charge-pump PLL with passive lead-lag loop filter:

Open-loop transfer function:

.. math::

    G(s) = \\frac{K_d \\cdot K_{VCO} \\cdot F(s)}{s \\cdot N}

where F(s) is the loop filter transfer function.

Closed-loop (phase-to-phase) transfer function:

.. math::

    H(s) = \\frac{G(s)}{1 + G(s)}

Error transfer function:

.. math::

    H_e(s) = \\frac{1}{1 + G(s)} = 1 - H(s)

The PLL acts as a **low-pass filter** for the reference phase noise and
a **high-pass filter** for the VCO phase noise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import signal

from .pll import PLLConfig


@dataclass
class BodePlotData:
    """Container for open-loop or closed-loop Bode data.

    Attributes:
        frequencies: Frequency array [Hz].
        magnitude_db: Magnitude [dB].
        phase_deg: Phase [degrees].
        label: Description of the transfer function.
    """

    frequencies: np.ndarray
    magnitude_db: np.ndarray
    phase_deg: np.ndarray
    label: str = ""


@dataclass
class StabilityMetrics:
    """PLL stability and loop metrics.

    Attributes:
        gain_crossover_hz: Gain crossover (unity-gain) frequency [Hz].
        phase_margin_deg: Phase margin at gain crossover [degrees].
        gain_margin_db: Gain margin at phase crossover [dB].
        is_stable: True if the PLL is stable (phase margin > 0).
        natural_frequency_hz: Natural frequency fn [Hz].
        damping_ratio: Damping ratio ζ.
        bandwidth_hz: Closed-loop −3 dB bandwidth [Hz].
    """

    gain_crossover_hz: float
    phase_margin_deg: float
    gain_margin_db: float
    is_stable: bool
    natural_frequency_hz: float
    damping_ratio: float
    bandwidth_hz: float


def compute_open_loop_tf(
    config: PLLConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the open-loop transfer function G(s) = Kd·Kvco·F(s)/(s·N).

    Args:
        config: :class:`~pll_model.pll.PLLConfig` instance.

    Returns:
        Tuple ``(num, den)`` as 1-D numpy arrays for
        :class:`scipy.signal.TransferFunction`.

    Example:
        >>> cfg = PLLConfig(f_ref=10e6, N=100, Kd=1e-3,
        ...                 Kvco=200e6, f_center=1e9)
        >>> num, den = compute_open_loop_tf(cfg)
    """
    Kd = config.Kd
    Kvco_rad = 2.0 * math.pi * config.Kvco  # [rad/s/V]
    N = config.N
    tau1 = config.R1 * config.C1
    tau2 = config.R1 * config.C2

    # Loop gain constant
    K = Kd * Kvco_rad / N

    if config.C2 > 0:
        # F(s) = (1 + s·τ2) / (1 + s·(τ1+τ2))
        # G(s) = K · (1 + s·τ2) / [s · (1 + s·(τ1+τ2))]
        # Numerator: K · [τ2·s + 1]
        # Denominator: (τ1+τ2)·s^2 + s
        num = np.array([K * tau2, K])
        den = np.array([tau1 + tau2, 1.0, 0.0])
    else:
        # F(s) = 1 / (1 + s·τ1)
        # G(s) = K / [s · (1 + s·τ1)]
        num = np.array([K])
        den = np.array([tau1, 1.0, 0.0])

    return num, den


def compute_closed_loop_tf(
    config: PLLConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute closed-loop transfer function H(s) = G(s) / (1 + G(s)).

    For a 2nd-order charge-pump PLL with passive lead-lag filter.

    Args:
        config: :class:`~pll_model.pll.PLLConfig` instance.

    Returns:
        Tuple ``(num, den)`` for the closed-loop TF.

    Example:
        >>> cfg = PLLConfig(f_ref=10e6, N=100, Kd=1e-3,
        ...                 Kvco=200e6, f_center=1e9)
        >>> num, den = compute_closed_loop_tf(cfg)
    """
    num_ol, den_ol = compute_open_loop_tf(config)
    # H(s) = G / (1+G) → num = num_ol, den = den_ol + num_ol (polynomial add)
    # We need to align polynomial lengths
    n_len = len(num_ol)
    d_len = len(den_ol)
    max_len = max(n_len, d_len)

    num_padded = np.pad(num_ol, (max_len - n_len, 0))
    den_padded = np.pad(den_ol, (max_len - d_len, 0))

    den_cl = den_padded + num_padded
    return num_ol.copy(), den_cl


def compute_error_tf(
    config: PLLConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the phase error transfer function He(s) = 1 − H(s).

    Args:
        config: :class:`~pll_model.pll.PLLConfig` instance.

    Returns:
        Tuple ``(num, den)`` for He(s).
    """
    num_cl, den_cl = compute_closed_loop_tf(config)
    # He(s) = 1 - H(s) = (den_cl - num_cl) / den_cl
    n_len = len(num_cl)
    d_len = len(den_cl)
    max_len = max(n_len, d_len)

    num_padded = np.pad(num_cl, (max_len - n_len, 0))
    den_padded = np.pad(den_cl, (max_len - d_len, 0))

    num_err = den_padded - num_padded
    return num_err, den_cl.copy()


def analyze_open_loop_bode(
    config: PLLConfig,
    freq_start: float = 1e3,
    freq_stop: float = 100e6,
    num_points: int = 1000,
) -> BodePlotData:
    """Compute open-loop Bode plot data.

    Args:
        config: PLL configuration.
        freq_start: Start frequency [Hz].
        freq_stop: Stop frequency [Hz].
        num_points: Number of frequency points.

    Returns:
        :class:`BodePlotData` with open-loop magnitude and phase.
    """
    num, den = compute_open_loop_tf(config)
    return _bode(num, den, freq_start, freq_stop, num_points, "Open-Loop G(jω)")


def analyze_closed_loop_bode(
    config: PLLConfig,
    freq_start: float = 1e3,
    freq_stop: float = 100e6,
    num_points: int = 1000,
) -> BodePlotData:
    """Compute closed-loop Bode plot data.

    Args:
        config: PLL configuration.
        freq_start: Start frequency [Hz].
        freq_stop: Stop frequency [Hz].
        num_points: Number of frequency points.

    Returns:
        :class:`BodePlotData` with closed-loop magnitude and phase.
    """
    num, den = compute_closed_loop_tf(config)
    return _bode(num, den, freq_start, freq_stop, num_points, "Closed-Loop H(jω)")


def compute_stability_metrics(
    config: PLLConfig,
    freq_start: float = 1e3,
    freq_stop: float = 100e6,
) -> StabilityMetrics:
    """Compute PLL stability and loop metrics.

    Args:
        config: PLL configuration.
        freq_start: Lower bound for search [Hz].
        freq_stop: Upper bound for search [Hz].

    Returns:
        :class:`StabilityMetrics` dataclass.
    """
    num_ol, den_ol = compute_open_loop_tf(config)
    bode = _bode(num_ol, den_ol, freq_start, freq_stop, 5000, "")

    freqs = bode.frequencies
    mag_db = bode.magnitude_db
    phase_deg = bode.phase_deg

    # --- Gain crossover (0 dB crossing) ---
    sign_changes = np.where(np.diff(np.sign(mag_db)))[0]
    if sign_changes.size > 0:
        idx = sign_changes[0]
        # Linear interpolation
        f_lo, f_hi = freqs[idx], freqs[idx + 1]
        m_lo, m_hi = mag_db[idx], mag_db[idx + 1]
        frac = (0.0 - m_lo) / (m_hi - m_lo)
        gc_freq = f_lo + frac * (f_hi - f_lo)
        # Phase at gain crossover
        phase_at_gc = phase_deg[idx] + frac * (phase_deg[idx + 1] - phase_deg[idx])
        phase_margin = 180.0 + phase_at_gc
    else:
        gc_freq = float("nan")
        phase_margin = float("nan")

    # --- Phase crossover (−180° crossing) → gain margin ---
    sign_changes_p = np.where(np.diff(np.sign(phase_deg + 180.0)))[0]
    if sign_changes_p.size > 0:
        idx_p = sign_changes_p[0]
        p_lo, p_hi = phase_deg[idx_p], phase_deg[idx_p + 1]
        frac_p = (-180.0 - p_lo) / (p_hi - p_lo)
        mag_at_pc = mag_db[idx_p] + frac_p * (mag_db[idx_p + 1] - mag_db[idx_p])
        gain_margin = -mag_at_pc
    else:
        gain_margin = float("inf")

    return StabilityMetrics(
        gain_crossover_hz=gc_freq,
        phase_margin_deg=phase_margin,
        gain_margin_db=gain_margin,
        is_stable=not math.isnan(phase_margin) and phase_margin > 0,
        natural_frequency_hz=config.natural_frequency / (2.0 * math.pi),
        damping_ratio=config.damping_ratio,
        bandwidth_hz=config.bandwidth_hz,
    )


def compute_phase_noise_spectrum(
    config: PLLConfig,
    vco_phase_noise_dbc: float = -120.0,
    ref_phase_noise_dbc: float = -150.0,
    offset_freqs: Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    """Estimate output phase noise spectrum of the PLL.

    Uses the standard noise shaping model:

    * VCO noise is **high-pass filtered** by He(s) (error TF)
    * Reference noise is **low-pass filtered** by H(s) (closed-loop TF)

    Args:
        config: PLL configuration.
        vco_phase_noise_dbc: VCO free-running phase noise at 1 MHz [dBc/Hz].
        ref_phase_noise_dbc: Reference oscillator phase noise at 1 MHz [dBc/Hz].
        offset_freqs: Frequency offsets [Hz].  Defaults to 1 kHz – 100 MHz.

    Returns:
        Dict with keys: ``"freqs"``, ``"pn_vco_shaped"``, ``"pn_ref_shaped"``,
        ``"pn_total"`` — all in dBc/Hz.
    """
    if offset_freqs is None:
        offset_freqs = np.logspace(3, 8, 500)

    omega = 2.0 * math.pi * offset_freqs

    # Compute |H(jω)|² and |He(jω)|²
    num_cl, den_cl = compute_closed_loop_tf(config)
    num_err, den_err = compute_error_tf(config)

    _, h_cl = signal.freqs(num_cl, den_cl, worN=omega)
    _, h_err = signal.freqs(num_err, den_err, worN=omega)

    h_cl_sq = np.abs(h_cl) ** 2
    h_err_sq = np.abs(h_err) ** 2

    # Reference phase noise PSD (1/f² model)
    f_ref_mhz = 1e6
    pn_ref_psd = 10 ** (ref_phase_noise_dbc / 10) * (f_ref_mhz / offset_freqs) ** 2

    # VCO phase noise PSD (1/f² model)
    pn_vco_psd = 10 ** (vco_phase_noise_dbc / 10) * (f_ref_mhz / offset_freqs) ** 2

    # Shaped noise
    pn_ref_shaped_lin = h_cl_sq * pn_ref_psd * (config.N**2)
    pn_vco_shaped_lin = h_err_sq * pn_vco_psd

    pn_total_lin = pn_ref_shaped_lin + pn_vco_shaped_lin

    # Convert to dBc/Hz
    to_dbc = lambda x: 10.0 * np.log10(np.maximum(x, 1e-30))

    return {
        "freqs": offset_freqs,
        "pn_vco_shaped": to_dbc(pn_vco_shaped_lin),
        "pn_ref_shaped": to_dbc(pn_ref_shaped_lin),
        "pn_total": to_dbc(pn_total_lin),
    }


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------


def _bode(
    num: np.ndarray,
    den: np.ndarray,
    freq_start: float,
    freq_stop: float,
    num_points: int,
    label: str,
) -> BodePlotData:
    """Compute Bode data using scipy.signal.bode."""
    w_start = 2.0 * math.pi * freq_start
    w_stop = 2.0 * math.pi * freq_stop
    w = np.logspace(np.log10(w_start), np.log10(w_stop), num_points)
    sys = signal.TransferFunction(num, den)
    w_out, mag_db, phase_deg = signal.bode(sys, w=w)
    freqs_hz = w_out / (2.0 * math.pi)
    return BodePlotData(
        frequencies=freqs_hz,
        magnitude_db=mag_db,
        phase_deg=phase_deg,
        label=label,
    )
