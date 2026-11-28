"""Top-level PLL system: integration and time-domain simulation.

This module ties together all PLL building blocks (phase detector, loop
filter, VCO, divider) into a complete phase-domain simulation.

The simulation uses a **discrete phase-domain model** that is both fast
and accurate for integer-N PLLs with bandwidth much lower than the
reference frequency.

Simulation algorithm
--------------------
At each time step *i*:

1. Compute feedback phase:  φ_fb[i] = φ_vco[i] / N
2. Phase error:             φ_err[i] = φ_ref[i] − φ_fb[i]
3. PD output:               v_pd[i] = Kd · φ_err[i]
4. Loop filter:             v_ctrl[i] = F(v_pd)[i]  (using lsim internally)
5. VCO integration:         φ_vco[i+1] = φ_vco[i] + 2π·(f0 + Kvco·v_ctrl[i])·Δt

Typical usage
-------------
>>> from pll_model import PLL, PLLConfig
>>> cfg = PLLConfig(f_ref=10e6, N=100, Kd=1e-3, Kvco=200e6, f_center=1e9)
>>> pll = PLL(cfg)
>>> result = pll.simulate(t_end=20e-6, num_points=10000)
>>> print(f"Lock time ≈ {result.lock_time * 1e6:.2f} µs")
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import signal

from .loop_filter import LoopFilter, PassiveRCFilter
from .phase_detector import ChargePumpPD, PhaseDetector
from .vco import VCO

# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------


@dataclass
class PLLConfig:
    """Complete PLL specification dataclass.

    Groups all loop parameters needed to construct and analyse a PLL.

    Args:
        f_ref: Reference frequency [Hz].
        N: Feedback divider ratio (integer-N).
        Kd: Phase detector gain [A/rad] or [V/rad].
        Kvco: VCO gain [Hz/V].
        f_center: VCO free-running (center) frequency [Hz].
        R1: Loop filter R1 [Ω]. Default 10 kΩ.
        C1: Loop filter C1 [F]. Default 10 nF.
        C2: Loop filter C2 [F]. Default 1 nF (lead compensation).
        v_ctrl_range: (v_min, v_max) VCO control voltage range [V].
        lock_threshold_hz: Frequency error threshold to declare lock [Hz].

    Example:
        >>> cfg = PLLConfig(f_ref=10e6, N=100, Kd=1e-3, Kvco=200e6, f_center=1e9)
        >>> cfg.f_vco_target
        1000000000.0
    """

    f_ref: float
    N: int
    Kd: float
    Kvco: float
    f_center: float
    R1: float = 10e3
    C1: float = 10e-9
    C2: float = 1e-9
    v_ctrl_range: tuple[float, float] = (-2.0, 2.0)
    lock_threshold_hz: float = 1e3

    def __post_init__(self) -> None:
        for name, val in [
            ("f_ref", self.f_ref),
            ("Kd", self.Kd),
            ("Kvco", self.Kvco),
            ("f_center", self.f_center),
            ("R1", self.R1),
            ("C1", self.C1),
        ]:
            if val <= 0:
                raise ValueError(f"{name} must be positive, got {val}")
        if self.N < 1:
            raise ValueError(f"N must be a positive integer, got {self.N}")

    @property
    def f_vco_target(self) -> float:
        """Target VCO output frequency = f_ref · N [Hz]."""
        return self.f_ref * self.N

    @property
    def v_ctrl_target(self) -> float:
        """Control voltage needed to hit f_vco_target [V].

        v_ctrl = (f_target - f_center) / Kvco
        """
        return (self.f_vco_target - self.f_center) / self.Kvco

    @property
    def natural_frequency(self) -> float:
        """Loop natural frequency ωn [rad/s] for the passive lead-lag filter.

        .. math::

            \\omega_n = \\sqrt{\\frac{K_d \\cdot K_{VCO}}{N \\cdot \\tau_1}}
        """
        tau1 = self.R1 * self.C1
        return math.sqrt(self.Kd * self.Kvco * 2 * math.pi / (self.N * tau1))

    @property
    def damping_ratio(self) -> float:
        """Loop damping ratio ζ for passive lead-lag filter.

        .. math::

            \\zeta = \\frac{\\omega_n}{2} \\left( \\tau_2 + \\frac{N}{K_d K_{VCO} 2\\pi} \\right)

        A value of ζ ≈ 0.707 gives maximally flat (Butterworth) response.
        """
        tau2 = self.R1 * self.C2
        wn = self.natural_frequency
        return wn / 2.0 * (tau2 + self.N / (self.Kd * self.Kvco * 2 * math.pi))

    @property
    def bandwidth_hz(self) -> float:
        """Approximate closed-loop −3 dB bandwidth [Hz]."""
        # For 2nd-order PLL: BW ≈ ωn · √(2ζ² + 1 + √(4ζ⁴+4ζ²+2))
        wn = self.natural_frequency
        zeta = self.damping_ratio
        bw_rad = wn * math.sqrt(
            2 * zeta**2 + 1 + math.sqrt(4 * zeta**4 + 4 * zeta**2 + 2)
        )
        return bw_rad / (2 * math.pi)

    def __repr__(self) -> str:
        return (
            f"PLLConfig(f_ref={self.f_ref / 1e6:.3f} MHz, N={self.N}, "
            f"f_target={self.f_vco_target / 1e9:.4f} GHz, "
            f"ωn={self.natural_frequency / 1e3:.2f} krad/s, "
            f"ζ={self.damping_ratio:.3f}, "
            f"BW≈{self.bandwidth_hz / 1e3:.2f} kHz)"
        )


# ---------------------------------------------------------------------------
# Simulation result dataclass
# ---------------------------------------------------------------------------


@dataclass
class SimulationResult:
    """Container for PLL time-domain simulation results.

    Attributes:
        time: Time vector [s].
        phase_ref: Reference signal phase [rad].
        phase_vco: VCO output phase [rad].
        phase_error: Phase error = φ_ref/N − φ_vco/N [rad].
        freq_error: Instantaneous frequency error [Hz].
        v_ctrl: VCO control voltage [V].
        f_vco: Instantaneous VCO frequency [Hz].
        lock_time: Estimated lock acquisition time [s]. None if lock not achieved.
        config: The :class:`PLLConfig` used for this simulation.
    """

    time: np.ndarray
    phase_ref: np.ndarray
    phase_vco: np.ndarray
    phase_error: np.ndarray
    freq_error: np.ndarray
    v_ctrl: np.ndarray
    f_vco: np.ndarray
    lock_time: Optional[float]
    config: PLLConfig

    def is_locked(self) -> bool:
        """Return True if the PLL achieved lock within the simulation window."""
        return self.lock_time is not None

    @property
    def steady_state_phase_error_rad(self) -> float:
        """Mean phase error over the last 10 % of simulation [rad]."""
        n = max(1, len(self.phase_error) // 10)
        return float(np.mean(self.phase_error[-n:]))

    @property
    def steady_state_freq_error_hz(self) -> float:
        """Mean frequency error over the last 10 % of simulation [Hz]."""
        n = max(1, len(self.freq_error) // 10)
        return float(np.mean(self.freq_error[-n:]))


# ---------------------------------------------------------------------------
# Main PLL class
# ---------------------------------------------------------------------------


class PLL:
    """Integer-N Phase-Locked Loop behavioral simulator.

    Integrates a :class:`~pll_model.phase_detector.PhaseDetector`,
    :class:`~pll_model.loop_filter.LoopFilter`, and
    :class:`~pll_model.vco.VCO` into a complete closed-loop simulation.

    The simulation runs in the **phase domain** using a sample-by-sample
    update loop, which correctly captures the nonlinear lock acquisition
    transient.

    Args:
        config: :class:`PLLConfig` with all loop parameters.
        phase_detector: Optional custom PD.  Defaults to
            :class:`~pll_model.phase_detector.ChargePumpPD` with
            ``charge_pump_current = Kd · 2π``.
        loop_filter: Optional custom loop filter.  Defaults to
            :class:`~pll_model.loop_filter.PassiveRCFilter` using
            R1, C1, C2 from *config*.

    Example:
        >>> cfg = PLLConfig(f_ref=10e6, N=100, Kd=1e-3,
        ...                 Kvco=200e6, f_center=1e9)
        >>> pll = PLL(cfg)
        >>> result = pll.simulate(t_end=20e-6)
        >>> result.is_locked()
        True
    """

    def __init__(
        self,
        config: PLLConfig,
        phase_detector: Optional[PhaseDetector] = None,
        loop_filter: Optional[LoopFilter] = None,
    ) -> None:
        self.config = config

        # Build default blocks if not provided
        if phase_detector is None:
            self.phase_detector: PhaseDetector = ChargePumpPD(
                charge_pump_current=config.Kd * 2.0 * math.pi
            )
        else:
            self.phase_detector = phase_detector

        if loop_filter is None:
            self.loop_filter: LoopFilter = PassiveRCFilter(
                R1=config.R1, C1=config.C1, C2=config.C2
            )
        else:
            self.loop_filter = loop_filter

        self.vco = VCO(
            f_center=config.f_center,
            kvco=config.Kvco,
            v_ctrl_range=config.v_ctrl_range,
        )

    # ------------------------------------------------------------------
    # Time-domain simulation
    # ------------------------------------------------------------------

    def simulate(
        self,
        t_end: float,
        num_points: int = 10_000,
        initial_freq_offset_hz: float = 0.0,
    ) -> SimulationResult:
        """Run a time-domain phase-domain simulation.

        Args:
            t_end: Simulation end time [s].
            num_points: Number of time steps.  More points give higher
                accuracy but slower simulation.
            initial_freq_offset_hz: Initial VCO frequency offset from
                target [Hz].  Use to simulate pull-in from a frequency offset.

        Returns:
            A :class:`SimulationResult` with all waveforms.

        Raises:
            ValueError: If *t_end* ≤ 0 or *num_points* < 2.
        """
        if t_end <= 0:
            raise ValueError(f"t_end must be positive, got {t_end}")
        if num_points < 2:
            raise ValueError(f"num_points must be >= 2, got {num_points}")

        cfg = self.config
        dt = t_end / (num_points - 1)
        t = np.linspace(0.0, t_end, num_points)

        # Reference phase: φ_ref[i] = 2π·f_ref·t[i]
        phi_ref = 2.0 * math.pi * cfg.f_ref * t

        # Pre-allocate arrays
        phi_vco = np.zeros(num_points)
        v_pd_arr = np.zeros(num_points)
        v_ctrl_arr = np.zeros(num_points)
        f_vco_arr = np.zeros(num_points)

        # Initial VCO frequency (may differ from target by initial offset)
        f_vco_init = cfg.f_center + initial_freq_offset_hz
        phi_vco[0] = 0.0

        # Prepare loop filter state via scipy lfilter (IIR equivalent)
        num_f, den_f = self.loop_filter.transfer_function()
        # Convert continuous TF to discrete via bilinear transform
        sys_cont = signal.TransferFunction(num_f, den_f)
        sys_disc = sys_cont.to_discrete(dt, method="bilinear")
        b_d = sys_disc.num
        a_d = sys_disc.den

        # Normalize
        b_d = b_d / a_d[0]
        a_d = a_d / a_d[0]

        # Filter state (for lfilter with zi)
        zi_shape = max(len(b_d), len(a_d)) - 1
        zi = np.zeros(zi_shape)

        # Sample-by-sample simulation
        for i in range(num_points):
            # Feedback phase (after divider)
            phi_fb = phi_vco[i] / cfg.N

            # Phase detector compares reference phase and divided VCO phase
            v_pd_i = self.phase_detector.detect(phi_ref[i], phi_fb)
            v_pd_arr[i] = v_pd_i

            # Loop filter (single-sample update)
            filtered, zi = signal.lfilter(b_d, a_d, [v_pd_i], zi=zi)
            v_ctrl_i = float(filtered[0])
            v_ctrl_arr[i] = v_ctrl_i

            # VCO frequency and phase update
            f_vco_i = self.vco.frequency(v_ctrl_i)
            if i == 0:
                f_vco_i = f_vco_init  # honour initial offset
            f_vco_arr[i] = f_vco_i

            # Advance VCO phase
            if i < num_points - 1:
                phi_vco[i + 1] = phi_vco[i] + 2.0 * math.pi * f_vco_i * dt

        # Compute derived signals
        phi_error = phi_ref - (phi_vco / cfg.N)
        f_target = cfg.f_vco_target
        freq_error = f_vco_arr - f_target

        # Detect lock time
        lock_time = self._find_lock_time(t, freq_error, cfg.lock_threshold_hz)

        return SimulationResult(
            time=t,
            phase_ref=phi_ref,
            phase_vco=phi_vco,
            phase_error=phi_error,
            freq_error=freq_error,
            v_ctrl=v_ctrl_arr,
            f_vco=f_vco_arr,
            lock_time=lock_time,
            config=cfg,
        )

    # ------------------------------------------------------------------
    # Lock time detection
    # ------------------------------------------------------------------

    @staticmethod
    def _find_lock_time(
        t: np.ndarray,
        freq_error: np.ndarray,
        threshold_hz: float,
    ) -> Optional[float]:
        """Find the first time the frequency error stays below threshold.

        A PLL is considered locked when |Δf| < threshold and remains
        below threshold for at least 5 % of the remaining simulation time.

        Args:
            t: Time vector [s].
            freq_error: Frequency error array [Hz].
            threshold_hz: Lock threshold [Hz].

        Returns:
            Lock time [s], or None if lock was not achieved.
        """
        abs_err = np.abs(freq_error)
        locked = abs_err < threshold_hz
        min_lock_duration = max(1, int(0.05 * len(t)))

        for i in range(len(t) - min_lock_duration):
            if np.all(locked[i : i + min_lock_duration]):
                return float(t[i])
        return None

    def __repr__(self) -> str:
        return (
            f"PLL(\n"
            f"  config={self.config!r},\n"
            f"  pd={self.phase_detector!r},\n"
            f"  lf={self.loop_filter!r},\n"
            f"  vco={self.vco!r}\n"
            f")"
        )
