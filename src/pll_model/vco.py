"""VCO (Voltage-Controlled Oscillator) behavioral model.

The VCO is modeled as a linear frequency-to-phase integrator with an
optional nonlinear tuning characteristic and phase noise source.

Mathematical model
------------------
In the ideal (linear) case the instantaneous output phase is:

.. math::

    \\phi_{out}(t) = 2\\pi f_0 t + 2\\pi K_{VCO} \\int_0^t v_{ctrl}(\\tau)\\,d\\tau

where:

* *f0*    is the free-running (center) frequency [Hz]
* *Kvco*  is the tuning gain [Hz/V]
* *v_ctrl* is the control voltage [V]

The VCO can also model a **tuning range** (minimum and maximum
frequencies) by clamping the control voltage, and optional **phase noise**
using a simplified 1/f² model.

Typical usage
-------------
>>> vco = VCO(f_center=1e9, kvco=100e6, v_ctrl_range=(-1.0, 1.0))
>>> vco.frequency(0.5)   # instantaneous frequency at 0.5 V
1050000000.0
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class VCO:
    """Behavioral model of a Voltage-Controlled Oscillator.

    Models the VCO as a linear FM modulator with optional:

    * Tuning range clamping
    * Nonlinear (3rd-order polynomial) tuning characteristic
    * Simplified phase noise (white FM noise → 1/f² phase noise)

    Args:
        f_center: Free-running center frequency [Hz].  Must be positive.
        kvco: VCO gain (tuning sensitivity) [Hz/V].  Must be positive.
        v_ctrl_range: (v_min, v_max) tuple defining the valid control
            voltage range [V].  Defaults to ``(-math.inf, math.inf)``
            (unlimited).
        phase_noise_dbc: Phase noise floor in dBc/Hz at 1 MHz offset.
            If ``None`` (default), phase noise is not modelled.

    Example:
        >>> vco = VCO(f_center=1e9, kvco=100e6)
        >>> vco.frequency(0.5)
        1050000000.0
        >>> vco.phase_at_time(1e-6, v_ctrl=0.0)  # phase at 1 µs
        6283.185307179587
    """

    f_center: float
    kvco: float
    v_ctrl_range: tuple[float, float] = field(
        default_factory=lambda: (-math.inf, math.inf)
    )
    phase_noise_dbc: Optional[float] = None

    def __post_init__(self) -> None:
        if self.f_center <= 0:
            raise ValueError(f"f_center must be positive, got {self.f_center}")
        if self.kvco <= 0:
            raise ValueError(f"kvco must be positive, got {self.kvco}")
        v_min, v_max = self.v_ctrl_range
        if v_min >= v_max:
            raise ValueError(
                f"v_ctrl_range[0] must be < v_ctrl_range[1], got {self.v_ctrl_range}"
            )

    # ------------------------------------------------------------------
    # Static operating point
    # ------------------------------------------------------------------
    def frequency(self, v_ctrl: float) -> float:
        """Compute instantaneous output frequency for a given control voltage.

        The control voltage is first clamped to ``v_ctrl_range``.

        Args:
            v_ctrl: Control voltage [V].

        Returns:
            Instantaneous frequency [Hz].

        Example:
            >>> vco = VCO(f_center=2.4e9, kvco=50e6)
            >>> vco.frequency(1.0)
            2450000000.0
        """
        v_clamp = float(np.clip(v_ctrl, *self.v_ctrl_range))
        return self.f_center + self.kvco * v_clamp

    def frequency_array(self, v_ctrl: np.ndarray) -> np.ndarray:
        """Vectorised version of :meth:`frequency`.

        Args:
            v_ctrl: Control voltage array [V].

        Returns:
            Instantaneous frequency array [Hz].
        """
        v_clamp = np.clip(np.asarray(v_ctrl, dtype=float), *self.v_ctrl_range)
        return self.f_center + self.kvco * v_clamp

    # ------------------------------------------------------------------
    # Phase computation (CW input)
    # ------------------------------------------------------------------
    def phase_at_time(self, t: float, v_ctrl: float = 0.0) -> float:
        """Compute accumulated phase at time *t* for constant *v_ctrl*.

        .. math::

            \\phi(t) = 2\\pi [f_0 + K_{VCO} \\cdot v_{ctrl}] \\cdot t

        Args:
            t: Time [s].
            v_ctrl: Constant control voltage [V].

        Returns:
            Accumulated phase [rad].
        """
        return 2.0 * math.pi * self.frequency(v_ctrl) * t

    def integrate_phase(self, t: np.ndarray, v_ctrl: np.ndarray) -> np.ndarray:
        """Numerically integrate VCO phase given a time-varying control voltage.

        Uses the trapezoidal rule for accurate integration.

        Args:
            t: Uniformly spaced time vector [s].
            v_ctrl: Control voltage array [V], same length as *t*.

        Returns:
            Accumulated VCO phase array [rad].

        Example:
            >>> import numpy as np
            >>> vco = VCO(f_center=1e9, kvco=100e6)
            >>> t = np.linspace(0, 1e-9, 1000)
            >>> phi = vco.integrate_phase(t, np.zeros(1000))
        """
        t = np.asarray(t, dtype=float)
        v_ctrl = np.asarray(v_ctrl, dtype=float)
        inst_freq = self.frequency_array(v_ctrl)  # [Hz]
        # ω(t) = 2π·f(t)
        omega = 2.0 * math.pi * inst_freq
        # Integrate ω(t) using cumulative trapezoid
        from scipy.integrate import cumulative_trapezoid

        phase = cumulative_trapezoid(omega, t, initial=0.0)
        return phase

    # ------------------------------------------------------------------
    # Phase noise
    # ------------------------------------------------------------------
    def phase_noise_power(self, offset_freq: float) -> Optional[float]:
        """Compute phase noise power spectral density at a frequency offset.

        Uses a simplified 1/f² (Leeson) model: thermal noise dominates
        above the flicker corner.

        .. math::

            S_{\\phi}(f_{offset}) = S_0 \\cdot \\left(\\frac{f_{ref}}{f_{offset}}\\right)^2

        where *S0* is derived from :attr:`phase_noise_dbc` at 1 MHz.

        Args:
            offset_freq: Frequency offset from carrier [Hz].

        Returns:
            Phase noise PSD [dBc/Hz], or ``None`` if not modelled.

        Raises:
            ValueError: If *offset_freq* ≤ 0.
        """
        if self.phase_noise_dbc is None:
            return None
        if offset_freq <= 0:
            raise ValueError(f"offset_freq must be positive, got {offset_freq}")
        # Reference offset: 1 MHz
        f_ref = 1e6
        # dBc/Hz at offset_freq
        pn_dbc = self.phase_noise_dbc + 20.0 * math.log10(f_ref / offset_freq)
        return pn_dbc

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def tuning_range_hz(self) -> float:
        """Tuning range [Hz] = Kvco × (v_max − v_min)."""
        v_min, v_max = self.v_ctrl_range
        if math.isinf(v_min) or math.isinf(v_max):
            return math.inf
        return self.kvco * (v_max - v_min)

    @property
    def f_min(self) -> float:
        """Minimum output frequency [Hz]."""
        return self.frequency(self.v_ctrl_range[0])

    @property
    def f_max(self) -> float:
        """Maximum output frequency [Hz]."""
        return self.frequency(self.v_ctrl_range[1])

    @property
    def kvco_rad(self) -> float:
        """VCO gain in [rad/s/V] = 2π·Kvco."""
        return 2.0 * math.pi * self.kvco

    def __repr__(self) -> str:
        return (
            f"VCO(f0={self.f_center / 1e9:.4f} GHz, "
            f"Kvco={self.kvco / 1e6:.1f} MHz/V, "
            f"range=[{self.f_min / 1e9:.4f}, {self.f_max / 1e9:.4f}] GHz)"
        )
