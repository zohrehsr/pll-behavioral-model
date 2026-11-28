"""Loop filter behavioral models for PLL simulation.

The loop filter is the key design element that determines PLL bandwidth,
phase margin, and noise performance.

Two filter topologies are implemented:

* :class:`PassiveRCFilter`  — passive lead-lag (type-1 integrator)
* :class:`ActivePIFilter`   — active PI with op-amp (type-2 integrator)

Both filters expose:

* ``transfer_function()``   → ``(num, den)`` for :mod:`scipy.signal`
* ``filter_signal(t, x)``  → time-domain filtering via :func:`scipy.signal.lsim`
* ``natural_frequency``     → ωn derived from loop parameters
* ``phase_margin``          → estimated phase margin

Design equations (charge-pump PLL, 2nd order)
----------------------------------------------
For a passive lead-lag filter with R1, C1, C2 (C2 ≪ C1):

    τ1 = R1·C1,   τ2 = R1·C2  (or R2·C2 for active filter)

Loop transfer function:
    G(s) = (Kd·Kvco·F(s)) / (s·N)

Natural frequency:
    ωn = √(Kd·Kvco / (N·τ1))   [rad/s]

Damping ratio (passive filter):
    ζ = ωn·τ2 / 2 + 1/(2·ωn·τ1)
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from scipy import signal


class LoopFilter(ABC):
    """Abstract base class for all loop filter models."""

    @abstractmethod
    def transfer_function(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (num, den) coefficient arrays for scipy.signal."""

    @abstractmethod
    def filter_signal(self, t: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Apply the loop filter to signal *x* sampled at times *t*.

        Args:
            t: Time vector [s], uniformly spaced.
            x: Input signal array (same length as *t*).

        Returns:
            Filtered output array.
        """

    def _lsim(self, t: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Internal helper: run scipy lsim with zero initial conditions."""
        num, den = self.transfer_function()
        sys = signal.TransferFunction(num, den)
        _, y, _ = signal.lsim(sys, x, t)
        return y


@dataclass
class PassiveRCFilter(LoopFilter):
    """Passive lead-lag RC loop filter.

    This is the standard first-order filter used in charge-pump PLLs.
    The transfer function is:

    .. math::

        F(s) = \\frac{1 + s \\tau_2}{1 + s (\\tau_1 + \\tau_2)}

    where ``τ1 = R1·C1`` and ``τ2 = R1·C2``.

    For a simplified single-capacitor filter set C2 = 0:

    .. math::

        F(s) = \\frac{1}{1 + s \\cdot R_1 C_1}

    Args:
        R1: Series resistor [Ω].
        C1: Main capacitor [F].
        C2: Optional shunt capacitor for lead compensation [F].
            If 0.0 (default), the filter reduces to a simple RC low-pass.

    Example:
        >>> lf = PassiveRCFilter(R1=10e3, C1=10e-9, C2=1e-9)
        >>> lf.tau1
        1e-04
        >>> lf.tau2
        1e-05
    """

    R1: float
    C1: float
    C2: float = 0.0

    def __post_init__(self) -> None:
        for name, val in [("R1", self.R1), ("C1", self.C1)]:
            if val <= 0:
                raise ValueError(f"{name} must be positive, got {val}")
        if self.C2 < 0:
            raise ValueError(f"C2 must be non-negative, got {self.C2}")

    @property
    def tau1(self) -> float:
        """Time constant τ1 = R1·C1 [s]."""
        return self.R1 * self.C1

    @property
    def tau2(self) -> float:
        """Time constant τ2 = R1·C2 [s] (zero time constant)."""
        return self.R1 * self.C2

    @property
    def pole_frequency(self) -> float:
        """Filter pole frequency ωp = 1/(τ1 + τ2) [rad/s]."""
        return 1.0 / (self.tau1 + self.tau2 + 1e-30)

    @property
    def zero_frequency(self) -> float:
        """Filter zero frequency ωz = 1/τ2 [rad/s].

        Returns infinity if C2 == 0 (no zero).
        """
        if self.C2 == 0.0:
            return math.inf
        return 1.0 / self.tau2

    def transfer_function(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (num, den) arrays for F(s).

        Returns:
            Tuple ``(num, den)`` where:

            * If C2 > 0: ``num = [τ2, 1]``, ``den = [τ1+τ2, 1]``
            * If C2 = 0: ``num = [1]``,     ``den = [τ1, 1]``

        Example:
            >>> lf = PassiveRCFilter(R1=1e3, C1=10e-9, C2=0.0)
            >>> num, den = lf.transfer_function()
            >>> den
            array([1.e-05, 1.e+00])
        """
        if self.C2 > 0:
            num = np.array([self.tau2, 1.0])
            den = np.array([self.tau1 + self.tau2, 1.0])
        else:
            num = np.array([1.0])
            den = np.array([self.tau1, 1.0])
        return num, den

    def filter_signal(self, t: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Apply filter to input signal *x*.

        Args:
            t: Uniformly spaced time vector [s].
            x: Input signal (same length as *t*).

        Returns:
            Filtered output array.
        """
        return self._lsim(t, x)

    def __repr__(self) -> str:
        return (
            f"PassiveRCFilter(R1={self.R1:.3g}Ω, C1={self.C1 * 1e9:.3g}nF, "
            f"C2={self.C2 * 1e12:.3g}pF, τ1={self.tau1 * 1e6:.3g}µs, "
            f"τ2={self.tau2 * 1e9:.3g}ns)"
        )


@dataclass
class ActivePIFilter(LoopFilter):
    """Active PI (proportional-integral) loop filter with ideal op-amp.

    The active PI filter provides a perfect integrator (true type-2 PLL):

    .. math::

        F(s) = -\\frac{1 + s \\tau_2}{s \\tau_1}

    where ``τ1 = R1·C1`` and ``τ2 = R2·C1``.

    The sign inversion of the inverting amplifier is accounted for in
    the loop gain so the closed-loop transfer function remains correct.

    Args:
        R1: Input resistor [Ω].
        R2: Feedback resistor (zero-setting) [Ω].
        C1: Feedback capacitor [F].

    Example:
        >>> lf = ActivePIFilter(R1=10e3, R2=50e3, C1=1e-9)
        >>> lf.tau1
        1e-05
        >>> lf.tau2
        5e-05
    """

    R1: float
    R2: float
    C1: float

    def __post_init__(self) -> None:
        for name, val in [("R1", self.R1), ("R2", self.R2), ("C1", self.C1)]:
            if val <= 0:
                raise ValueError(f"{name} must be positive, got {val}")

    @property
    def tau1(self) -> float:
        """Time constant τ1 = R1·C1 [s]."""
        return self.R1 * self.C1

    @property
    def tau2(self) -> float:
        """Time constant τ2 = R2·C1 [s]."""
        return self.R2 * self.C1

    @property
    def zero_frequency(self) -> float:
        """Zero frequency ωz = 1/τ2 [rad/s]."""
        return 1.0 / self.tau2

    def transfer_function(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (num, den) for F(s) = (1 + s·τ2) / (s·τ1).

        Note: The inverting sign is handled by the loop model.

        Returns:
            Tuple ``(num, den)``:
            ``num = [τ2, 1]``, ``den = [τ1, 0]``

        Example:
            >>> lf = ActivePIFilter(R1=10e3, R2=50e3, C1=1e-9)
            >>> num, den = lf.transfer_function()
            >>> num
            array([5.e-05, 1.e+00])
        """
        num = np.array([self.tau2, 1.0])
        den = np.array([self.tau1, 0.0])
        return num, den

    def filter_signal(self, t: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Apply filter to input signal *x*.

        Args:
            t: Uniformly spaced time vector [s].
            x: Input signal (same length as *t*).

        Returns:
            Filtered output array.
        """
        return self._lsim(t, x)

    def dc_gain_magnitude(self, omega: float) -> float:
        """Compute |F(jω)| at a given angular frequency.

        Args:
            omega: Angular frequency [rad/s].

        Returns:
            Magnitude of filter transfer function.
        """
        if omega == 0:
            return math.inf
        # |F(jω)| = √(1 + (ωτ2)²) / (ωτ1)
        return math.sqrt(1.0 + (omega * self.tau2) ** 2) / (omega * self.tau1)

    def __repr__(self) -> str:
        return (
            f"ActivePIFilter(R1={self.R1:.3g}Ω, R2={self.R2:.3g}Ω, "
            f"C1={self.C1 * 1e12:.3g}pF, τ1={self.tau1 * 1e9:.3g}ns, "
            f"τ2={self.tau2 * 1e9:.3g}ns)"
        )
