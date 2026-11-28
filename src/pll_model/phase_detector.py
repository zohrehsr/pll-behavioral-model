"""Phase detector behavioral models for PLL simulation.

Three phase detector types are implemented:

* :class:`XorPD`         — digital XOR phase detector (0–π linear range)
* :class:`MultiplierPD`  — analog multiplier / mixer-based PD (sinusoidal)
* :class:`ChargePumpPD`  — charge-pump PD with ideal current output

All detectors expose a common interface:

.. code-block:: python

    pd = ChargePumpPD(charge_pump_current=100e-6)
    v_error = pd.detect(phase_ref, phase_vco)

The returned value is the phase-error signal (voltage or current depending
on the type) that drives the loop filter.

Mathematical background
-----------------------
In the phase-domain model the phase detector is modeled as a **linear gain**
element with detector gain *Kd* [V/rad] (or [A/rad] for charge-pump).
The linear approximation is valid for small phase errors; the full nonlinear
characteristic is preserved for large-signal (lock acquisition) simulation.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class PhaseDetector(ABC):
    """Abstract base class for all phase detector models."""

    @property
    @abstractmethod
    def gain(self) -> float:
        """Small-signal detector gain *Kd* [V/rad or A/rad]."""

    @abstractmethod
    def detect(self, phase_ref: float, phase_vco: float) -> float:
        """Compute the phase-error output signal.

        Args:
            phase_ref: Reference signal instantaneous phase [rad].
            phase_vco: VCO (feedback) instantaneous phase [rad].

        Returns:
            Phase-error signal [V or A, depending on detector type].
        """

    def detect_array(self, phase_ref: np.ndarray, phase_vco: np.ndarray) -> np.ndarray:
        """Vectorised version of :meth:`detect`.

        Args:
            phase_ref: Reference phase array [rad].
            phase_vco: VCO phase array [rad].

        Returns:
            Phase-error array with same shape as inputs.
        """
        return np.vectorize(self.detect)(phase_ref, phase_vco)


@dataclass
class XorPD(PhaseDetector):
    """Digital XOR phase detector.

    The XOR PD produces a pulse-width-modulated output proportional to
    the phase difference between its two inputs.  The linear range is
    ``[0, π]`` and the gain is:

    .. math::

        K_d = \\frac{V_{DD}}{\\pi} \\quad [\\text{V/rad}]

    For phase errors outside the linear range the output saturates at 0
    or *V_dd*.

    Args:
        v_dd: Supply voltage [V].  Default 1.8 V.

    Example:
        >>> pd = XorPD(v_dd=1.8)
        >>> pd.detect(0.0, math.pi / 4)
        0.45
    """

    v_dd: float = 1.8

    def __post_init__(self) -> None:
        if self.v_dd <= 0:
            raise ValueError(f"v_dd must be positive, got {self.v_dd}")

    @property
    def gain(self) -> float:
        """Kd = V_dd / π [V/rad]."""
        return self.v_dd / math.pi

    def detect(self, phase_ref: float, phase_vco: float) -> float:
        """Compute XOR phase-error output.

        Args:
            phase_ref: Reference phase [rad].
            phase_vco: VCO feedback phase [rad].

        Returns:
            Output voltage [V], clamped to [0, V_dd].

        Example:
            >>> pd = XorPD(v_dd=1.8)
            >>> round(pd.detect(0.0, math.pi / 2), 6)
            0.9
        """
        phase_err = (phase_ref - phase_vco) % (2.0 * math.pi)
        # Linear region: 0 to π → 0 to V_dd; π to 2π → V_dd to 0
        if phase_err <= math.pi:
            v_out = self.gain * phase_err
        else:
            v_out = self.gain * (2.0 * math.pi - phase_err)
        return float(np.clip(v_out, 0.0, self.v_dd))

    def __repr__(self) -> str:
        return f"XorPD(v_dd={self.v_dd} V, Kd={self.gain:.4f} V/rad)"


@dataclass
class MultiplierPD(PhaseDetector):
    """Analog multiplier (mixer-based) phase detector.

    The two input signals are multiplied; after low-pass filtering the
    resulting DC component is proportional to ``sin(Δφ)``:

    .. math::

        v_{out} = \\frac{A \\cdot K_m}{2} \\sin(\\Delta\\phi)

    where *A* is the signal amplitude and *K_m* is the multiplier gain.
    For small phase errors ``sin(Δφ) ≈ Δφ``, giving linear behavior.

    Args:
        amplitude: Input signal peak amplitude [V].  Default 1.0 V.
        multiplier_gain: Multiplier gain constant (dimensionless).  Default 1.0.

    Example:
        >>> pd = MultiplierPD(amplitude=1.0)
        >>> round(pd.detect(0.0, math.pi / 6), 6)
        0.25
    """

    amplitude: float = 1.0
    multiplier_gain: float = 1.0

    def __post_init__(self) -> None:
        if self.amplitude <= 0:
            raise ValueError(f"amplitude must be positive, got {self.amplitude}")

    @property
    def gain(self) -> float:
        """Small-signal gain Kd = A·Km/2 [V/rad]."""
        return self.amplitude * self.multiplier_gain / 2.0

    def detect(self, phase_ref: float, phase_vco: float) -> float:
        """Compute multiplier PD output (sinusoidal characteristic).

        Args:
            phase_ref: Reference phase [rad].
            phase_vco: VCO feedback phase [rad].

        Returns:
            Output voltage [V].

        Example:
            >>> pd = MultiplierPD(amplitude=1.0)
            >>> abs(pd.detect(math.pi / 2, 0.0) - 0.5) < 1e-9
            True
        """
        delta_phi = phase_ref - phase_vco
        return float(self.gain * math.sin(delta_phi))

    def __repr__(self) -> str:
        return (
            f"MultiplierPD(amplitude={self.amplitude} V, "
            f"Km={self.multiplier_gain}, Kd={self.gain:.4f} V/rad)"
        )


@dataclass
class ChargePumpPD(PhaseDetector):
    """Charge-pump phase-frequency detector (PFD + CP).

    The charge-pump PFD is the most common PD topology in integer-N PLLs.
    It has an inherently linear characteristic over ``(−2π, +2π)`` and
    can detect both phase **and** frequency errors (PFD behaviour).

    The output is a current pulse:

    .. math::

        I_{out} = \\frac{I_{CP}}{2\\pi} \\cdot \\Delta\\phi

    where *I_CP* is the charge-pump current and *Δφ = φ_ref − φ_vco*.

    Args:
        charge_pump_current: Charge-pump output current *I_CP* [A].
            Typical values: 100 µA – 2 mA.

    Example:
        >>> pd = ChargePumpPD(charge_pump_current=1e-3)
        >>> round(pd.detect(math.pi, 0.0), 10)
        0.0005
    """

    charge_pump_current: float = 100e-6
    dead_zone_rad: float = 0.0
    current_mismatch: float = 0.0

    def __post_init__(self) -> None:
        if self.charge_pump_current <= 0:
            raise ValueError(
                f"charge_pump_current must be positive, got {self.charge_pump_current}"
            )
        if self.dead_zone_rad < 0:
            raise ValueError(
                f"dead_zone_rad cannot be negative, got {self.dead_zone_rad}"
            )

    @property
    def gain(self) -> float:
        """Detector gain Kd = I_CP / (2π) [A/rad]."""
        return self.charge_pump_current / (2.0 * math.pi)

    def detect(self, phase_ref: float, phase_vco: float) -> float:
        """Compute charge-pump output current.

        The phase error is wrapped to ``(−2π, +2π)`` to model the PFD
        reset mechanism, and accounts for dead-zone and UP/DOWN branch mismatch.

        Args:
            phase_ref: Reference phase [rad].
            phase_vco: VCO feedback phase [rad].

        Returns:
            Output current [A].

        Example:
            >>> pd = ChargePumpPD(charge_pump_current=1e-3)
            >>> round(pd.gain, 10)
            0.0001591549
        """
        delta_phi = phase_ref - phase_vco
        # Wrap to (-2π, 2π) — models PFD reset behaviour
        delta_phi = (delta_phi + math.pi) % (2.0 * math.pi) - math.pi

        # Physical dead-zone effect: gate delays prevent CP switching at tiny phase offsets
        if abs(delta_phi) <= self.dead_zone_rad:
            return 0.0

        gain = self.gain
        # UP/DOWN current mirror mismatch in silicon charge pumps
        if delta_phi > 0 and self.current_mismatch != 0.0:
            gain *= 1.0 + self.current_mismatch

        return float(gain * delta_phi)

    @property
    def linear_range_rad(self) -> float:
        """Linear operating range of the PFD [rad] = ±2π."""
        return 2.0 * math.pi

    def __repr__(self) -> str:
        return (
            f"ChargePumpPD(I_CP={self.charge_pump_current * 1e6:.1f} µA, "
            f"Kd={self.gain:.4e} A/rad)"
        )
