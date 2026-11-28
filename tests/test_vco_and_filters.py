"""Tests for loop filter and VCO models."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pll_model.loop_filter import ActivePIFilter, PassiveRCFilter
from pll_model.vco import VCO


class TestPassiveRCFilter:
    """Tests for the passive RC loop filter."""

    def test_tau1(self) -> None:
        """τ1 = R1·C1."""
        lf = PassiveRCFilter(R1=10e3, C1=10e-9, C2=0.0)
        np.testing.assert_allclose(lf.tau1, 1e-4, rtol=1e-12)

    def test_tau2_with_c2(self) -> None:
        """τ2 = R1·C2."""
        lf = PassiveRCFilter(R1=10e3, C1=10e-9, C2=1e-9)
        np.testing.assert_allclose(lf.tau2, 1e-5, rtol=1e-12)

    def test_tau2_without_c2(self) -> None:
        """τ2 = 0 when C2 = 0."""
        lf = PassiveRCFilter(R1=10e3, C1=10e-9, C2=0.0)
        np.testing.assert_allclose(lf.tau2, 0.0, atol=1e-30)

    def test_zero_frequency_no_c2(self) -> None:
        """With no C2 there is no zero → ωz = ∞."""
        lf = PassiveRCFilter(R1=1e3, C1=1e-9, C2=0.0)
        assert math.isinf(lf.zero_frequency)

    def test_tf_without_c2(self) -> None:
        """H(s) = 1 / (1 + s·τ1) when C2 = 0."""
        lf = PassiveRCFilter(R1=1e3, C1=1e-9, C2=0.0)
        num, den = lf.transfer_function()
        np.testing.assert_allclose(num, [1.0])
        np.testing.assert_allclose(den, [lf.tau1, 1.0], rtol=1e-12)

    def test_tf_with_c2(self) -> None:
        """H(s) = (1 + s·τ2) / (1 + s·(τ1+τ2)) when C2 > 0."""
        lf = PassiveRCFilter(R1=10e3, C1=10e-9, C2=1e-9)
        num, den = lf.transfer_function()
        np.testing.assert_allclose(num, [lf.tau2, 1.0], rtol=1e-10)
        np.testing.assert_allclose(den, [lf.tau1 + lf.tau2, 1.0], rtol=1e-10)

    def test_negative_r1_raises(self) -> None:
        with pytest.raises(ValueError):
            PassiveRCFilter(R1=-1e3, C1=1e-9)

    def test_negative_c2_raises(self) -> None:
        with pytest.raises(ValueError):
            PassiveRCFilter(R1=1e3, C1=1e-9, C2=-1e-12)

    def test_repr(self) -> None:
        lf = PassiveRCFilter(R1=10e3, C1=10e-9, C2=1e-9)
        r = repr(lf)
        assert "PassiveRCFilter" in r
        assert "τ1" in r


class TestActivePIFilter:
    """Tests for the active PI loop filter."""

    def test_tau1(self) -> None:
        lf = ActivePIFilter(R1=10e3, R2=50e3, C1=1e-9)
        np.testing.assert_allclose(lf.tau1, 1e-5, rtol=1e-12)

    def test_tau2(self) -> None:
        lf = ActivePIFilter(R1=10e3, R2=50e3, C1=1e-9)
        np.testing.assert_allclose(lf.tau2, 5e-5, rtol=1e-12)

    def test_zero_frequency(self) -> None:
        """ωz = 1/τ2."""
        lf = ActivePIFilter(R1=10e3, R2=50e3, C1=1e-9)
        np.testing.assert_allclose(lf.zero_frequency, 1.0 / lf.tau2, rtol=1e-10)

    def test_tf_has_integrator(self) -> None:
        """Denominator must have a zero at s=0 (den[-1] = 0)."""
        lf = ActivePIFilter(R1=10e3, R2=50e3, C1=1e-9)
        _, den = lf.transfer_function()
        np.testing.assert_allclose(den[-1], 0.0, atol=1e-30)

    def test_negative_r2_raises(self) -> None:
        with pytest.raises(ValueError):
            ActivePIFilter(R1=10e3, R2=-1e3, C1=1e-9)


class TestVCO:
    """Tests for the VCO behavioral model."""

    def test_frequency_at_zero_voltage(self) -> None:
        """f(0 V) = f_center."""
        vco = VCO(f_center=1e9, kvco=100e6)
        np.testing.assert_allclose(vco.frequency(0.0), 1e9, rtol=1e-12)

    def test_frequency_linear(self) -> None:
        """f(v) = f0 + Kvco·v."""
        vco = VCO(f_center=1e9, kvco=100e6)
        np.testing.assert_allclose(vco.frequency(0.5), 1.05e9, rtol=1e-12)

    def test_frequency_negative_voltage(self) -> None:
        vco = VCO(f_center=1e9, kvco=100e6)
        np.testing.assert_allclose(vco.frequency(-0.5), 0.95e9, rtol=1e-12)

    def test_tuning_range_clamping(self) -> None:
        """Frequency must be clamped to [f_min, f_max]."""
        vco = VCO(f_center=1e9, kvco=100e6, v_ctrl_range=(-1.0, 1.0))
        np.testing.assert_allclose(vco.frequency(999.0), vco.f_max, rtol=1e-12)
        np.testing.assert_allclose(vco.frequency(-999.0), vco.f_min, rtol=1e-12)

    def test_f_min_f_max(self) -> None:
        vco = VCO(f_center=1e9, kvco=100e6, v_ctrl_range=(-1.0, 1.0))
        np.testing.assert_allclose(vco.f_min, 0.9e9, rtol=1e-12)
        np.testing.assert_allclose(vco.f_max, 1.1e9, rtol=1e-12)

    def test_tuning_range_hz(self) -> None:
        vco = VCO(f_center=1e9, kvco=100e6, v_ctrl_range=(-1.0, 1.0))
        np.testing.assert_allclose(vco.tuning_range_hz, 200e6, rtol=1e-12)

    def test_kvco_rad(self) -> None:
        """Kvco_rad = 2π·Kvco."""
        vco = VCO(f_center=1e9, kvco=100e6)
        np.testing.assert_allclose(vco.kvco_rad, 2 * math.pi * 100e6, rtol=1e-10)

    def test_phase_at_time_zero(self) -> None:
        vco = VCO(f_center=1e9, kvco=100e6)
        np.testing.assert_allclose(vco.phase_at_time(0.0), 0.0, atol=1e-30)

    def test_phase_at_time_cw(self) -> None:
        """Phase at t=1µs with no control = 2π·f0·t."""
        vco = VCO(f_center=1e9, kvco=100e6)
        t = 1e-6
        expected = 2 * math.pi * 1e9 * t
        np.testing.assert_allclose(vco.phase_at_time(t, 0.0), expected, rtol=1e-10)

    def test_integrate_phase_shape(self) -> None:
        """integrate_phase output shape matches input."""
        vco = VCO(f_center=1e9, kvco=100e6)
        t = np.linspace(0, 1e-6, 1000)
        v = np.zeros(1000)
        phi = vco.integrate_phase(t, v)
        assert phi.shape == t.shape

    def test_frequency_array(self) -> None:
        vco = VCO(f_center=1e9, kvco=100e6)
        v = np.array([0.0, 0.5, 1.0])
        f = vco.frequency_array(v)
        np.testing.assert_allclose(f, [1e9, 1.05e9, 1.1e9], rtol=1e-12)

    def test_negative_f_center_raises(self) -> None:
        with pytest.raises(ValueError):
            VCO(f_center=-1e9, kvco=100e6)

    def test_negative_kvco_raises(self) -> None:
        with pytest.raises(ValueError):
            VCO(f_center=1e9, kvco=-100e6)

    def test_invalid_v_ctrl_range_raises(self) -> None:
        with pytest.raises(ValueError):
            VCO(f_center=1e9, kvco=100e6, v_ctrl_range=(1.0, -1.0))

    def test_phase_noise_model(self) -> None:
        """Phase noise at 1 MHz must equal the specified value."""
        vco = VCO(f_center=1e9, kvco=100e6, phase_noise_dbc=-120.0)
        pn = vco.phase_noise_power(1e6)
        np.testing.assert_allclose(pn, -120.0, atol=1e-6)

    def test_phase_noise_roll_off(self) -> None:
        """Phase noise at 10 MHz must be 20 dB lower than at 1 MHz."""
        vco = VCO(f_center=1e9, kvco=100e6, phase_noise_dbc=-120.0)
        pn_1mhz = vco.phase_noise_power(1e6)
        pn_10mhz = vco.phase_noise_power(10e6)
        np.testing.assert_allclose(pn_1mhz - pn_10mhz, 20.0, atol=1e-3)

    def test_repr(self) -> None:
        vco = VCO(f_center=1e9, kvco=100e6)
        r = repr(vco)
        assert "GHz" in r
        assert "MHz/V" in r
