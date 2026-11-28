"""Tests for phase detector models."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pll_model.phase_detector import ChargePumpPD, MultiplierPD, XorPD


class TestXorPD:
    """Tests for XOR phase detector."""

    def test_gain_formula(self) -> None:
        """Kd = V_dd / π."""
        pd = XorPD(v_dd=1.8)
        np.testing.assert_allclose(pd.gain, 1.8 / math.pi, rtol=1e-10)

    def test_zero_phase_error_output(self) -> None:
        """Zero phase error → zero output for XOR PD."""
        pd = XorPD(v_dd=1.8)
        v = pd.detect(0.0, 0.0)
        np.testing.assert_allclose(v, 0.0, atol=1e-12)

    def test_half_pi_error(self) -> None:
        """π/2 error → V_dd / 2."""
        pd = XorPD(v_dd=1.8)
        v = pd.detect(math.pi / 2, 0.0)
        np.testing.assert_allclose(v, 1.8 / 2, rtol=1e-6)

    def test_pi_error_max(self) -> None:
        """π error → V_dd (maximum)."""
        pd = XorPD(v_dd=1.8)
        v = pd.detect(math.pi, 0.0)
        np.testing.assert_allclose(v, 1.8, rtol=1e-6)

    def test_output_clamped(self) -> None:
        """Output must never exceed V_dd."""
        pd = XorPD(v_dd=3.3)
        for phi_err in np.linspace(0, 2 * math.pi, 200):
            v = pd.detect(phi_err, 0.0)
            assert 0.0 <= v <= 3.3 + 1e-9

    def test_negative_v_dd_raises(self) -> None:
        with pytest.raises(ValueError):
            XorPD(v_dd=-1.0)

    def test_repr(self) -> None:
        pd = XorPD(v_dd=1.8)
        assert "XorPD" in repr(pd)
        assert "V/rad" in repr(pd)

    def test_detect_array(self) -> None:
        """Array version must match elementwise detect."""
        pd = XorPD(v_dd=1.8)
        phi_ref = np.array([0.0, math.pi / 4, math.pi / 2])
        phi_vco = np.zeros(3)
        result = pd.detect_array(phi_ref, phi_vco)
        expected = np.array([pd.detect(r, v) for r, v in zip(phi_ref, phi_vco)])
        np.testing.assert_allclose(result, expected)


class TestMultiplierPD:
    """Tests for analog multiplier phase detector."""

    def test_gain_formula(self) -> None:
        """Kd = A·Km/2."""
        pd = MultiplierPD(amplitude=1.0, multiplier_gain=1.0)
        np.testing.assert_allclose(pd.gain, 0.5, rtol=1e-10)

    def test_zero_error_zero_output(self) -> None:
        """sin(0) = 0 → zero output."""
        pd = MultiplierPD(amplitude=1.0)
        np.testing.assert_allclose(pd.detect(0.0, 0.0), 0.0, atol=1e-12)

    def test_pi_over_2_error_max(self) -> None:
        """π/2 error → maximum output = Kd."""
        pd = MultiplierPD(amplitude=2.0)
        v = pd.detect(math.pi / 2, 0.0)
        np.testing.assert_allclose(v, pd.gain, rtol=1e-9)

    def test_sinusoidal_characteristic(self) -> None:
        """Output must follow Kd·sin(Δφ)."""
        pd = MultiplierPD(amplitude=1.0)
        for phi in np.linspace(-math.pi, math.pi, 50):
            expected = pd.gain * math.sin(phi)
            np.testing.assert_allclose(pd.detect(phi, 0.0), expected, rtol=1e-9)

    def test_negative_amplitude_raises(self) -> None:
        with pytest.raises(ValueError):
            MultiplierPD(amplitude=-1.0)


class TestChargePumpPD:
    """Tests for charge-pump PFD."""

    def test_gain_formula(self) -> None:
        """Kd = I_CP / (2π)."""
        pd = ChargePumpPD(charge_pump_current=1e-3)
        np.testing.assert_allclose(pd.gain, 1e-3 / (2 * math.pi), rtol=1e-10)

    def test_zero_error_zero_output(self) -> None:
        pd = ChargePumpPD(charge_pump_current=100e-6)
        np.testing.assert_allclose(pd.detect(0.0, 0.0), 0.0, atol=1e-15)

    def test_positive_phase_error(self) -> None:
        """Positive phase error → positive current."""
        pd = ChargePumpPD(charge_pump_current=1e-3)
        i_out = pd.detect(0.1, 0.0)
        assert i_out > 0.0

    def test_negative_phase_error(self) -> None:
        """Negative phase error → negative current."""
        pd = ChargePumpPD(charge_pump_current=1e-3)
        i_out = pd.detect(0.0, 0.1)
        assert i_out < 0.0

    def test_linear_range(self) -> None:
        """Linear range must be ±2π."""
        pd = ChargePumpPD()
        np.testing.assert_allclose(pd.linear_range_rad, 2 * math.pi, rtol=1e-10)

    def test_repr(self) -> None:
        pd = ChargePumpPD(charge_pump_current=1e-3)
        assert "ChargePumpPD" in repr(pd)
        assert "µA" in repr(pd)

    def test_negative_current_raises(self) -> None:
        with pytest.raises(ValueError):
            ChargePumpPD(charge_pump_current=-1e-3)

    @pytest.mark.parametrize("delta_phi", [0.1, 0.5, 1.0, -0.3, -1.0])
    def test_proportional_to_phase_error(self, delta_phi: float) -> None:
        """Output must be proportional to Δφ in linear range."""
        pd = ChargePumpPD(charge_pump_current=1e-3)
        expected = pd.gain * delta_phi
        np.testing.assert_allclose(pd.detect(delta_phi, 0.0), expected, rtol=1e-6)

    def test_dead_zone_suppresses_small_errors(self) -> None:
        """Phase error within dead zone threshold should produce zero current."""
        pd = ChargePumpPD(charge_pump_current=1e-3, dead_zone_rad=0.05)
        # Inside dead zone
        assert pd.detect(0.02, 0.0) == 0.0
        assert pd.detect(-0.04, 0.0) == 0.0
        # Outside dead zone
        assert pd.detect(0.1, 0.0) > 0.0

    def test_negative_dead_zone_raises(self) -> None:
        with pytest.raises(ValueError, match="dead_zone_rad"):
            ChargePumpPD(dead_zone_rad=-0.1)

    def test_current_mismatch(self) -> None:
        """UP branch mismatch must scale positive phase error current."""
        pd_ideal = ChargePumpPD(charge_pump_current=1e-3, current_mismatch=0.0)
        pd_mismatch = ChargePumpPD(charge_pump_current=1e-3, current_mismatch=0.05)

        # Positive error (UP pulse) has 5% higher current
        i_ideal = pd_ideal.detect(0.5, 0.0)
        i_mismatch = pd_mismatch.detect(0.5, 0.0)
        np.testing.assert_allclose(i_mismatch, i_ideal * 1.05, rtol=1e-6)

        # Negative error (DOWN pulse) unaffected
        assert pd_mismatch.detect(-0.5, 0.0) == pd_ideal.detect(-0.5, 0.0)
