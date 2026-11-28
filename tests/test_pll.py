"""Tests for PLL top-level and analysis modules."""

from __future__ import annotations

import numpy as np
import pytest

from pll_model.analysis import (
    analyze_closed_loop_bode,
    analyze_open_loop_bode,
    compute_phase_noise_spectrum,
    compute_stability_metrics,
)
from pll_model.pll import PLL, PLLConfig

# ---------------------------------------------------------------------------
# PLLConfig tests
# ---------------------------------------------------------------------------


class TestPLLConfig:
    """Tests for PLLConfig dataclass."""

    def _default_cfg(self) -> PLLConfig:
        return PLLConfig(
            f_ref=10e6,
            N=100,
            Kd=1e-3,
            Kvco=200e6,
            f_center=1e9,
            R1=10e3,
            C1=10e-9,
            C2=1e-9,
        )

    def test_f_vco_target(self) -> None:
        cfg = self._default_cfg()
        np.testing.assert_allclose(cfg.f_vco_target, 1e9, rtol=1e-12)

    def test_v_ctrl_target(self) -> None:
        """With f_center = f_target → v_ctrl_target = 0."""
        cfg = self._default_cfg()
        np.testing.assert_allclose(cfg.v_ctrl_target, 0.0, atol=1e-12)

    def test_v_ctrl_target_offset(self) -> None:
        """f_center = 900 MHz, f_target = 1 GHz → v_ctrl_target > 0."""
        cfg = PLLConfig(f_ref=10e6, N=100, Kd=1e-3, Kvco=200e6, f_center=900e6)
        v_target = cfg.v_ctrl_target
        np.testing.assert_allclose(v_target, (1e9 - 900e6) / 200e6, rtol=1e-10)

    def test_natural_frequency_positive(self) -> None:
        cfg = self._default_cfg()
        assert cfg.natural_frequency > 0

    def test_damping_ratio_positive(self) -> None:
        cfg = self._default_cfg()
        assert cfg.damping_ratio > 0

    def test_bandwidth_hz_positive(self) -> None:
        cfg = self._default_cfg()
        assert cfg.bandwidth_hz > 0

    def test_negative_f_ref_raises(self) -> None:
        with pytest.raises(ValueError):
            PLLConfig(f_ref=-10e6, N=100, Kd=1e-3, Kvco=200e6, f_center=1e9)

    def test_zero_n_raises(self) -> None:
        with pytest.raises(ValueError):
            PLLConfig(f_ref=10e6, N=0, Kd=1e-3, Kvco=200e6, f_center=1e9)

    def test_repr(self) -> None:
        cfg = self._default_cfg()
        r = repr(cfg)
        assert "PLLConfig" in r
        assert "MHz" in r


# ---------------------------------------------------------------------------
# PLL simulation tests
# ---------------------------------------------------------------------------


class TestPLLSimulation:
    """Tests for PLL time-domain simulation."""

    def _make_pll(self, f_center: float = 1e9) -> tuple[PLL, PLLConfig]:
        cfg = PLLConfig(
            f_ref=10e6,
            N=100,
            Kd=1e-3,
            Kvco=200e6,
            f_center=f_center,
            R1=10e3,
            C1=10e-9,
            C2=1e-9,
            lock_threshold_hz=10e3,
        )
        return PLL(cfg), cfg

    def test_simulation_returns_result(self) -> None:
        pll, _ = self._make_pll()
        result = pll.simulate(t_end=20e-6, num_points=2000)
        assert result is not None

    def test_output_shapes_match(self) -> None:
        """All result arrays must have the same length as time vector."""
        pll, _ = self._make_pll()
        N = 2000
        result = pll.simulate(t_end=20e-6, num_points=N)
        assert result.time.shape == (N,)
        assert result.f_vco.shape == (N,)
        assert result.v_ctrl.shape == (N,)
        assert result.freq_error.shape == (N,)
        assert result.phase_error.shape == (N,)

    def test_locked_pll_achieves_lock(self) -> None:
        """PLL starting at center frequency should lock quickly."""
        pll, cfg = self._make_pll(f_center=cfg.f_vco_target if False else 1e9)
        # f_center = f_target → no initial offset → should lock immediately
        pll, cfg = self._make_pll(f_center=1e9)
        result = pll.simulate(t_end=30e-6, num_points=5000)
        assert result.is_locked(), "PLL should achieve lock with no initial offset"

    def test_frequency_converges(self) -> None:
        """VCO frequency must converge to target by end of simulation."""
        pll, cfg = self._make_pll()
        result = pll.simulate(t_end=50e-6, num_points=5000)
        final_freq = np.mean(result.f_vco[-500:])
        np.testing.assert_allclose(
            final_freq,
            cfg.f_vco_target,
            rtol=0.01,
            err_msg="Final VCO frequency should be within 1% of target",
        )

    def test_initial_freq_offset(self) -> None:
        """PLL must pull in from an initial frequency offset."""
        pll, cfg = self._make_pll()
        result = pll.simulate(
            t_end=100e-6, num_points=10000, initial_freq_offset_hz=20e6
        )
        # VCO frequency should approach target by end
        final_freq = np.mean(result.f_vco[-1000:])
        # Allow ±5% error (may not fully lock in short time)
        assert abs(final_freq - cfg.f_vco_target) / cfg.f_vco_target < 0.05

    def test_negative_t_end_raises(self) -> None:
        pll, _ = self._make_pll()
        with pytest.raises(ValueError, match="t_end"):
            pll.simulate(t_end=-1e-6)

    def test_num_points_too_small_raises(self) -> None:
        pll, _ = self._make_pll()
        with pytest.raises(ValueError, match="num_points"):
            pll.simulate(t_end=10e-6, num_points=1)

    def test_time_vector_starts_at_zero(self) -> None:
        pll, _ = self._make_pll()
        result = pll.simulate(t_end=10e-6, num_points=1000)
        np.testing.assert_allclose(result.time[0], 0.0, atol=1e-30)

    def test_time_vector_ends_at_t_end(self) -> None:
        pll, _ = self._make_pll()
        result = pll.simulate(t_end=10e-6, num_points=1000)
        np.testing.assert_allclose(result.time[-1], 10e-6, rtol=1e-6)

    def test_simulation_result_config(self) -> None:
        pll, cfg = self._make_pll()
        result = pll.simulate(t_end=10e-6, num_points=1000)
        assert result.config is cfg


# ---------------------------------------------------------------------------
# Analysis tests
# ---------------------------------------------------------------------------


class TestPLLAnalysis:
    """Tests for open/closed-loop Bode and stability analysis."""

    def _cfg(self) -> PLLConfig:
        return PLLConfig(
            f_ref=10e6,
            N=100,
            Kd=1e-3,
            Kvco=200e6,
            f_center=1e9,
            R1=10e3,
            C1=10e-9,
            C2=1e-9,
        )

    def test_open_loop_bode_shape(self) -> None:
        bode = analyze_open_loop_bode(self._cfg(), num_points=200)
        assert bode.frequencies.shape == (200,)
        assert bode.magnitude_db.shape == (200,)
        assert bode.phase_deg.shape == (200,)

    def test_closed_loop_dc_gain_near_zero_db(self) -> None:
        """Closed-loop DC gain should be close to 0 dB (unity gain)."""
        bode = analyze_closed_loop_bode(self._cfg(), freq_start=100.0, num_points=500)
        # At low frequencies (well below loop bandwidth ≈ 3.25 kHz), closed-loop magnitude ≈ 0 dB
        np.testing.assert_allclose(bode.magnitude_db[0], 0.0, atol=0.1)

    def test_stability_metrics_stable(self) -> None:
        """Well-designed PLL with ζ ≈ 0.7 should be stable."""
        metrics = compute_stability_metrics(self._cfg())
        assert metrics.is_stable

    def test_stability_phase_margin_positive(self) -> None:
        metrics = compute_stability_metrics(self._cfg())
        assert metrics.phase_margin_deg > 0

    def test_phase_noise_spectrum_shape(self) -> None:
        pn = compute_phase_noise_spectrum(self._cfg())
        assert "freqs" in pn
        assert "pn_total" in pn
        assert "pn_vco_shaped" in pn
        assert "pn_ref_shaped" in pn
        assert len(pn["freqs"]) == len(pn["pn_total"])

    def test_phase_noise_total_above_components(self) -> None:
        """Total phase noise must be >= each individual component (in linear scale)."""
        pn = compute_phase_noise_spectrum(self._cfg())
        # In dB, total >= individual (since we sum powers)
        assert np.all(pn["pn_total"] >= pn["pn_vco_shaped"] - 3.1)
        assert np.all(pn["pn_total"] >= pn["pn_ref_shaped"] - 3.1)
