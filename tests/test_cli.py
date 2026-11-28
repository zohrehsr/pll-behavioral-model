"""Tests for the PLL CLI tool (pll-sim)."""

from __future__ import annotations

import pytest

from pll_model.cli import main


class TestCLI:
    def test_cli_help(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exc:
            main(["--help"])
        assert exc.value.code == 0
        captured = capsys.readouterr()
        assert "Phase-Locked Loop (PLL)" in captured.out

    def test_cli_simulate(self, tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
        csv_file = tmp_path / "sim.csv"
        main(
            [
                "simulate",
                "--f-ref",
                "10e6",
                "-N",
                "100",
                "--t-end",
                "20e-6",
                "--num-points",
                "1000",
                "--no-plot",
                "--export",
                str(csv_file),
            ]
        )
        assert csv_file.exists()
        content = csv_file.read_text()
        assert "time_s,f_vco_hz" in content
        captured = capsys.readouterr()
        assert "Simulation complete." in captured.out

    def test_cli_analyze(self, tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
        csv_file = tmp_path / "bode.csv"
        main(
            [
                "analyze",
                "--f-ref",
                "10e6",
                "-N",
                "100",
                "--no-plot",
                "--export",
                str(csv_file),
            ]
        )
        assert csv_file.exists()
        content = csv_file.read_text()
        assert "freq_hz,ol_mag_db" in content
        captured = capsys.readouterr()
        assert "Analysis complete." in captured.out
