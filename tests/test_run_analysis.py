from pathlib import Path

from bank_run.run_analysis import main


REQUIRED = [
    "diamond_dybvig_payoffs.csv",
    "global_games_cet1_hqla_grid.csv",
    "policy_mechanisms.csv",
    "diamond_dybvig_equilibria.png",
    "global_games_thresholds.png",
    "cet1_hqla_run_probability_heatmap.png",
]


def test_cli_writes_all_tables_and_charts(tmp_path: Path) -> None:
    rc = main(["--output-dir", str(tmp_path)])
    assert rc == 0
    for name in REQUIRED:
        path = tmp_path / name
        assert path.exists(), name
        assert path.stat().st_size > 0, name

    policy = (tmp_path / "policy_mechanisms.csv").read_text(encoding="utf-8")
    assert "deposit_insurance" in policy
    assert "suspension" in policy
    grid = (tmp_path / "global_games_cet1_hqla_grid.csv").read_text(encoding="utf-8")
    assert "theta_star" in grid
    assert "panic_run_probability" in grid
