import numpy as np

from bank_run.global_games import (
    GlobalGamesParams,
    laplacian_residual,
    solve_run_threshold,
)


def test_threshold_ordering_and_laplacian_residual() -> None:
    params = GlobalGamesParams()
    sol = solve_run_threshold(params)
    assert sol.theta_low < sol.theta_star < sol.theta_high
    assert abs(sol.laplacian_residual) < 1e-8
    assert abs(laplacian_residual(sol.theta_star, params)) < 1e-8
    assert 0.0 < sol.panic_run_probability < sol.total_run_probability < 1.0


def test_higher_cet1_strictly_reduces_threshold_and_run_probability() -> None:
    base = GlobalGamesParams(h=0.20)
    e_grid = np.linspace(0.04, 0.16, 7)
    stars = []
    totals = []
    for e in e_grid:
        sol = solve_run_threshold(base.with_buffers(e=float(e)))
        stars.append(sol.theta_star)
        totals.append(sol.total_run_probability)
        assert sol.theta_low < sol.theta_star < sol.theta_high
        assert abs(sol.laplacian_residual) < 1e-8
    assert np.all(np.diff(stars) < 0.0)
    assert np.all(np.diff(totals) < 0.0)


def test_higher_hqla_strictly_reduces_threshold_and_run_probability() -> None:
    base = GlobalGamesParams(e=0.08)
    h_grid = np.linspace(0.05, 0.35, 7)
    stars = []
    totals = []
    for h in h_grid:
        sol = solve_run_threshold(base.with_buffers(h=float(h)))
        stars.append(sol.theta_star)
        totals.append(sol.total_run_probability)
        assert sol.theta_low < sol.theta_star < sol.theta_high
        assert abs(sol.laplacian_residual) < 1e-8
    assert np.all(np.diff(stars) < 0.0)
    assert np.all(np.diff(totals) < 0.0)
