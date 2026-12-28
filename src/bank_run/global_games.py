"""Goldstein-Pauzner (2005) global-games bank runs with CET1 and HQLA.

The loan-book fundamental ``theta`` is drawn from the uniform prior on
``[0, 1]``. Each depositor observes a private signal ``x_i = theta + eps_i``
with vanishing noise. Date-2 loan returns and date-1 liquidation values both
rise with ``theta``:

    R(theta) = R_min + theta * (R_max - R_min)
    L(theta) = L_min + theta * (L_max - L_min)

As the signal noise vanishes, the unique equilibrium is a threshold rule:
withdraw if and only if ``theta < theta_star``. At the threshold the
Laplacian property applies, so the posterior over the withdrawal fraction
``n`` is uniform on ``[0, 1]`` and ``theta_star`` solves

    integral_0^1 [u_wait(theta_star, n) - u_run(theta_star, n)] dn = 0.

Complete-information dominance regions sit on either side of the
coordination window:

* ``theta < theta_low``: fundamental insolvency. Even the no-panic path
  ``n = lam`` leaves a patient depositor better off running.
* ``theta > theta_high``: fundamental safety. Waiting is optimal for every
  withdrawal mass, so a panic cannot be self-fulfilling.
* ``theta_low <= theta < theta_star``: panic-driven run. The bank is
  fundamentally able to serve the impatient withdrawals, but the unique
  global-games threshold still selects a run.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import trapezoid

from bank_run.diamond_dybvig import BankParams, sequential_service_payoffs


@dataclass(frozen=True)
class GlobalGamesParams:
    """Primitives for the incomplete-information run game."""

    lam: float = 0.40
    e: float = 0.08
    h: float = 0.20
    r1: float = 1.00
    r2: float = 1.12
    R_min: float = 0.85
    R_max: float = 1.80
    L_min: float = 0.50
    L_max: float = 0.98
    n_quad: int = 2001
    assets: float = 1.00

    def __post_init__(self) -> None:
        if not 0.0 <= self.R_min < self.R_max:
            raise ValueError("require 0 <= R_min < R_max")
        if not 0.0 < self.L_min < self.L_max < 1.0:
            raise ValueError("require 0 < L_min < L_max < 1")
        if self.n_quad < 101:
            raise ValueError("n_quad must be at least 101")

    def R(self, theta: float) -> float:
        return self.R_min + float(theta) * (self.R_max - self.R_min)

    def L(self, theta: float) -> float:
        return self.L_min + float(theta) * (self.L_max - self.L_min)

    def bank_params(self, theta: float) -> BankParams:
        theta_c = float(np.clip(theta, 0.0, 1.0))
        return BankParams(
            lam=self.lam,
            e=self.e,
            h=self.h,
            R=self.R(theta_c),
            L=self.L(theta_c),
            r1=self.r1,
            r2=self.r2,
            assets=self.assets,
        )

    def with_buffers(self, *, e: float | None = None, h: float | None = None) -> GlobalGamesParams:
        updates = {}
        if e is not None:
            updates["e"] = e
        if h is not None:
            updates["h"] = h
        return replace(self, **updates)


@dataclass(frozen=True)
class ThresholdSolution:
    theta_star: float
    theta_low: float
    theta_high: float
    laplacian_residual: float
    panic_run_probability: float
    total_run_probability: float
    expected_fire_sale_loss: float
    e: float
    h: float


def _n_grid(params: GlobalGamesParams) -> np.ndarray:
    return np.linspace(0.0, 1.0, params.n_quad)


def payoff_gap(theta: float, n: float | np.ndarray, params: GlobalGamesParams) -> np.ndarray:
    """``u_wait(theta, n) - u_run(theta, n)`` for a patient depositor."""
    bank = params.bank_params(theta)
    pay = sequential_service_payoffs(n, bank, mechanism="baseline")
    if isinstance(pay, dict):
        return pay["u_wait"] - pay["u_run"]
    return np.asarray(pay.u_wait - pay.u_run)


def laplacian_residual(theta: float, params: GlobalGamesParams) -> float:
    """Integral of the waiting-minus-running gap under the uniform Laplacian belief."""
    n_grid = _n_grid(params)
    gap = payoff_gap(theta, n_grid, params)
    return float(trapezoid(gap, n_grid))


def _bisect_zero(fn, lo: float, hi: float, tol: float = 1e-12, max_iter: int = 80) -> float:
    flo = fn(lo)
    fhi = fn(hi)
    if flo == 0.0:
        return lo
    if fhi == 0.0:
        return hi
    if flo * fhi > 0.0:
        raise ValueError("root is not bracketed")
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        fmid = fn(mid)
        if abs(fmid) < tol or (hi - lo) < tol:
            return mid
        if flo * fmid <= 0.0:
            hi, fhi = mid, fmid
        else:
            lo, flo = mid, fmid
    return 0.5 * (lo + hi)


def theta_low(params: GlobalGamesParams) -> float:
    """Fundamental-insolvency cutoff: waiting fails even at ``n = lam``."""

    def gap_at_lam(theta: float) -> float:
        return float(np.asarray(payoff_gap(theta, params.lam, params)).reshape(-1)[0])

    g0 = gap_at_lam(0.0)
    g1 = gap_at_lam(1.0)
    if g0 >= 0.0:
        return 0.0
    if g1 < 0.0:
        return 1.0
    return _bisect_zero(gap_at_lam, 0.0, 1.0)


def theta_high(params: GlobalGamesParams) -> float:
    """Fundamental-safety cutoff: waiting dominates for every withdrawal mass."""
    n_grid = np.linspace(0.0, 1.0 - 1e-9, max(params.n_quad, 1001))

    def min_gap(theta: float) -> float:
        return float(np.min(payoff_gap(theta, n_grid, params)))

    m0 = min_gap(0.0)
    m1 = min_gap(1.0)
    if m0 >= 0.0:
        return 0.0
    if m1 < 0.0:
        return 1.0
    return _bisect_zero(min_gap, 0.0, 1.0)


def dominance_thresholds(params: GlobalGamesParams | None = None) -> tuple[float, float]:
    params = params or GlobalGamesParams()
    return theta_low(params), theta_high(params)


def solve_run_threshold(params: GlobalGamesParams | None = None) -> ThresholdSolution:
    """Solve the unique global-games threshold and implied run probabilities."""
    params = params or GlobalGamesParams()
    low = theta_low(params)
    high = theta_high(params)

    def residual(theta: float) -> float:
        return laplacian_residual(theta, params)

    r0 = residual(0.0)
    r1 = residual(1.0)
    if r0 >= 0.0:
        star = 0.0
    elif r1 <= 0.0:
        star = 1.0
    else:
        star = _bisect_zero(residual, 0.0, 1.0)

    panic = max(star - low, 0.0)
    total = star
    fire_sale = expected_fire_sale_loss(params, star)
    return ThresholdSolution(
        theta_star=star,
        theta_low=low,
        theta_high=high,
        laplacian_residual=residual(star),
        panic_run_probability=panic,
        total_run_probability=total,
        expected_fire_sale_loss=fire_sale,
        e=params.e,
        h=params.h,
    )


def fire_sale_loss(theta: float, n: float, params: GlobalGamesParams) -> float:
    """Opportunity loss from liquidating loans at L(theta) instead of holding to R(theta)."""
    bank = params.bank_params(theta)
    pay = sequential_service_payoffs(n, bank, mechanism="baseline")
    assert not isinstance(pay, dict)
    return float(pay.loans_liquidated * (bank.R - bank.L))


def expected_fire_sale_loss(
    params: GlobalGamesParams,
    theta_star: float,
    n_theta: int = 401,
) -> float:
    """Expected fire-sale loss under the threshold equilibrium and a uniform prior.

    Below ``theta_star`` every depositor runs, so ``n = 1``. At or above the
    threshold only impatient depositors withdraw, so ``n = lam``.
    """
    thetas = np.linspace(0.0, 1.0, n_theta)
    losses = np.empty_like(thetas)
    for i, theta in enumerate(thetas):
        n = 1.0 if theta < theta_star else params.lam
        losses[i] = fire_sale_loss(float(theta), n, params)
    return float(trapezoid(losses, thetas))


def comparative_statics_grid(
    params: GlobalGamesParams | None = None,
    e_grid: np.ndarray | None = None,
    h_grid: np.ndarray | None = None,
) -> list[ThresholdSolution]:
    """Sweep CET1 and HQLA buffers and solve the threshold at each node."""
    params = params or GlobalGamesParams()
    if e_grid is None:
        e_grid = np.round(np.linspace(0.04, 0.16, 13), 10)
    if h_grid is None:
        h_grid = np.round(np.linspace(0.05, 0.35, 13), 10)
    rows: list[ThresholdSolution] = []
    for e in e_grid:
        for h in h_grid:
            rows.append(solve_run_threshold(params.with_buffers(e=float(e), h=float(h))))
    return rows
