"""Diamond-Dybvig (1983) maturity transformation with CET1 and HQLA buffers.

A unit mass of depositors funds a bank together with equity holders. Fraction
``lam`` of depositors are impatient and consume at date 1. The remaining
patient depositors may withdraw at date 1 or wait until date 2. Assets equal
1: equity is the CET1 ratio ``e``, deposits are ``1 - e``, HQLA is the liquid
reserve ratio ``h``, and the residual ``1 - h`` is invested in an illiquid
loan book with date-2 gross return ``R > 1`` and date-1 liquidation value
``L < 1``.

The demand-deposit contract pays ``r1`` per unit of deposit on demand at
date 1 and ``r2 > r1`` if the depositor waits and the bank remains solvent.
Equity is first-loss at date 2. Early withdrawals are paid by sequential
service: HQLA is used first, then loans are liquidated at ``L``. If the cash
needed to honour all date-1 claims exceeds ``h + L(1-h)``, the bank fails and
depositors are served in random order.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

Mechanism = Literal["baseline", "deposit_insurance", "suspension"]


@dataclass(frozen=True)
class BankParams:
    """Balance-sheet and contract parameters for the two-period bank."""

    lam: float = 0.40
    """Share of impatient depositors who consume at date 1."""

    e: float = 0.08
    """CET1 capital as a fraction of assets."""

    h: float = 0.18
    """HQLA / liquid-reserve ratio as a fraction of assets."""

    R: float = 1.50
    """Gross date-2 return on the illiquid loan book."""

    L: float = 0.65
    """Date-1 liquidation value of the illiquid loan book."""

    r1: float = 1.00
    """Early withdrawal payment per unit of deposit."""

    r2: float = 1.15
    """Late contractual payment per unit of deposit if the bank is solvent."""

    assets: float = 1.00
    """Total assets. The default normalisation is a unit balance sheet."""

    def __post_init__(self) -> None:
        if not 0.0 < self.lam < 1.0:
            raise ValueError("lam must lie in (0, 1)")
        if not 0.0 <= self.e < 1.0:
            raise ValueError("e must lie in [0, 1)")
        if not 0.0 <= self.h <= 1.0:
            raise ValueError("h must lie in [0, 1]")
        if self.R <= 0.0:
            raise ValueError("R must be positive")
        if not 0.0 < self.L <= 1.0:
            raise ValueError("L must lie in (0, 1]")
        if self.r1 <= 0.0 or self.r2 <= self.r1:
            raise ValueError("require r2 > r1 > 0")
        if self.assets <= 0.0:
            raise ValueError("assets must be positive")

    @property
    def deposits(self) -> float:
        return (1.0 - self.e) * self.assets

    @property
    def hqla(self) -> float:
        return self.h * self.assets

    @property
    def loans(self) -> float:
        return (1.0 - self.h) * self.assets

    @property
    def c1(self) -> float:
        """Date-1 cash promised to one depositor."""
        return self.r1 * self.deposits

    @property
    def c2(self) -> float:
        """Date-2 contractual claim of one depositor."""
        return self.r2 * self.deposits

    @property
    def cash_max(self) -> float:
        """Maximum date-1 cash if the entire loan book is liquidated."""
        return self.hqla + self.L * self.loans


@dataclass(frozen=True)
class PayoffResult:
    n: float
    u_run: float
    u_wait: float
    failed_date1: bool
    cash_max: float
    date2_assets: float
    loans_liquidated: float
    mechanism: Mechanism


@dataclass(frozen=True)
class EquilibriumReport:
    params: BankParams
    mechanism: Mechanism
    n_star: float | None
    wait_dominates_at_lambda: bool
    run_dominates_at_one: bool
    good_equilibrium: bool
    panic_equilibrium: bool
    u_wait_lambda: float
    u_run_lambda: float
    u_wait_one: float
    u_run_one: float


def _as_1d(n: float | np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.asarray(n, dtype=float)
    scalar = arr.ndim == 0
    return np.atleast_1d(arr), scalar


def sequential_service_payoffs(
    n: float | np.ndarray,
    params: BankParams,
    mechanism: Mechanism = "baseline",
) -> PayoffResult | dict[str, np.ndarray]:
    """Patient-depositor payoffs from running or waiting at withdrawal mass ``n``.

    ``n`` is the fraction of the unit depositor mass that seeks cash at date 1.
    Under sequential service a runner receives ``c1`` if the bank can meet all
    date-1 claims and otherwise receives the fair share ``cash_max / n``. A
    waiter receives the contractual ``c2`` when date-2 assets cover remaining
    claims, a pro-rata share of residual assets after equity is wiped out, or
    zero if the bank has already failed at date 1.
    """
    n_arr, scalar = _as_1d(n)
    n_arr = np.clip(n_arr, 0.0, 1.0)

    if mechanism == "suspension":
        # Convertibility is suspended once withdrawals reach the impatient
        # share. Extra patient runners are forced to wait until date 2, so
        # the resource path is the no-run path n = lam.
        n_eff = np.minimum(n_arr, params.lam)
        raw = _baseline_payoffs(n_eff, params)
        # After suspension, a patient depositor who tried to run is paid at
        # date 2 on the suspended path, so running no longer front-runs waiters.
        u_wait = raw["u_wait"]
        u_run = np.where(n_arr > params.lam + 1e-15, u_wait, raw["u_run"])
        result = {
            "n": n_arr,
            "u_run": u_run,
            "u_wait": u_wait,
            "failed_date1": raw["failed_date1"],
            "cash_max": raw["cash_max"],
            "date2_assets": raw["date2_assets"],
            "loans_liquidated": raw["loans_liquidated"],
        }
    elif mechanism == "deposit_insurance":
        raw = _baseline_payoffs(n_arr, params)
        # Full insurance pays the contractual claim in every state. Waiting
        # remains weakly better because r2 > r1 and insurance also covers
        # the late claim if the bank fails.
        result = {
            "n": n_arr,
            "u_run": np.full_like(n_arr, params.c1),
            "u_wait": np.full_like(n_arr, params.c2),
            "failed_date1": raw["failed_date1"],
            "cash_max": raw["cash_max"],
            "date2_assets": raw["date2_assets"],
            "loans_liquidated": raw["loans_liquidated"],
        }
    elif mechanism == "baseline":
        result = _baseline_payoffs(n_arr, params)
        result["n"] = n_arr
    else:
        raise ValueError(f"unknown mechanism: {mechanism}")

    if not scalar:
        return result

    return PayoffResult(
        n=float(result["n"][0]),
        u_run=float(result["u_run"][0]),
        u_wait=float(result["u_wait"][0]),
        failed_date1=bool(result["failed_date1"][0]),
        cash_max=float(np.asarray(result["cash_max"]).reshape(-1)[0]),
        date2_assets=float(result["date2_assets"][0]),
        loans_liquidated=float(result["loans_liquidated"][0]),
        mechanism=mechanism,
    )


def _baseline_payoffs(n_arr: np.ndarray, params: BankParams) -> dict[str, np.ndarray]:
    c1 = params.c1
    c2 = params.c2
    hqla = params.hqla
    loans = params.loans
    cash_max = params.cash_max
    need = n_arr * c1
    failed = need > cash_max + 1e-14

    hqla_left = np.where(need <= hqla, hqla - need, 0.0)
    loans_liquidated = np.where(
        need <= hqla,
        0.0,
        np.minimum(loans, (need - hqla) / params.L),
    )
    loans_left = np.maximum(loans - loans_liquidated, 0.0)
    date2_assets = hqla_left * 1.0 + loans_left * params.R
    date2_assets = np.where(failed, 0.0, date2_assets)
    loans_liquidated = np.where(failed, loans, loans_liquidated)

    u_run = np.where(failed, cash_max / np.maximum(n_arr, 1e-15), c1)

    n_wait = np.clip(n_arr, 0.0, 1.0 - 1e-12)
    remaining_claim = (1.0 - n_wait) * c2
    solvent_wait = date2_assets >= remaining_claim - 1e-14
    u_wait_open = np.where(
        solvent_wait,
        c2,
        date2_assets / np.maximum(1.0 - n_wait, 1e-15),
    )
    # At n = 1 every depositor has already demanded cash, so a waiter who
    # stayed behind after a completed withdrawal wave receives nothing.
    u_wait = np.where(failed | (n_arr >= 1.0 - 1e-14), 0.0, u_wait_open)

    return {
        "u_run": u_run,
        "u_wait": u_wait,
        "failed_date1": failed,
        "cash_max": np.full_like(n_arr, cash_max),
        "date2_assets": date2_assets,
        "loans_liquidated": loans_liquidated,
    }


def payoff_schedule(
    params: BankParams,
    n_grid: np.ndarray | None = None,
    mechanism: Mechanism = "baseline",
) -> dict[str, np.ndarray]:
    if n_grid is None:
        n_grid = np.linspace(0.0, 1.0, 501)
    pay = sequential_service_payoffs(n_grid, params, mechanism=mechanism)
    assert isinstance(pay, dict)
    return pay


def critical_run_mass(
    params: BankParams,
    mechanism: Mechanism = "baseline",
    n_grid: np.ndarray | None = None,
) -> float | None:
    """Smallest withdrawal mass at which waiting no longer beats running.

    Returns ``None`` when waiting weakly dominates running on the whole grid,
    which is the relevant case once insurance or suspension is in place.
    """
    if n_grid is None:
        n_grid = np.linspace(0.0, 1.0, 2001)
    pay = sequential_service_payoffs(n_grid, params, mechanism=mechanism)
    assert isinstance(pay, dict)
    delta = pay["u_wait"] - pay["u_run"]
    dominated = np.where(delta < -1e-12)[0]
    if dominated.size == 0:
        return None
    idx = int(dominated[0])
    if idx == 0:
        return float(n_grid[0])
    # Linear interpolation at the first sign change of the payoff gap.
    n0, n1 = float(n_grid[idx - 1]), float(n_grid[idx])
    d0, d1 = float(delta[idx - 1]), float(delta[idx])
    if d0 == d1:
        return n1
    weight = d0 / (d0 - d1)
    return n0 + weight * (n1 - n0)


def analyze_equilibria(
    params: BankParams | None = None,
    mechanism: Mechanism = "baseline",
) -> EquilibriumReport:
    """Classify the good and panic Nash equilibria of the patient game."""
    params = params or BankParams()
    at_lam = sequential_service_payoffs(params.lam, params, mechanism=mechanism)
    at_one = sequential_service_payoffs(1.0, params, mechanism=mechanism)
    assert isinstance(at_lam, PayoffResult)
    assert isinstance(at_one, PayoffResult)

    wait_at_lam = at_lam.u_wait > at_lam.u_run + 1e-12
    run_at_one = at_one.u_run > at_one.u_wait + 1e-12
    # Good equilibrium: only impatient depositors withdraw, and a patient
    # depositor prefers to wait. Panic equilibrium: everyone withdraws, and
    # a patient depositor prefers to run.
    good = wait_at_lam
    panic = run_at_one
    return EquilibriumReport(
        params=params,
        mechanism=mechanism,
        n_star=critical_run_mass(params, mechanism=mechanism),
        wait_dominates_at_lambda=wait_at_lam,
        run_dominates_at_one=run_at_one,
        good_equilibrium=good,
        panic_equilibrium=panic,
        u_wait_lambda=at_lam.u_wait,
        u_run_lambda=at_lam.u_run,
        u_wait_one=at_one.u_wait,
        u_run_one=at_one.u_run,
    )


def with_buffers(params: BankParams, *, e: float | None = None, h: float | None = None) -> BankParams:
    updates = {}
    if e is not None:
        updates["e"] = e
    if h is not None:
        updates["h"] = h
    return replace(params, **updates)
