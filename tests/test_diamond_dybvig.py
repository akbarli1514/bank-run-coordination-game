import numpy as np
import pytest

from bank_run.diamond_dybvig import (
    BankParams,
    analyze_equilibria,
    sequential_service_payoffs,
)


@pytest.fixture
def params() -> BankParams:
    return BankParams()


def test_multiple_equilibria_exist(params: BankParams) -> None:
    at_lam = sequential_service_payoffs(params.lam, params)
    at_one = sequential_service_payoffs(1.0, params)
    assert at_lam.u_wait > at_lam.u_run
    assert at_one.u_run > at_one.u_wait

    report = analyze_equilibria(params)
    assert report.good_equilibrium
    assert report.panic_equilibrium
    assert report.n_star is not None
    assert params.lam < report.n_star < 1.0


def test_waiting_payoff_falls_once_fire_sales_start(params: BankParams) -> None:
    schedule_n = np.array([params.lam, 0.70, 1.0])
    pay = sequential_service_payoffs(schedule_n, params)
    assert pay["u_wait"][0] > pay["u_run"][0]
    assert pay["u_wait"][-1] < pay["u_run"][-1]


@pytest.mark.parametrize("mechanism", ["deposit_insurance", "suspension"])
def test_policy_mechanisms_eliminate_panic(params: BankParams, mechanism: str) -> None:
    report = analyze_equilibria(params, mechanism=mechanism)
    assert report.good_equilibrium
    assert not report.panic_equilibrium
    at_one = sequential_service_payoffs(1.0, params, mechanism=mechanism)
    assert at_one.u_wait >= at_one.u_run - 1e-12


def test_cet1_and_hqla_raise_date1_liquidity() -> None:
    weak = BankParams(e=0.04, h=0.05)
    strong = BankParams(e=0.16, h=0.35)
    assert strong.cash_max > weak.cash_max
    assert strong.c1 < weak.c1
