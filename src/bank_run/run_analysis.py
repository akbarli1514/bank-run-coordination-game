"""CLI that writes reproducible bank-run tables and publication charts."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bank_run.diamond_dybvig import (
    BankParams,
    analyze_equilibria,
    payoff_schedule,
)
from bank_run.global_games import (
    GlobalGamesParams,
    comparative_statics_grid,
    solve_run_threshold,
)

# Colour-blind friendly palette used in all three figures.
NAVY = "#1f4e79"
CRIMSON = "#b23a48"
TEAL = "#2a6f6f"
GOLD = "#c48a2a"
SLATE = "#4a4a4a"
PALE = "#e8eef4"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
        }
    )


def build_diamond_dybvig_table(params: BankParams) -> pd.DataFrame:
    n_grid = np.linspace(0.0, 1.0, 501)
    frames = []
    for mechanism in ("baseline", "deposit_insurance", "suspension"):
        pay = payoff_schedule(params, n_grid=n_grid, mechanism=mechanism)
        frames.append(
            pd.DataFrame(
                {
                    "mechanism": mechanism,
                    "n": pay["n"],
                    "u_run": pay["u_run"],
                    "u_wait": pay["u_wait"],
                    "wait_minus_run": pay["u_wait"] - pay["u_run"],
                    "failed_date1": pay["failed_date1"].astype(int),
                    "date2_assets": pay["date2_assets"],
                    "loans_liquidated": pay["loans_liquidated"],
                    "cash_max": pay["cash_max"],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def build_policy_table(params: BankParams) -> pd.DataFrame:
    rows = []
    for mechanism in ("baseline", "deposit_insurance", "suspension"):
        report = analyze_equilibria(params, mechanism=mechanism)
        rows.append(
            {
                "mechanism": mechanism,
                "lam": params.lam,
                "e": params.e,
                "h": params.h,
                "R": params.R,
                "L": params.L,
                "r1": params.r1,
                "r2": params.r2,
                "n_star": report.n_star,
                "u_wait_lambda": report.u_wait_lambda,
                "u_run_lambda": report.u_run_lambda,
                "u_wait_one": report.u_wait_one,
                "u_run_one": report.u_run_one,
                "good_equilibrium": int(report.good_equilibrium),
                "panic_equilibrium": int(report.panic_equilibrium),
            }
        )
    return pd.DataFrame(rows)


def build_global_games_table(
    params: GlobalGamesParams,
    e_grid: np.ndarray,
    h_grid: np.ndarray,
) -> pd.DataFrame:
    rows = comparative_statics_grid(params, e_grid=e_grid, h_grid=h_grid)
    return pd.DataFrame(
        [
            {
                "e": row.e,
                "h": row.h,
                "theta_low": row.theta_low,
                "theta_star": row.theta_star,
                "theta_high": row.theta_high,
                "laplacian_residual": row.laplacian_residual,
                "panic_run_probability": row.panic_run_probability,
                "total_run_probability": row.total_run_probability,
                "expected_fire_sale_loss": row.expected_fire_sale_loss,
            }
            for row in rows
        ]
    )


def plot_diamond_dybvig(params: BankParams, path: Path) -> None:
    n_grid = np.linspace(0.0, 1.0, 501)
    pay = payoff_schedule(params, n_grid=n_grid, mechanism="baseline")
    report = analyze_equilibria(params, mechanism="baseline")

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.plot(n_grid, pay["u_wait"], color=NAVY, lw=2.2, label="Patient payoff from waiting")
    ax.plot(n_grid, pay["u_run"], color=CRIMSON, lw=2.2, label="Patient payoff from running")
    ax.axvline(params.lam, color=TEAL, ls=":", lw=1.6, label=rf"No-run mass $n=\lambda={params.lam:.2f}$")
    if report.n_star is not None:
        ax.axvline(
            report.n_star,
            color=GOLD,
            ls="--",
            lw=1.6,
            label=rf"Critical run mass $n^*={report.n_star:.3f}$",
        )
        ax.axvspan(report.n_star, 1.0, color=CRIMSON, alpha=0.08)
    ax.axvspan(0.0, params.lam, color=TEAL, alpha=0.08)
    ax.scatter(
        [params.lam, 1.0],
        [report.u_wait_lambda, report.u_run_one],
        color=[NAVY, CRIMSON],
        zorder=5,
        s=36,
    )
    ax.annotate(
        "Good equilibrium:\nwaiting dominates",
        xy=(params.lam, report.u_wait_lambda),
        xytext=(0.08, 0.78),
        fontsize=9,
        color=NAVY,
        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 0.8},
    )
    ax.annotate(
        "Panic equilibrium:\nrunning dominates",
        xy=(1.0, report.u_run_one),
        xytext=(0.72, 0.42),
        fontsize=9,
        color=CRIMSON,
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 0.8},
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.02, 1.22)
    ax.set_xlabel(r"Fraction of depositors withdrawing early, $n$")
    ax.set_ylabel("Patient depositor payoff")
    ax.set_title("Diamond-Dybvig sequential-service payoffs and multiple equilibria")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.02, 0.38), fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def plot_global_games_thresholds(
    params: GlobalGamesParams,
    e_grid: np.ndarray,
    path: Path,
) -> pd.DataFrame:
    rows = []
    for e in e_grid:
        sol = solve_run_threshold(params.with_buffers(e=float(e)))
        rows.append(sol)
    frame = pd.DataFrame(
        {
            "e": [r.e for r in rows],
            "theta_low": [r.theta_low for r in rows],
            "theta_star": [r.theta_star for r in rows],
            "theta_high": [r.theta_high for r in rows],
        }
    )

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.fill_between(
        frame["e"],
        frame["theta_low"],
        frame["theta_star"],
        color=CRIMSON,
        alpha=0.18,
        label=r"Panic-run region $\theta_{\mathrm{low}} \leq \theta < \theta^*$",
    )
    ax.fill_between(
        frame["e"],
        0.0,
        frame["theta_low"],
        color=SLATE,
        alpha=0.16,
        label=r"Fundamental insolvency $\theta < \theta_{\mathrm{low}}$",
    )
    ax.plot(frame["e"], frame["theta_low"], color=SLATE, lw=2.0, label=r"Insolvency threshold $\theta_{\mathrm{low}}$")
    ax.plot(frame["e"], frame["theta_star"], color=CRIMSON, lw=2.2, label=r"Global-games threshold $\theta^*$")
    ax.plot(frame["e"], frame["theta_high"], color=NAVY, lw=2.0, label=r"Safety threshold $\theta_{\mathrm{high}}$")
    ax.set_xlim(float(frame["e"].min()), float(frame["e"].max()))
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(r"CET1 capital ratio $e$")
    ax.set_ylabel(r"Loan-book fundamental $\theta$")
    ax.set_title(rf"Global-games thresholds across CET1 (HQLA $h={params.h:.2f}$)")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    fig.savefig(path)
    plt.close(fig)
    return frame


def plot_cet1_hqla_heatmap(grid: pd.DataFrame, path: Path) -> None:
    e_vals = np.sort(grid["e"].unique())
    h_vals = np.sort(grid["h"].unique())
    total = grid.pivot(index="h", columns="e", values="total_run_probability").loc[h_vals, e_vals]
    panic = grid.pivot(index="h", columns="e", values="panic_run_probability").loc[h_vals, e_vals]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8), sharey=True)
    panels = [
        (axes[0], total, r"Total run probability $P(\theta < \theta^*)$"),
        (axes[1], panic, r"Panic-run probability $P(\theta_{\mathrm{low}} \leq \theta < \theta^*)$"),
    ]
    for ax, data, title in panels:
        mesh = ax.pcolormesh(
            e_vals,
            h_vals,
            data.to_numpy(),
            shading="nearest",
            cmap="YlOrRd",
        )
        ax.set_xlabel(r"CET1 capital ratio $e$")
        ax.set_title(title)
        fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
        # Mark the Basel III CET1 minimum of 4.5% and a 100% LCR-style
        # liquidity reference at h = 0.20, without claiming a literal LCR map.
        ax.axvline(0.045, color=NAVY, ls=":", lw=1.1)
        ax.axhline(0.20, color=NAVY, ls=":", lw=1.1)
    axes[0].set_ylabel(r"HQLA / liquid-reserve ratio $h$")
    fig.suptitle("CET1-HQLA buffer trade-off for run probabilities", y=1.02)
    fig.savefig(path)
    plt.close(fig)


def run(output_dir: Path) -> dict[str, Path]:
    _style()
    output_dir.mkdir(parents=True, exist_ok=True)

    dd_params = BankParams()
    gg_params = GlobalGamesParams()
    e_grid = np.round(np.linspace(0.04, 0.16, 13), 10)
    h_grid = np.round(np.linspace(0.05, 0.35, 13), 10)
    e_curve = np.round(np.linspace(0.04, 0.16, 25), 10)

    dd_csv = output_dir / "diamond_dybvig_payoffs.csv"
    gg_csv = output_dir / "global_games_cet1_hqla_grid.csv"
    policy_csv = output_dir / "policy_mechanisms.csv"
    dd_png = output_dir / "diamond_dybvig_equilibria.png"
    gg_png = output_dir / "global_games_thresholds.png"
    heat_png = output_dir / "cet1_hqla_run_probability_heatmap.png"

    build_diamond_dybvig_table(dd_params).to_csv(dd_csv, index=False)
    build_policy_table(dd_params).to_csv(policy_csv, index=False)
    grid = build_global_games_table(gg_params, e_grid=e_grid, h_grid=h_grid)
    grid.to_csv(gg_csv, index=False)

    plot_diamond_dybvig(dd_params, dd_png)
    plot_global_games_thresholds(gg_params, e_curve, gg_png)
    plot_cet1_hqla_heatmap(grid, heat_png)

    return {
        "diamond_dybvig_payoffs": dd_csv,
        "global_games_cet1_hqla_grid": gg_csv,
        "policy_mechanisms": policy_csv,
        "diamond_dybvig_equilibria": dd_png,
        "global_games_thresholds": gg_png,
        "cet1_hqla_run_probability_heatmap": heat_png,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute Diamond-Dybvig and global-games bank-run outputs."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for CSV tables and PNG charts (default: outputs)",
    )
    args = parser.parse_args(argv)
    paths = run(args.output_dir)
    baseline = solve_run_threshold(GlobalGamesParams())
    print(f"Wrote outputs to {args.output_dir.resolve()}")
    for path in paths.values():
        print(f"  {path}")
    print(
        "Baseline global-games solution: "
        f"theta_low={baseline.theta_low:.6f}, "
        f"theta_star={baseline.theta_star:.6f}, "
        f"theta_high={baseline.theta_high:.6f}, "
        f"panic_prob={baseline.panic_run_probability:.6f}, "
        f"total_run_prob={baseline.total_run_probability:.6f}, "
        f"E[fire-sale loss]={baseline.expected_fire_sale_loss:.6f}, "
        f"laplacian_residual={baseline.laplacian_residual:.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
