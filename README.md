# Bank-run coordination game

I built this repository to work through two classic bank-run models in one place, with a balance sheet that looks like a Basel III bank rather than a textbook mutual fund. The first model is Diamond and Dybvig (1983): maturity transformation plus sequential service can support both a quiet equilibrium and a panic equilibrium. The second is the Goldstein and Pauzner (2005) global-games version of that coordination problem, where a noisy private signal about loan-book quality selects a unique run threshold. On top of both I put a CET1 equity cushion `e` and an HQLA liquid-reserve ratio `h`, then I compute how those buffers move run probabilities and fire-sale losses.

The code is plain Python. There is no hidden calibration file. The default numbers below are the ones `run_analysis.py` actually wrote to `outputs/`.

## Intuition

A bank borrows short and lends long. Impatient depositors have to withdraw at date 1. Patient depositors can wait until date 2 and collect a higher contractual payment, but only if enough of them stay. If a patient depositor expects others to run, the bank liquidates the loan book at a discount `L < 1`, cash runs out, and waiting yields nothing. That is the panic equilibrium. If the same depositor expects only the impatient share `λ` to leave, the remaining loans earn `R > 1` and waiting is better. That is the good equilibrium.

Deposit insurance and suspension of convertibility both break the panic logic. Insurance pays the contractual claim even if the bank fails, so a patient depositor no longer needs to race for the exit. Suspension stops paying once withdrawals reach `λ`, so a late runner cannot jump the queue.

Complete information still leaves a range of fundamentals with two equilibria. Goldstein and Pauzner close that gap with incomplete information. Each depositor sees `x_i = θ + ε_i`. As the noise vanishes, everyone uses the same cutoff: run if and only if `θ < θ*`. At that cutoff the posterior over the withdrawal fraction `n` is uniform on `[0, 1]`, which is the Laplacian indifference condition I solve numerically.

I split bad outcomes into two pieces:

- **Fundamental insolvency**, `θ < θ_low`: even the no-panic path `n = λ` leaves a patient depositor better off running.
- **Panic-driven run**, `θ_low ≤ θ < θ*`: the bank can serve the impatient withdrawals, but the unique global-games threshold still selects a run.

`θ_high` is the other dominance cutoff. Above it, waiting is optimal for every withdrawal mass, so a panic cannot be self-fulfilling.

## Balance sheet and payoffs

I normalise assets to 1. Equity is the CET1 ratio `e`, deposits are `1 - e`, HQLA is `h`, and the loan book is `1 - h`.

Each depositor has a date-1 claim

```
c1 = r1 * (1 - e)
```

and a date-2 contractual claim

```
c2 = r2 * (1 - e),    r2 > r1.
```

Maximum date-1 cash is

```
cash_max = h + L * (1 - h).
```

If a fraction `n` of depositors withdraw, the bank needs `n * c1`. It spends HQLA first and then liquidates loans at `L`. If `n * c1 ≤ cash_max`, a runner receives `c1`. Date-2 assets are leftover HQLA plus remaining loans times `R`. Equity is first-loss: waiters receive `c2` if those assets cover `(1 - n) * c2`, otherwise they share the residual and equity is wiped out.

If `n * c1 > cash_max`, the bank fails at date 1. Sequential service pays runners in random order, so a runner’s expected payoff is `cash_max / n` and a waiter receives 0.

In the Diamond-Dybvig baseline I use fixed returns `R = 1.50` and `L = 0.65`. In the global-games model both move with the fundamental:

```
R(θ) = 0.85 + θ * (1.80 - 0.85)
L(θ) = 0.50 + θ * (0.98 - 0.50)
```

`θ*` solves

```
∫_0^1 [u_wait(θ*, n) - u_run(θ*, n)] dn = 0.
```

With a uniform prior on `θ ∈ [0, 1]`, total run probability is `P(θ < θ*) = θ*` and panic-run probability is `P(θ_low ≤ θ < θ*) = θ* - θ_low`. Expected fire-sale loss is the opportunity cost of liquidating loans at `L(θ)` instead of holding them to `R(θ)`, averaged over that prior under the threshold rule.

## Default parameters

Diamond-Dybvig baseline:

| Parameter | Value |
| --- | --- |
| `λ` | 0.40 |
| CET1 `e` | 0.08 |
| HQLA `h` | 0.18 |
| `R` | 1.50 |
| `L` | 0.65 |
| `r1` | 1.00 |
| `r2` | 1.15 |

Global-games baseline: same `λ`, `r1`, CET1 `e = 0.08`, HQLA `h = 0.20`, `r2 = 1.12`, and the `R(θ)`, `L(θ)` maps above.

## Numerical results

These figures come from `python -m bank_run.run_analysis --output-dir outputs`.

### Diamond-Dybvig equilibria

On the baseline balance sheet, `c1 = 0.92`, `c2 = 1.058`, and `cash_max = 0.713`. At the no-run mass `n = λ = 0.40`, a patient depositor gets `1.058` from waiting and `0.92` from running, so waiting dominates. At `n = 1` the bank has already failed: waiting yields `0` and running yields `0.713`, so running dominates. The critical run mass is `n* = 0.602941`. Both Nash equilibria exist.

| Mechanism | `u_wait(λ)` | `u_run(λ)` | `u_wait(1)` | `u_run(1)` | Panic equilibrium |
| --- | --- | --- | --- | --- | --- |
| Baseline | 1.058 | 0.920 | 0.000 | 0.713 | yes |
| Deposit insurance | 1.058 | 0.920 | 1.058 | 0.920 | no |
| Suspension of convertibility | 1.058 | 0.920 | 1.058 | 1.058 | no |

![Diamond-Dybvig sequential-service payoffs](outputs/diamond_dybvig_equilibria.png)

### Global-games threshold

At `e = 0.08` and `h = 0.20`:

| Quantity | Value |
| --- | --- |
| `θ_low` | 0.218050 |
| `θ*` | 0.665245 |
| `θ_high` | 0.833333 |
| Panic-run probability | 0.447194 |
| Total run probability | 0.665245 |
| Expected fire-sale loss | 0.316183 |
| Laplacian residual | 2.838e-13 |

The ordering `θ_low < θ* < θ_high` holds, and the indifference integral is numerically zero.

![Global-games thresholds across CET1](outputs/global_games_thresholds.png)

### Basel III comparative statics

I swept CET1 from 4% to 16% and HQLA from 5% to 35%. Higher `e` and higher `h` both strictly reduce `θ*` and total run probability on that grid.

At `h = 0.20`, raising CET1 from 4% to 16% moves `θ*` from 0.761478 to 0.472859, total run probability by the same amount, panic-run probability from 0.472045 to 0.396830, and expected fire-sale loss from 0.358457 to 0.233135.

At `e = 0.08`, raising HQLA from 5% to 35% moves `θ*` from 0.724362 to 0.579122 and expected fire-sale loss from 0.430162 to 0.189044. Panic-run probability does **not** fall on this slice: it rises from 0.384250 to 0.530011. Extra liquidity shrinks the fundamental-insolvency region faster than it shrinks the run threshold, so a larger share of the remaining runs are panic-driven even though fewer runs occur in total.

The weakest corner, `e = 0.04` and `h = 0.05`, has `θ* = 0.805498` and expected fire-sale loss 0.466879. The strongest corner, `e = 0.16` and `h = 0.35`, has `θ* = 0.342999` and expected fire-sale loss 0.096252.

![CET1 and HQLA run-probability heatmap](outputs/cet1_hqla_run_probability_heatmap.png)

The dotted lines on the heatmap mark the 4.5% CET1 minimum and an HQLA ratio of 20%. They are reference markers for the Basel III capital and liquidity discussion. They are not a literal mapping from this two-period model onto the regulatory LCR formula.

## Usage

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m bank_run.run_analysis --output-dir outputs
```

The CLI writes:

- `outputs/diamond_dybvig_payoffs.csv`
- `outputs/global_games_cet1_hqla_grid.csv`
- `outputs/policy_mechanisms.csv`
- `outputs/diamond_dybvig_equilibria.png`
- `outputs/global_games_thresholds.png`
- `outputs/cet1_hqla_run_probability_heatmap.png`

The library entry points are `bank_run.diamond_dybvig` and `bank_run.global_games`. `BankParams` and `GlobalGamesParams` hold the defaults used above.

## References

- Diamond, D. W. and P. H. Dybvig (1983). Bank runs, deposit insurance, and liquidity. *Journal of Political Economy* 91(3), 401–419.
- Morris, S. and H. S. Shin (1998). Unique equilibrium in a model of self-fulfilling currency attacks. *American Economic Review* 88(3), 587–597.
- Goldstein, I. and A. Pauzner (2005). Demand-deposit contracts and the probability of bank runs. *Journal of Finance* 60(3), 1293–1327.
- Basel Committee on Banking Supervision (2013). Basel III: The Liquidity Coverage Ratio and liquidity risk monitoring tools.
- Basel Committee on Banking Supervision (2011). Basel III: A global regulatory framework for more resilient banks and banking systems.

## Limitations

This is a static two-period setup. There is no interbank market, no deposit inflow after date 0, and no dynamic adjustment of the buffer ratios. Depositors share one risk-aversion / preference type split, summarised only by `λ`, and they are otherwise identical. The liquidation discount `L` is exogenous; I do not derive it from a market of asset buyers with limited cash. The HQLA ratio here is a liquid-reserve share of assets, not a full LCR calculation with runoff rates and Level 1 / Level 2 haircuts. CET1 is a first-loss equity ratio, not a risk-weighted capital ratio. Those simplifications keep the coordination problem transparent, and they also mean the numbers are model outputs, not supervisory estimates.
