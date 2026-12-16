# ope-bench

A small benchmark for off-policy evaluation (OPE) in contextual bandits. It shows when plain
importance sampling (IPS) overstates the value of a new policy, and measures a safer decision rule:
deploy only if the lower confidence bound of the estimated improvement over the logging policy is
above zero. The simulator has an exactly computable ground truth, so bias, RMSE, interval coverage
and the false-positive rate of "deploy" decisions are measured across seeded replications rather
than guessed.

![heavy-tail results](docs/heavy-tail.png)

## Features

- Contextual bandit simulator over a finite context pool, so every policy value is an exact sum.
  A logging policy can be told to take some actions with tiny probability, which gives the
  importance weights a heavy tail.
- Estimators: direct method (cross-fitted ridge reward model), IPS, SNIPS, clipped IPS, doubly
  robust (DR) and clipped DR, with a configurable weight cap.
- Paired nonparametric bootstrap for every estimator, including the self-normalised ratio, from one
  resampling matrix per replication.
- Weight diagnostics: Kish effective sample size and the share of total weight held by the largest
  single sample.
- Deploy gate: naive (point estimate > 0) against gated (one-sided lower bound > margin), reported
  as false-positive rate when the new policy is truly worse and as power when it is truly better.
- Typer CLI with a rich results table, per-replication CSV export and a matplotlib figure.

## Install

```bash
git clone https://github.com/padmaraodinesh/ope-bench.git && cd ope-bench
pip install -e . pytest
```

Requires Python 3.10+, numpy, pandas, scikit-learn, matplotlib, typer and rich.

## Quickstart

```bash
ope-bench scenarios
ope-bench run --scenario heavy-tail --reps 200 --figure docs/heavy-tail.png
ope-bench run --scenario heavy-tail-win --reps 200
ope-bench run --scenario heavy-tail --clip 50 --estimators clipped-ips,clipped-dr
ope-bench run --scenario light-tail --csv results/light.csv
pytest -q
```

Scenarios:

| name | setup | true gain of new policy |
|---|---|---|
| `light-tail` | near-uniform logging, no rare actions | +0.1745 |
| `heavy-tail` | 3 of 10 actions logged with p = 0.005; new policy favours them but they pay less | -0.0132 |
| `heavy-tail-win` | same logging gap, but the rare actions really pay more | +0.0944 |

## Example output

All numbers below come from `ope-bench run` with the defaults (200 replications, n = 2000 logged
rounds each, 200 bootstrap resamples, alpha = 0.05, clip cap 20, seed 0) on CPU. Each run took
about 4 seconds.

**`ope-bench run --scenario heavy-tail --reps 200`** (the new policy is truly worse):

```
true value: new policy 0.7306, logging 0.7438, true gain -0.0132
weights: median ESS 40.4 of n=2000, median max-weight share 8.6%, median max weight 179, 0.41% of rows above cap 20
               200 replications, 200 bootstrap resamples, alpha=0.05 (4.0s)
┏━━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━┳━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━┓
┃   estimator ┃   mean ┃    bias ┃    std ┃   RMSE ┃ 90% CI cover ┃ naive FPR ┃ gated FPR ┃
┡━━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━╇━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━┩
│          dm │ 0.6640 │ -0.0666 │ 0.0405 │ 0.0779 │         3.5% │      1.0% │      0.0% │
│         ips │ 0.7305 │ -0.0001 │ 0.1441 │ 0.1438 │        82.0% │     44.0% │      3.5% │
│       snips │ 0.7330 │ +0.0024 │ 0.0622 │ 0.0621 │        83.5% │     47.0% │     10.5% │
│ clipped-ips │ 0.4972 │ -0.2334 │ 0.0268 │ 0.2349 │         0.0% │      0.0% │      0.0% │
│          dr │ 0.7291 │ -0.0015 │ 0.0847 │ 0.0845 │        84.0% │     44.0% │      3.5% │
│  clipped-dr │ 0.6726 │ -0.0579 │ 0.0453 │ 0.0735 │        30.0% │      4.5% │      0.5% │
└─────────────┴────────┴─────────┴────────┴────────┴──────────────┴───────────┴───────────┘
Replication 1: plain IPS says ship a policy that is truly worse (-0.0132).
            dm  gain -0.0491  lower bound -0.0662  gate: reject
           ips  gain +0.0809  lower bound -0.1972  gate: reject
         snips  gain -0.0196  lower bound -0.1200  gate: reject
   clipped-ips  gain -0.2353  lower bound -0.2804  gate: reject
            dr  gain -0.0442  lower bound -0.1869  gate: reject
    clipped-dr  gain -0.0606  lower bound -0.0946  gate: reject
```

**`ope-bench run --scenario heavy-tail-win --reps 200`** (the new policy is truly better, so the
deploy rate is power):

```
true value: new policy 0.8427, logging 0.7483, true gain +0.0944
weights: median ESS 24.0 of n=2000, median max-weight share 8.8%, median max weight 173, 0.77% of rows above cap 20
┏━━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━━━┳━━━━━━━━┳━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━━┓
┃   estimator ┃   mean ┃    bias ┃    std ┃   RMSE ┃ 90% CI cover ┃ naive power ┃ gated power ┃
┡━━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━━━╇━━━━━━━━╇━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━━┩
│          dm │ 0.7126 │ -0.1302 │ 0.0469 │ 0.1383 │         0.0% │       26.0% │       12.5% │
│         ips │ 0.8332 │ -0.0095 │ 0.2044 │ 0.2042 │        83.5% │       63.5% │        9.0% │
│       snips │ 0.8388 │ -0.0039 │ 0.0598 │ 0.0598 │        89.0% │       91.5% │       44.0% │
│ clipped-ips │ 0.3400 │ -0.5027 │ 0.0364 │ 0.5040 │         0.0% │        0.0% │        0.0% │
│          dr │ 0.8412 │ -0.0015 │ 0.0887 │ 0.0885 │        86.5% │       86.5% │       38.5% │
│  clipped-dr │ 0.7388 │ -0.1040 │ 0.0515 │ 0.1159 │         7.0% │       46.5% │       23.5% │
└─────────────┴────────┴─────────┴────────┴────────┴──────────────┴─────────────┴─────────────┘
```

What the runs show:

- **IPS is unbiased and still misleading.** In `heavy-tail` its mean is within 0.0001 of the truth,
  but with a median effective sample size of 40 out of 2000 rows its spread is 0.144. Read as a point
  estimate, it says "the new policy wins" in 44% of replications although the policy is worse.
- **The lower-bound gate cuts that to 3.5%** for IPS and DR and to 0.5% for clipped DR.
- **SNIPS with a bootstrap interval is not safe here.** Its 90% interval covers the truth only 83.5%
  of the time, and its gated false-positive rate is 10.5%, twice the 5% the one-sided bound is meant
  to allow.
- **Clipping alone is a blunt tool.** At cap 20, clipped IPS is biased by -0.23 and never deploys,
  even when the new policy is better. Clipped DR fills the clipped mass with the reward model, so its
  bias is -0.058 instead.
- **Safety costs power.** When the new policy really is better by 0.094, the gate deploys it in 38.5%
  of replications with DR, 23.5% with clipped DR and 9.0% with IPS. DR keeps the same 3.5% false-positive
  rate as IPS with about four times the power.

Raising the cap to 50 (`--clip 50 --estimators clipped-ips,clipped-dr`) moves clipped DR towards plain
DR: in `heavy-tail` its gated false-positive rate goes from 0.5% to 1.5%, and in `heavy-tail-win` its
gated power goes from 23.5% to 28.0%.

## Design decisions

- **Finite context pool.** Contexts are drawn uniformly from 500 fixed feature vectors, so the true
  value of any policy is an exact sum and estimator error has no Monte Carlo noise in the reference.
- **Ratio-of-sums form.** Every estimator returns per-row numerator and denominator terms. IPS, DM and
  DR use a denominator of ones and SNIPS uses the weights, so one `(n_boot, n)` resample-count matrix
  gives bootstrap draws for all six estimators by two matrix products.
- **Gate on the paired difference.** The gate bounds `V(new) - mean(logged reward)` resampled on the
  same rows, so the correlation between the two terms is kept, instead of comparing two separate
  intervals.
- **Cross-fitted reward model.** DM and DR use out-of-fold predictions from a two-fold ridge model, so
  the DR correction is not shrunk by in-sample fit. The model is a linear probability model and the
  true rewards are logistic, so DM is deliberately somewhat misspecified, as reward models usually are.
- **Seeding.** Each replication draws from its own `SeedSequence` child of the master seed, so a run
  is reproducible and replications are independent.

## Limitations

- The bootstrap holds the reward model fixed, so DM and DR intervals ignore model-fitting variance.
  DM's coverage (3.5% in `heavy-tail`) shows how wrong an interval around a biased model can be.
- Percentile bootstrap intervals are known to undercover with heavy-tailed weights (82-84% against a
  nominal 90% here). The low gated false-positive rates for IPS and DR partly reflect the distance
  between the true gain (-0.013) and zero; the gate is not a test with a guaranteed level. Concentration-based bounds (for example
  empirical Bernstein) would give guarantees at a further cost in power.
- Three hand-built scenarios with 10 actions and binary rewards. The numbers above describe these
  scenarios only, not OPE in general.
- No policy learning or selection among many candidate policies, which adds a winner's-curse effect
  on top of what is measured here.

## Tests

```bash
pytest -q
```

24 tests cover IPS unbiasedness on the light-tail case, SNIPS self-normalisation, DR reducing to DM
when the correction vanishes and to IPS when the reward model is zero, weight clipping, the ESS
formula, the gate logic, seeded reproducibility, and an end-to-end check that naive IPS ships the
worse policy while the clipped-DR gate rejects it. The suite runs in about 4 seconds on a laptop CPU.

## License

MIT. See [LICENSE](LICENSE).
