# Agents That Estimate Their Own Competence: simulator

Code for the paper "Agents That Estimate Their Own Competence: Decentralized
Assignment in Service Queues with Undeclared Heterogeneity" (ICAART 2027), by
Johnson Ikangamino Kisamba, Abednego Wamuhindo Kambale and Baraka Olivier
Mushage.

It is a discrete-event simulator of a bank branch. Customers arrive, wait, are
served or give up; each scheduling policy replays exactly the same simulated
days, so any difference comes from the policy. The archived results are on
[Zenodo](https://doi.org/10.5281/zenodo.25730321).

## Install

Python 3.10 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce the results

```bash
python reproduce.py main --reps 3     # quick trial, a few seconds
python reproduce.py all               # everything below, 30 days each
```

The full run takes about one minute on a 10-core laptop. Each experiment prints
its numbers and writes `results/<experiment>.csv`, with one row per simulated
day and policy.

| Command | In the paper | First seed |
|---|---|---|
| `reproduce.py main` | Table 2, Table 4, abandonment by task type | 111000000 |
| `reproduce.py ablation` | Bidding with frozen competence equals central assignment | 111000000 |
| `reproduce.py load` | Table 3, robustness to load | 444000000 |
| `reproduce.py dose` | Gain against skill dispersion, by task type, by quarter of the day | 222000000 |
| `reproduce.py size` | Gain with 3, 6, 9 and 12 counters | 333000000 |
| `reproduce.py estimator` | Table 5 | 111000000 |
| `reproduce.py kappa` | Strength of the prior | 888000000 |
| `reproduce.py frontier` | Sweep of gamma | 111000000 |
| `reproduce.py aversion` | Welfare against inequality aversion | 666000000 |
| `reproduce_llm.py` | Table 6 | 20260923 |

Day `r` uses seed `first seed + r`.

To check a run against the archived files, download the Zenodo archive and give
its results folder:

```bash
python reproduce.py all --compare path/to/_encadrant/results
```

With the pinned package versions, every experiment that has an archived file
matches it to within rounding error (below 1e-9). `estimator` has no archived
file: it gives values close to Table 5, not identical ones.

### Language model (Table 6)

The model is Qwen2.5-7B-Instruct (Q4_K_M, about 4.7 GB) and runs locally. No API
key is needed.

```bash
pip install -r requirements-llm.txt
hf download Qwen/Qwen2.5-7B-Instruct-GGUF --include "qwen2.5-7b-instruct-q4_k_m*" --local-dir models
MODEL=models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf

python reproduce_llm.py --no-llm      # fixed and feedback columns only, no model
python reproduce_llm.py --model $MODEL --scenarios goma_calme --reps 1 --cadence 60
python reproduce_llm.py --model $MODEL
```

The last command makes 8,400 decisions of six to nine seconds each, so plan for
14 to 21 hours. The model is sampled at temperature 0.4: its columns will be
close to the paper but not identical. The other columns are exact.

### Learned baseline

The trained table used in the paper is in `data/rl_q_table.npy`, and
`reproduce.py` loads it. To train it again (20,000 days, about 7 minutes):

```bash
python train_rl.py
```

This writes to `results/rl/` and does not replace the file in `data/`.

## Use the simulator

```python
from sgfab_sim.engine import simulate
from sgfab_sim.scenarios import SCENARIOS
from sgfab_sim.sma import AgenticSMAPolicy
from sgfab_sim.traces import generate_day_trace, save_trace_csv
from v2_harness import ligne

scenario = SCENARIOS["goma_heterogene"]
day = generate_day_trace(scenario, seed=1)          # one simulated day
policy = AgenticSMAPolicy(validation_active=False, estimateur="corrige")
result = ligne(simulate(day, policy, scenario))
print(result["ede"], result["wq_mean"], result["abandon_rate"])
save_trace_csv(day, "day.csv")                      # export the customers
```

These two arguments select the version evaluated in the paper; the defaults are
an earlier one. To test another policy, subclass `Policy` in
`sgfab_sim/policies.py` and implement `select_next`.

## Files

| File | Content |
|---|---|
| `sgfab_sim/engine.py` | Event loop: arrivals, service, abandonment, preemption |
| `sgfab_sim/scenarios.py`, `entities.py`, `distributions.py`, `traces.py` | Branch parameters, customers, random draws, simulated days |
| `sgfab_sim/policies.py` | FCFS, strict priority, SJF |
| `sgfab_sim/agentic.py` | Index with central assignment: MAO, and STATIC with frozen parameters |
| `sgfab_sim/sma.py`, `messaging.py` | MAS: agents, contract-net bidding, message bus |
| `sgfab_sim/rl.py` | Learned baseline |
| `sgfab_sim/llm_local.py` | Language-model supervisor |
| `v2_harness.py`, `sgfab_sim/metrics.py` | Welfare (EDE) and other measures |

Comments in the simulator are in French. The names used in code and CSV files:

| Name | Meaning |
|---|---|
| `goma_baseline`, `goma_jour_paie`, `goma_calme` | Nominal day, payday, slack day |
| `goma_exponential`, `goma_heterogene` | Exponential service, heterogeneous servers |
| `bras`, `scen`, `rep` | Policy, scenario, simulated day |
| `ede`, `ede_val` | Welfare, and welfare weighted by business value |
| `wq_mean`, `wq_p90`, `wq_max` | Mean, 90th percentile and longest wait, in minutes |
| `ab_long`, `ab_credit`, `ab_retrait`, ... | Abandonment rate: long tasks, loan files, withdrawals, ... |
| `fixe_1.6`, `FB-large`, `LLM-60`, `LLM-10` | Constant gamma, feedback control, model at 8 and at 48 decisions per day |
