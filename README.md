# FIGRET Reproduction & Traffic Engineering Benchmark Suite

Reproduction and extended evaluation framework for ACM SIGCOMM 2024 paper:
**"FIGRET: Fine-Grained Robustness-Enhanced Traffic Engineering"** (Liu et al., [arXiv:2405.04932](https://arxiv.org/abs/2405.04932), adapted from [FIGRET/figret](https://github.com/FIGRET/figret)).

## Key Modifications Over Upstream

- **Modern Python / PyTorch 2.x / NetworkX 3.x compatibility**: Safe `state_dict` checkpointing (`weights_only=True` fallback), `node_link_graph(..., edges="links")` compatibility shim, and automatic output directory creation.
- **Zero-Gurobi exact linear baselines**: All 5 LP formulations in `figret/benchmarks/linear/linear_src/linear_routing.py` (`MLU`, `Spread`/Jupiter, `dual_oblivious`, `dual_cope`, `Spread_link_failure`) use sparse `scipy.optimize.linprog(method="highs")` by default (verified max error `< 1e-15` vs. dataset `.opt` values), while retaining optional `--solver-backend gurobi` support.
- **Unified metric export**: Every neural and linear baseline writes standardized per-step CSV (`step,opt_mlu,mlu,normalized_mlu,decision_time_ms`) and `<algo>_summary.json` under `results/` with consistent online decision timing (CUDA warmup for neural models; `Get_MLU` excluded from LP decision timing).
- **Complete paper benchmark suite**: Includes DOTE (`--alpha 0`), `Facebook_pod_a` static-$\alpha$ sweep, Paper §5.3 link-failure evaluation (`eval_link_failure.py`), Paper §5.4 traffic-fluctuation & worst-case variance-reversal stress tests (`eval_demand_robustness.py`), Paper §5.5 path-sensitivity analysis (`eval_sensitivity.py`), and `xlab` Slurm GPU training/sync scripts.

## Repository Structure

```text
.
├── figret/                           # Adapted FIGRET core & linear baselines
│   ├── Data/                         # Bundled topologies: Facebook_pod_a, Facebook_pod_b, GEANT
│   ├── Model/                        # Trained PyTorch checkpoints (FIGRET, DOTE, alpha sweep)
│   ├── Result/                       # Legacy result.txt outputs for upstream compatibility
│   ├── benchmarks/linear/            # Jupiter, Oblivious, COPE, Predict (HiGHS / optional Gurobi)
│   ├── src/                          # FigretEnv, FigretModel, FigretNetWork, Simulator
│   └── figret.py                     # Training & evaluation entrypoint
├── scripts/
│   ├── run_figret_baseline.py        # Train & evaluate FIGRET / DOTE / custom alpha runs
│   ├── run_linear_baselines.py       # Unified runner for Jupiter, Oblivious, COPE, Predict
│   ├── eval_sensitivity.py           # Paper §5.5 (Fig. 8) path sensitivity vs. variance analysis
│   ├── eval_demand_robustness.py     # Paper §5.4 (Tables 3 & 5) fluctuation & variance reversal
│   ├── eval_link_failure.py          # Paper §4.5 & §5.3 (Fig. 7) 1/2/3 random link failures
│   ├── xlab_sync.sh                  # Rsync helper for Slurm GPU cluster (xlab)
│   └── xlab_train_figret.sbatch      # Slurm single-GPU batch script
└── results/
    ├── figret/<topo>/                # FIGRET, DOTE, and alpha-sweep CSV/JSON metrics
    ├── linear/<topo>/                # Jupiter, Oblivious, COPE, Predict CSV/JSON metrics
    ├── eval_sensitivity/<topo>/      # Per-path sensitivity points & Spearman correlation
    ├── eval_robustness/<topo>/       # Table 3 & Table 5 stress-test summaries & CSVs
    └── eval_failure/<topo>/          # 1/2/3 link failure summaries & CSVs
```

## Quick Start

### 1. Environment Setup

**CPU-only environment (linear baselines, analysis, plotting, CPU inference):**
```bash
uv venv --python 3.12 .venv-linear
uv pip install --python .venv-linear/bin/python numpy scipy networkx scikit-learn tqdm pandas
```

**Full PyTorch environment (GPU or CPU training + all evaluation scripts):**
```bash
uv venv --python 3.12 .venv-figret
uv pip install --python .venv-figret/bin/python torch numpy scipy networkx scikit-learn tqdm pandas
```

### 2. Reproducing Baselines

```bash
# Train & test FIGRET (default alpha=0.03) and DOTE (alpha=0)
.venv-figret/bin/python scripts/run_figret_baseline.py --alpha 0.03 --epochs 3 --batch_size 32
.venv-figret/bin/python scripts/run_figret_baseline.py --alpha 0 --opt_name dote --epochs 3 --batch_size 32

# Run linear LP baselines (HiGHS backend, no Gurobi license required)
.venv-linear/bin/python scripts/run_linear_baselines.py --topo Facebook_pod_a Facebook_pod_b --algo Jupiter oblivious COPE predict
.venv-linear/bin/python scripts/run_linear_baselines.py --topo GEANT --algo Jupiter oblivious predict

# Run Paper §5.5 / §5.4 / §5.3 evaluation benchmarks
.venv-figret/bin/python scripts/eval_sensitivity.py --jupiter-steps 200
.venv-figret/bin/python scripts/eval_demand_robustness.py --num-steps 200 --seed 42
.venv-figret/bin/python scripts/eval_link_failure.py --num-steps 80 --num-failure-sets 5 --seed 42
```

### 3. Slurm Cluster Training (`xlab`)

```bash
scripts/xlab_sync.sh push
ssh xlab "cd ~/cn-final-figret && sbatch scripts/xlab_train_figret.sbatch"
scripts/xlab_sync.sh pull
```

## Baseline Summary (Normalized MLU, 1.0 = Oracle OPT)

| Topology | Algorithm | Mean | P95 | P99 | Max | Avg Decision (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Facebook_pod_a` (4N/12E) | **FIGRET** ($\alpha=0.03$) | 1.1299 | 1.3971 | 1.7934 | 2.2195 | 0.164 |
| | **DOTE** ($\alpha=0$) | 1.1299 | 1.3921 | 1.8149 | 2.2007 | 0.165 |
| | Jupiter | 1.2342 | 1.4853 | 1.6582 | 1.9487 | 1.338 |
| | COPE | 1.2519 | 1.3691 | 1.5175 | 1.8088 | 0.000 (offline) |
| | Predict | 1.2967 | 1.7201 | 2.0237 | 2.8086 | 1.767 |
| | Oblivious | 1.3861 | 1.4885 | 1.4987 | 1.5000 | 0.000 (offline) |
| `Facebook_pod_b` (8N/56E) | **FIGRET** ($\alpha=0.03$) | 1.0796 | 1.2294 | 1.3222 | 1.5040 | 0.151 |
| | **DOTE** ($\alpha=0$) | 1.0793 | 1.2256 | 1.3303 | 1.5413 | 0.136 |
| | Predict | 1.3623 | 1.7491 | 2.0288 | 2.3384 | 4.355 |
| | Jupiter | 1.5182 | 1.8099 | 1.9664 | 2.2228 | 2.747 |
| | COPE | 1.5394 | 1.8327 | 2.0312 | 2.6220 | 0.000 (offline) |
| | Oblivious | 1.8978 | 2.0566 | 2.1350 | 2.2236 | 0.000 (offline) |
| `GEANT` (22N/72E) | **FIGRET** ($\alpha=0.03$) | 1.0042 | 1.0115 | 1.0898 | 1.1632 | 0.167 |
| | **DOTE** ($\alpha=0$) | 1.0054 | 1.0131 | 1.1056 | 1.3759 | 0.199 |
| | Jupiter | 1.1487 | 1.4256 | 1.5940 | 2.0134 | 15.127 |
| | Oblivious | 1.9289 | 1.9978 | 1.9983 | 2.0085 | 0.000 (offline) |
| | Predict | 2.1441 | 2.8563 | 3.1326 | 3.7021 | 27.642 |

*(Note: Full-8080-TM `GEANT COPE` offline dual LP exceeds practical HiGHS solve time — Paper Table 2 reports 1000s even with commercial Gurobi 9.5.2 — and is intentionally omitted from `results/linear/GEANT/`.)*
