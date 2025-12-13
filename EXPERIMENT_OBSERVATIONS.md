# Fedge vs FedProx Comparison - Experiment Observations

**Date:** 2025-12-12
**Purpose:** Document observations from initial comparison experiments before cleanup

---

## 1. Issue Discovered: Unfair Comparison

### Initial Run (30 rounds - ABANDONED)
The first comparison was **unfair** due to mismatched client selection:

| Setting | Fedge (Initial) | FedProx |
|---------|-----------------|---------|
| Total clients | 15 (3×5) | 50 |
| FRACTION_FIT | **1.0** | 0.1 |
| Clients/round | **15** | 5 |

**Problem:** Fedge was selecting 3× more clients per round, giving it an unfair advantage.

Command used (UNFAIR):
```bash
SCENARIO=uniform_good NUM_SERVERS=3 CLIENTS_PER_SERVER=5 \
FRACTION_FIT=1.0 FRACTION_EVALUATE=0.0 \
ROUNDS=30 SERVER_ROUNDS=1 LOCAL_EPOCHS=1 LR_INIT=0.01
```

---

## 2. Corrected Run (10 rounds - FRACTION_FIT=0.1)

### Configuration
```bash
SCENARIO=uniform_good NUM_SERVERS=3 CLIENTS_PER_SERVER=? \
FRACTION_FIT=0.1 FRACTION_EVALUATE=0.0 \
ROUNDS=10 SERVER_ROUNDS=1 LOCAL_EPOCHS=1 LR_INIT=0.01
```

### Fedge Results (10 rounds)

| Round | Server 0 | Server 1 | Server 2 | Average |
|-------|----------|----------|----------|---------|
| 1 | 13.04% | 10.25% | 15.07% | 12.79% |
| 2 | 16.61% | 15.58% | 17.43% | 16.54% |
| 3 | 13.71% | 15.03% | 17.77% | 15.50% |
| 4 | 15.53% | 16.26% | 10.06% | 13.95% |
| 5 | 9.99% | 13.44% | 18.34% | 13.92% |
| 6 | 16.04% | 15.75% | 9.88% | 13.89% |
| 7 | 9.93% | 10.73% | 10.11% | 10.26% |
| 8 | 16.82% | 10.25% | 9.85% | 12.31% |
| 9 | 9.97% | 16.15% | 13.50% | 13.21% |
| 10 | 9.99% | 15.62% | 18.71% | 14.77% |

### FedProx Baseline Results (10 rounds)
Source: `/home/fedge/flproj/FedProx-Metrics/metrics-300 Uniform/seed_1/centralized_metrics.csv`

| Round | Test Accuracy |
|-------|---------------|
| 1 | 11.09% |
| 2 | 11.44% |
| 3 | 12.85% |
| 4 | 13.36% |
| 5 | 14.96% |
| 6 | 16.91% |
| 7 | 17.67% |
| 8 | 18.02% |
| 9 | 18.59% |
| 10 | 19.31% |

---

## 3. Comparison Analysis

### Head-to-Head (10 Rounds)

| Round | FedProx | Fedge (avg) | Difference |
|-------|---------|-------------|------------|
| 1 | 11.09% | 12.79% | +1.70% |
| 2 | 11.44% | 16.54% | +5.10% |
| 3 | 12.85% | 15.50% | +2.65% |
| 4 | 13.36% | 13.95% | +0.59% |
| 5 | 14.96% | 13.92% | -1.04% |
| 6 | 16.91% | 13.89% | -3.02% |
| 7 | 17.67% | 10.26% | -7.41% |
| 8 | 18.02% | 12.31% | -5.71% |
| 9 | 18.59% | 13.21% | -5.38% |
| 10 | 19.31% | 14.77% | -4.54% |

### Key Observations

| Metric | FedProx | Fedge |
|--------|---------|-------|
| Final accuracy (R10) | **19.31%** | 14.77% |
| Convergence trend | Steady improvement | Volatile |
| Variance | Low (stable) | High (9.85%-18.71%) |
| Clients per round | 5 | ~2-4 (too few) |

### Problems Identified

1. **Too few clients per round** - With small client pool and FRACTION_FIT=0.1, only 1-3 clients trained per round
2. **High variance** - Small sample caused unstable gradient updates
3. **No convergence** - Accuracy oscillated instead of improving
4. **Fedge underperformed** - 14.77% vs 19.31% at round 10

---

## 4. Root Cause

The issue was **insufficient clients per round** in Fedge:

```
FedProx: 50 clients × 0.1 = 5 clients/round
Fedge:   ~15 clients × 0.1 = 1-2 clients/round (TOO FEW)
```

With only 1-2 clients per server per round:
- High gradient variance
- Unstable model updates
- Clustering less effective with noisy server models

---

## 5. Recommended Fair Comparison

### Option A: 3 servers × 20 clients (Recommended)
```bash
NUM_SERVERS=3 CLIENTS_PER_SERVER=20 FRACTION_FIT=0.1
# Result: 60 total clients, 6 clients/round (close to FedProx's 5)
```

### Option B: 5 servers × 10 clients
```bash
NUM_SERVERS=5 CLIENTS_PER_SERVER=10 FRACTION_FIT=0.1
# Result: 50 total clients, 5 clients/round (exact match)
```

### Fair Comparison Command
```bash
sudo -E env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    PROJECT_ROOT="$(pwd)" PYTHONPATH="$(pwd)" VENV_PATH="/home/fedge/flproj/.venv" \
    SCENARIO=uniform_good NUM_SERVERS=3 CLIENTS_PER_SERVER=20 \
    FRACTION_FIT=0.1 FRACTION_EVALUATE=0.0 \
    ROUNDS=10 SERVER_ROUNDS=1 LOCAL_EPOCHS=1 LR_INIT=0.01 \
    CLOUD_PORT=6000 SERVER_BASE_PORT=5000 \
    /usr/bin/python3 -u tools/net_topo.py
```

---

## 6. Baseline Settings Reference

### FedProx Baseline
- **Model:** LeNet (~62K parameters)
- **Dataset:** CIFAR-10 (50,000 samples)
- **Clients:** 50 total
- **FRACTION_FIT:** 0.1 (5 clients/round)
- **LOCAL_EPOCHS:** 1
- **Dirichlet alpha:** 0.5 (non-IID)
- **prox_mu:** 0.01

### Fedge Settings (should match)
- **Model:** LeNet (~62K parameters) ✓
- **Dataset:** CIFAR-10 (50,000 samples) ✓
- **Clients:** 60 total (3×20)
- **FRACTION_FIT:** 0.1 (6 clients/round)
- **LOCAL_EPOCHS:** 1 ✓
- **Dirichlet alpha_client:** 0.5 ✓
- **prox_mu:** 0.01 ✓
- **SCAFFOLD:** enabled
- **Clustering:** cosine_similarity, tau=0.2

---

## 7. Next Steps

1. Clean up current metrics folders
2. Run Fedge with 3 servers × 20 clients, FRACTION_FIT=0.1
3. Compare 10-round results with FedProx
4. If Fedge performs better, extend to 30+ rounds for full comparison

---

## 8. Files to Preserve (FedProx Baseline)

```
/home/fedge/flproj/FedProx-Metrics/metrics-300 Uniform/seed_1/
├── centralized_metrics.csv  (server-side evaluation)
├── distributed_metrics.csv  (distributed evaluation)
├── fit_metrics.csv          (training metrics)
├── per_client_eval.csv      (per-client evaluation)
├── per_client_fit.csv       (per-client training)
└── run_manifest.json        (run configuration)
```

---

---

## 9. Latest Update: Fair Comparison Analysis

**See:** `FAIR_COMPARISON_GUIDE.md` for complete analysis and ready-to-run commands.

**Key Finding:** FedProx uses `fraction-fit=0.2` (not 0.1), meaning **10 clients/round**.

**Recommended Fair Fedge Command:**
```bash
NUM_SERVERS=3 CLIENTS_PER_SERVER=5 FRACTION_FIT=0.7
# Result: 3 × 5 × 0.7 ≈ 10.5 clients/round (matches FedProx)
```

---

*Document created: 2025-12-12*
*Last updated: 2025-12-12 (added fair comparison analysis)*
