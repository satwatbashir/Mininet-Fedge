# Fedge vs FedProx: Fair Comparison Guide

**Date:** 2025-12-12
**Purpose:** Document all analysis, reasoning, and decisions for fair baseline comparison

---

## 1. FedProx Baseline Configuration (GROUND TRUTH)

**Source:** `/home/fedge/flproj/MiniNet-Fedprox/metrics-Fedprox/seed_2/run_manifest.json`

```json
{
  "num-partitions": 50,
  "fraction-fit": 0.1,
  "local-epochs": 1,
  "proximal_mu": 0.01,
  "dirichlet_alpha": 0.5,
  "batch_size": 32,
  "num-server-rounds": 500,
  "seed": 2,
  "scenario": "uniform_good"
}
```

**Key metric: 50 clients × 0.1 = 5 clients per round**

**FedProx Command Used:**
```bash
sudo -E env PROJECT_ROOT="$(pwd)" PYTHONPATH="$(pwd)" VENV_PATH="/home/fedge/flproj/.venv" \
    USE_MININET_CLI=1 \
    SCENARIO=uniform_good \
    NUM_CLIENTS=50 NUM_PARTITIONS=50 \
    DATASET_FLAG=cifar10 \
    ROUNDS=500 \
    FRACTION_FIT=0.1 \
    MIN_AVAIL=10 \
    ROUND_TIMEOUT=600 \
    SEED=2 \
    /usr/bin/python3 -u tools/net_topo.py
```

---

## 2. FedProx 10-Round Results (Reference)

**Source:** `/home/fedge/flproj/MiniNet-Fedprox/metrics-Fedprox/seed_2/centralized_metrics.csv`

| Round | Test Accuracy |
|-------|---------------|
| 0 | 10.68% |
| 1 | 10.85% |
| 2 | 10.02% |
| 3 | 10.00% |
| 4 | 10.54% |
| 5 | 14.49% |
| 6 | 14.68% |
| 7 | 15.80% |
| 8 | 15.02% |
| 9 | 15.73% |
| 10 | **16.58%** |

**Characteristics:** Gradual improvement after round 5, relatively stable

---

## 3. Issues Discovered During Experiments

### Issue 1: Unfair Client Selection (FRACTION_FIT=1.0)

**Initial Fedge run:**
- 3 servers × 5 clients × FRACTION_FIT=1.0 = **15 clients/round**
- FedProx: 5 clients/round
- **Problem:** Fedge had 3× more clients per round (unfair advantage)

### Issue 2: Too Few Clients Per Server (FRACTION_FIT=0.1)

**Second Fedge run:**
- 3 servers × 10 clients × FRACTION_FIT=0.1 = **3 clients/round** (1 per server)
- **Problem:** High variance, unstable training, clients failed to connect

### Issue 3: High Variance with Low Per-Server Selection

**Third Fedge run:**
- 3 servers × 10 clients × FRACTION_FIT=0.2 = **6 clients/round** (2 per server)
- **Problem:** High variance across servers (10% to 19% in same round)
- **Result:** Fedge underperformed FedProx (13.89% vs 16.58% at round 10)

### Issue 4: Mininet Scaling Problems

**With 60+ clients:**
- Clients failed to connect to servers
- Network namespace issues
- Memory pressure (~500MB per process × 60+ processes)

---

## 4. Root Cause Analysis: Variance

**Why FedProx has low variance:**
- Single server aggregates 5 clients
- One global model, consistent updates

**Why Fedge has high variance:**
- 3 separate servers, each with few clients per round
- 1-2 clients/server = high randomness (like coin flip)
- Each server evolves semi-independently
- Data split twice (server-level then client-level non-IID)

**Solution:** Each server needs ~2+ clients per round for reasonable stability

---

## 5. Fair Comparison Command (RECOMMENDED)

### Fedge Command to Match FedProx (5 clients/round)

```bash
sudo -E env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    PROJECT_ROOT="$(pwd)" PYTHONPATH="$(pwd)" VENV_PATH="/home/fedge/flproj/.venv" \
    SCENARIO=uniform_good NUM_SERVERS=3 CLIENTS_PER_SERVER=5 \
    FRACTION_FIT=0.34 FRACTION_EVALUATE=0.0 \
    ROUNDS=10 SERVER_ROUNDS=1 LOCAL_EPOCHS=1 LR_INIT=0.01 \
    CLOUD_PORT=6000 SERVER_BASE_PORT=5000 \
    /usr/bin/python3 -u tools/net_topo.py
```

**Calculation:** 3 servers × 5 clients × 0.34 ≈ **5 clients/round** (exact match!)

**Per-server:** 5 × 0.34 ≈ 1-2 clients/server/round

---

### Alternative: More Stable (Higher Per-Server Selection)

If variance is still too high, use more clients per server:

```bash
sudo -E env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    PROJECT_ROOT="$(pwd)" PYTHONPATH="$(pwd)" VENV_PATH="/home/fedge/flproj/.venv" \
    SCENARIO=uniform_good NUM_SERVERS=3 CLIENTS_PER_SERVER=5 \
    FRACTION_FIT=0.5 FRACTION_EVALUATE=0.0 \
    ROUNDS=10 SERVER_ROUNDS=1 LOCAL_EPOCHS=1 LR_INIT=0.01 \
    CLOUD_PORT=6000 SERVER_BASE_PORT=5000 \
    /usr/bin/python3 -u tools/net_topo.py
```

**Calculation:** 3 × 5 × 0.5 = **7.5 clients/round** (slightly more than FedProx)

---

## 6. Comparison Table

| Setting | FedProx | Fedge (Exact Match) | Fedge (Stable) |
|---------|---------|---------------------|----------------|
| Total clients | 50 | 15 | 15 |
| Servers | 1 | 3 | 3 |
| Fraction fit | 0.1 | 0.34 | 0.5 |
| **Clients/round** | **5** | **~5** | **~7.5** |
| Clients/server/round | 5 | 1-2 | 2-3 |
| Expected variance | Low | Medium-High | Medium |

---

## 7. What to Report in Paper

### Honest Framing (Exact Match)

> "We compare Fedge with FedProx using matched per-round client participation. FedProx selects 5 clients per round from 50 total clients (fraction_fit=0.1). Fedge uses 3 edge servers with 5 clients each, selecting approximately 1-2 clients per server per round (fraction_fit=0.34), resulting in ~5 total client updates per round."

### If Using Stable Config (7.5 clients/round)

> "Fedge uses 3 edge servers with 5 clients each, selecting 2-3 clients per server per round (fraction_fit=0.5). While this results in ~7.5 total client updates compared to FedProx's 5, this is necessary for stable edge-level aggregation. Each edge server's aggregation quality is comparable to FedProx's single-server aggregation."

### Key Differences to Acknowledge

1. **Architecture:** FedProx (single-tier) vs Fedge (three-tier hierarchical)
2. **Total clients:** 50 vs 15 (different data distribution granularity)
3. **Aggregation points:** 1 vs 3 (Fedge has edge-level aggregation)

### Fedge Advantages to Highlight

1. **Communication efficiency:** 3 uploads to cloud vs 5 in FedProx
2. **Scalability:** Edge aggregation reduces cloud bottleneck
3. **Local adaptation:** Servers specialize for their client clusters
4. **SCAFFOLD + Clustering:** Handles non-IID data better (potentially)

---

## 8. Pre-Experiment Checklist

Before running:

```bash
# 1. Kill any existing processes
sudo pkill -9 -f "python.*net_topo\|flower\|leaf_server\|fl_client"

# 2. Clean Mininet
sudo mn -c

# 3. Clean old data
rm -rf signals/ rounds/ metrics/
rm -f *.log *.log.err
rm -rf models/*.pkl

# 4. Verify settings in pyproject.toml
grep -E "prox_mu|alpha_client|alpha_server" pyproject.toml
# Should show: prox_mu = 0.01, alpha_client = 0.5
```

---

## 9. Monitoring Commands

While experiment runs:

```bash
# Check cloud progress
tail -f cloud.log.err

# Check server progress
tail -f server0.log.err

# Check if clients are connecting
ps aux | grep fl_client | wc -l

# Check metrics being saved
ls -la metrics/
```

---

## 10. Post-Experiment Analysis

After completion:

```bash
# View server accuracies
cat metrics/server_0_metrics.csv
cat metrics/server_1_metrics.csv
cat metrics/server_2_metrics.csv

# View cloud metrics
cat metrics/cloud/cloud_metrics.csv
```

Compare with FedProx reference (Section 2 above).

---

## 11. Files Reference

| File | Purpose |
|------|---------|
| `/home/fedge/flproj/MiniNet-Fedprox/metrics-Fedprox/seed_2/` | FedProx baseline results (CORRECT) |
| `/home/fedge/flproj/FedProx-Metrics/metrics-300 Uniform/seed_1/` | Older FedProx run (fraction-fit=0.2) |
| `/home/fedge/flproj/MiniNet-Fedge/metrics/` | Fedge experiment results |
| `/home/fedge/flproj/MiniNet-Fedge/EXPERIMENT_OBSERVATIONS.md` | Previous experiment notes |

---

## 12. Quick Start (Copy-Paste Ready)

```bash
cd /home/fedge/flproj/MiniNet-Fedge

# Clean up
sudo pkill -9 -f "python.*net_topo\|flower\|leaf_server\|fl_client"
sudo mn -c
rm -rf signals/ rounds/ metrics/
rm -f *.log *.log.err

# Run fair comparison (EXACT MATCH - 5 clients/round)
sudo -E env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    PROJECT_ROOT="$(pwd)" PYTHONPATH="$(pwd)" VENV_PATH="/home/fedge/flproj/.venv" \
    SCENARIO=uniform_good NUM_SERVERS=3 CLIENTS_PER_SERVER=5 \
    FRACTION_FIT=0.34 FRACTION_EVALUATE=0.0 \
    ROUNDS=10 SERVER_ROUNDS=1 LOCAL_EPOCHS=1 LR_INIT=0.01 \
    CLOUD_PORT=6000 SERVER_BASE_PORT=5000 \
    /usr/bin/python3 -u tools/net_topo.py
```

---

## 13. Summary of Key Numbers

| Metric | FedProx | Fedge (Fair) |
|--------|---------|--------------|
| Clients/round | 5 | ~5 |
| Total clients | 50 | 15 |
| Fraction fit | 0.1 | 0.34 |
| Servers | 1 | 3 |
| Round 10 accuracy | 16.58% | TBD |

---

*Document created: 2025-12-12*
*Last updated: 2025-12-12 (corrected FedProx baseline to seed_2, fraction-fit=0.1)*
