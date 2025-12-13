# MiniNet-Fedge: Baseline Comparison Setup Changes

**Date:** December 2024
**Purpose:** Align Fedge hierarchical FL system with FedProx baseline for fair experimental comparison

---

## Table of Contents

1. [Overview](#overview)
2. [Model Architecture Change](#model-architecture-change)
3. [Configuration Changes](#configuration-changes)
4. [Communication Cost Tracking](#communication-cost-tracking)
5. [CSV Metrics Structure](#csv-metrics-structure)
6. [Bug Fixes](#bug-fixes)
7. [Server Test Shard Evaluation](#server-test-shard-evaluation)
8. [Baseline Comparison Guide](#baseline-comparison-guide)
9. [File Changes Summary](#file-changes-summary)

---

## Overview

This document describes changes made to the MiniNet-Fedge project to enable fair comparison against baseline federated learning methods (FedProx, HierFL-FedAvg). The key changes include:

- Replacing the 6-layer CNN (~0.9M params) with LeNet-5 (~62K params)
- Updating Dirichlet partitioning to match FedProx baseline (alpha=0.5)
- Enabling FedProx regularization (mu=0.01)
- Adding actual communication time tracking (not just byte counts)
- Fixing CSV metric recording for accurate analysis

---

## Model Architecture Change

### File: `fedge/task.py` (lines 65-97)

### Previous Model (~0.9M parameters)
```python
# 6-layer CNN with BatchNorm and Dropout
Block1: Conv(3→32) + BN + ReLU + Conv(32→32) + BN + ReLU + MaxPool + Dropout
Block2: Conv(32→64) + BN + ReLU + Conv(64→64) + BN + ReLU + MaxPool + Dropout
Block3: Conv(64→128) + BN + ReLU + Conv(128→128) + BN + ReLU + MaxPool + Dropout
GlobalAvgPool → Linear(128→10)
# Total: ~900,000 parameters
```

### New Model: LeNet-5 (~62K parameters)
```python
class Net(nn.Module):
    """
    LeNet-5 style CNN for CIFAR-10 (~62K parameters).
    Architecture matches the FedProx baseline for fair comparison.
    """
    def __init__(self, in_ch: int = 3, img_h: int = 32, img_w: int = 32, n_class: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, 6, kernel_size=5)      # 3*6*5*5 + 6 = 456
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)          # 6*16*5*5 + 16 = 2,416
        self.fc1 = nn.Linear(16 * 5 * 5, 120)                 # 400*120 + 120 = 48,120
        self.fc2 = nn.Linear(120, 84)                         # 120*84 + 84 = 10,164
        self.fc3 = nn.Linear(84, n_class)                     # 84*10 + 10 = 850

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)  # 32→28→14
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)  # 14→10→5
        x = x.view(x.size(0), -1)                    # Flatten: 16*5*5=400
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)
```

### Parameter Breakdown
| Layer | Parameters |
|-------|------------|
| Conv1 (3→6, 5×5) | 456 |
| Conv2 (6→16, 5×5) | 2,416 |
| FC1 (400→120) | 48,120 |
| FC2 (120→84) | 10,164 |
| FC3 (84→10) | 850 |
| **Total** | **~62,006** |

### Rationale
- Matches FedProx baseline model architecture exactly
- Reduces communication overhead by ~14.5x (62K vs 900K params)
- Enables fair accuracy and convergence comparison

---

## Configuration Changes

### File: `pyproject.toml`

### FedProx Regularization
```toml
# Before
prox_mu = 0.0

# After
prox_mu = 0.01
```

**Effect:** Enables FedProx proximal term regularization:
```
L_total = L_CE + (mu/2) * ||w - w_global||^2
```

### Dirichlet Partitioning
```toml
# Before
[tool.flwr.hierarchy.dirichlet]
alpha_server = 10.0
alpha_client = 0.7
seed = 123

# After
[tool.flwr.hierarchy.dirichlet]
alpha_server = 10.0
alpha_client = 0.5    # Matches FedProx baseline
seed = 123
```

**Effect:**
- `alpha_server = 10.0`: High value ensures servers get diverse data across all classes
- `alpha_client = 0.5`: Lower value creates non-IID distribution within each server (matches FedProx baseline)

### Partitioning Visualization
```
                          ┌─► Client 0  ─┐
              ┌─► Edge 0 ─┼─► Client 1   ├─ Inner Dirichlet (α=0.5)
              │  (α=10)   └─► Client 9  ─┘
Cloud ────────┤
              │           ┌─► Client 0  ─┐
              └─► Edge 1 ─┼─► Client 1   ├─ Inner Dirichlet (α=0.5)
                 (α=10)   └─► Client 9  ─┘
```

---

## Communication Cost Tracking

### Problem
Previous implementation only tracked **estimated bytes** (`raw_bytes()`), not **actual communication time**.

### Solution
Added server-side timing measurement following the FedProx approach:
```
actual_comm_time = actual_round_time - max_compute_time
```

### Changes to `fedge/leaf_server.py`

#### 1. Added Round Start Time Tracking (line 121)
```python
# In __init__():
self._round_start_times: Dict[int, float] = {}
```

#### 2. Record Start Time in configure_fit() (line 472-473)
```python
def configure_fit(self, server_round: int, parameters: Parameters, client_manager):
    # Record round start time BEFORE any network transfer
    self._round_start_times[server_round] = time.perf_counter()
    ...
```

#### 3. Calculate Actual Communication Time in aggregate_fit() (lines 311-329)
```python
# Get round end time using perf_counter for high precision
_round_end_time = time.perf_counter()
_round_start_time = self._round_start_times.get(rnd, _round_end_time)
_actual_round_time = _round_end_time - _round_start_time

# Extract compute times from all clients
_comp_times = [fr.metrics.get("compute_s", 0.0) for _, fr in results]
_max_comp_time = max(_comp_times) if _comp_times else 0.0
_total_comp_time = sum(_comp_times) if _comp_times else 0.0

# Actual communication time = round time - max compute time
# (max because clients run in parallel, so we use the slowest one)
_actual_comm_time = max(0.0, _actual_round_time - _max_comp_time)

# Estimated communication time (theoretical, for comparison)
_assumed_mbps = 50.0
_estimated_comm_time = ((total_bytes_up + total_bytes_down) * 8.0) / (_assumed_mbps * 1e6)
```

### Changes to `cloud_flower.py`

#### Added Communication Time Calculation (lines 627-662)
```python
# Extract compute times from proxy results
proxy_comp_times = []
for _, pr in results:
    comp_s = pr.metrics.get("compute_s", 0.0)
    if comp_s is None:
        comp_s = 0.0
    proxy_comp_times.append(float(comp_s))

max_proxy_comp_time = max(proxy_comp_times) if proxy_comp_times else 0.0
total_proxy_comp_time = sum(proxy_comp_times) if proxy_comp_times else 0.0

# Actual communication time = round_wall_clock - aggregation - max(comp times)
if round_wall_clock is not None:
    actual_comm_time = max(0.0, round_wall_clock - aggregation_time - max_proxy_comp_time)
else:
    actual_comm_time = None

# Estimated communication time (theoretical @ 50 Mbps)
total_bytes = (bytes_up_from_proxies or 0) + (bytes_down_to_proxies or 0)
estimated_comm_time = (total_bytes * 8.0) / (50.0 * 1e6) if total_bytes > 0 else 0.0
```

---

## CSV Metrics Structure

### Server Metrics (`metrics/server_{id}_metrics.csv`)

| Column | Description | New? |
|--------|-------------|------|
| `global_round` | Global FL round number | |
| `local_round` | Local round within server | |
| `agg_loss` | Aggregated loss from clients | |
| `agg_acc` | Aggregated accuracy from clients | |
| `server_loss` | Loss on server's test shard | |
| `server_acc` | Accuracy on server's test shard | |
| `server_samples` | Number of test samples in shard | |
| `server_eval_time_s` | Time to evaluate on test shard | |
| `loss_std` | Standard deviation of client losses | |
| `acc_std` | Standard deviation of client accuracies | |
| `loss_ci_lower` | 95% CI lower bound for loss | |
| `loss_ci_upper` | 95% CI upper bound for loss | |
| `acc_ci_lower` | 95% CI lower bound for accuracy | |
| `acc_ci_upper` | 95% CI upper bound for accuracy | |
| `total_bytes_up` | Total bytes uploaded by clients | |
| `total_bytes_down` | Total bytes downloaded by clients | |
| `avg_client_round_time` | Average client round time | |
| `avg_client_compute_time` | Average client compute time | |
| `max_client_compute_time` | Max client compute time | **NEW** |
| `total_client_compute_time` | Sum of all client compute times | **NEW** |
| `actual_round_time_sec` | Actual measured round time | **NEW** |
| `actual_comm_time_sec` | Actual communication time | **NEW** |
| `estimated_comm_time_sec` | Theoretical comm time @ 50Mbps | **NEW** |
| `server_wall_clock_time` | Total server wall clock time | |

### Cloud Metrics (`metrics/cloud/cloud_metrics.csv`)

| Column | Description | New? |
|--------|-------------|------|
| `global_round` | Global FL round number | |
| `num_expected_servers` | Expected number of servers | |
| `num_present_servers` | Actual servers that reported | |
| `total_examples` | Total training examples | |
| `aggregation_time_s` | Time for FedAvg aggregation | |
| `clustering_enabled` | Whether clustering is on (0/1) | |
| `n_clusters` | Number of clusters formed | |
| `cluster_method` | Clustering method used | |
| `cluster_tau` | Clustering threshold | |
| `bytes_up_from_proxies` | Bytes uploaded from proxies | |
| `bytes_down_to_proxies` | Bytes sent to proxies | |
| `max_proxy_comp_time_s` | Max proxy compute time | **NEW** |
| `total_proxy_comp_time_s` | Total proxy compute time | **NEW** |
| `actual_comm_time_s` | Actual communication time | **NEW** |
| `estimated_comm_time_s` | Theoretical comm time @ 50Mbps | **NEW** |
| `round_wall_clock_s` | Total round wall clock time | |
| `timestamp` | ISO timestamp | |

---

## Bug Fixes

### 1. Duplicate CSV Column Fix (`fedge/leaf_server.py:679`)

**Before (Bug):**
```python
"acc_ci_lower": acc_ci_upper,  # Wrong! Writing acc_ci_upper twice
"acc_ci_upper": acc_ci_upper,
```

**After (Fixed):**
```python
"acc_ci_lower": acc_ci_lower,  # Correct
"acc_ci_upper": acc_ci_upper,
```

---

## Server Test Shard Evaluation

### Verification: Servers Evaluate on Their Own Shard (Not Full Dataset)

The `get_cifar10_test_loader()` function in `fedge/task.py` (lines 271-345) correctly:

1. **Requires server_id and num_servers:**
   ```python
   if server_id is None or num_servers is None:
       raise ValueError("This loader is shard-only: provide both server_id and num_servers.")
   ```

2. **Loads partition indices from JSON:**
   ```python
   with open(parts_json, "r") as f:
       mapping = json.load(f)
   ```

3. **Aggregates training indices for the server:**
   ```python
   for _client_id, client_indices in mapping[sid].items():
       server_train_indices.extend(client_indices)
   ```

4. **Maps to proportional test indices:**
   ```python
   server_test_indices = [
       min(int(idx * test_size / train_size), test_size - 1)
       for idx in server_train_indices
   ]
   ```

5. **Returns subset loader:**
   ```python
   test_subset = subset(data.test, server_test_indices)
   return make_loader(test_subset, batch_size=batch_size, shuffle=False)
   ```

### Usage in leaf_server.py
```python
# In aggregate_fit() - line 295
_testloader = get_cifar10_test_loader(
    batch_size=_batch,
    server_id=self.server_id,
    num_servers=self.num_servers
)
```

---

## Baseline Comparison Guide

### Configuration for Different Methods

| Method | prox_mu | scaffold_enabled | clustering | Description |
|--------|---------|------------------|------------|-------------|
| **FedProx** | 0.01 | false | false | Standard FedProx baseline |
| **HierFL-FedAvg** | 0.0 | false | false | Hierarchical FL with FedAvg only |
| **Fedge (Yours)** | 0.01 | true | true | Full hierarchical FL with SCAFFOLD + clustering |

### Running FedProx Baseline
```toml
# pyproject.toml modifications for FedProx baseline
[tool.flwr.hierarchy]
prox_mu = 0.01
scaffold_enabled = false

[tool.flwr.cloud_cluster]
enable = false
```

### Running HierFL-FedAvg Baseline
```toml
# pyproject.toml modifications for HierFL-FedAvg baseline
[tool.flwr.hierarchy]
prox_mu = 0.0
scaffold_enabled = false

[tool.flwr.cloud_cluster]
enable = false
```

### Running Your Fedge Method
```toml
# pyproject.toml (current configuration)
[tool.flwr.hierarchy]
prox_mu = 0.01
scaffold_enabled = true

[tool.flwr.cloud_cluster]
enable = true
start_round = 1
frequency = 1
method = "cosine_similarity"
tau = 0.20
```

### Key Metrics to Compare

1. **Accuracy vs. Rounds**: `server_acc` in server metrics CSV
2. **Communication Cost**: `actual_comm_time_sec` vs `estimated_comm_time_sec`
3. **Convergence Speed**: Rounds to reach target accuracy
4. **Total Communication**: Sum of `total_bytes_up + total_bytes_down`

---

## File Changes Summary

| File | Changes |
|------|---------|
| `fedge/task.py` | Replaced 6-layer CNN with LeNet-5 (~62K params) |
| `pyproject.toml` | Changed `prox_mu` (0.0→0.01), `alpha_client` (0.7→0.5) |
| `fedge/leaf_server.py` | Added `_round_start_times`, actual comm time tracking, new CSV columns, fixed acc_ci_lower bug |
| `cloud_flower.py` | Added actual comm time tracking, new CSV columns |

### Lines Changed
- `fedge/task.py`: Lines 65-97 (model class)
- `pyproject.toml`: Lines 52, 72
- `fedge/leaf_server.py`: Lines 121, 311-329, 353-394, 472-473, 627-690
- `cloud_flower.py`: Lines 627-702

---

## Expected Improvements

With these changes, your Fedge method should demonstrate:

1. **Faster Convergence**: SCAFFOLD reduces gradient variance from non-IID data
2. **Lower Communication**: Hierarchical aggregation reduces cloud traffic
3. **Better Personalization**: Dynamic clustering provides tailored models per cluster
4. **Accurate Measurement**: Actual comm time captures real network behavior in Mininet

---

## Verification Checklist

- [x] Model: LeNet-5 with ~62K parameters
- [x] Dirichlet: alpha_client = 0.5 (matches FedProx)
- [x] FedProx: mu = 0.01 (enabled)
- [x] Communication: Actual time tracking (not just bytes)
- [x] Evaluation: Server evaluates on its own test shard
- [x] CSV: All metrics recorded correctly
- [x] Bug: acc_ci_lower fixed

---

*Generated for MiniNet-Fedge baseline comparison setup*
