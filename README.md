# Ray Capstone Project: TLC-backed Per-Zone Recommendations Under Skew

A distributed system for analyzing NYC Green Taxi demand patterns and providing zone-level recommendations using Ray actors and tasks.

## Overview

This project implements a replay-based recommendation system that:
- Processes historical NYC TLC Green Taxi data
- Generates per-zone recommendations (`NEED` or `OK`) based on demand patterns
- Compares blocking vs. asynchronous execution strategies
- Handles skew, late arrivals, and partial readiness gracefully

## Architecture

### Components

1. **ZoneActor**: Ray actor managing per-zone state
   - Owns mutable zone state (demand history, decisions)
   - Handles idempotent writes by `(zone_id, tick_id)`
   - Tracks duplicate/late reports and fallback usage

2. **score_zone**: Ray remote task for decision logic
   - Compares recent demand vs. baseline
   - Returns `NEED` if demand exceeds 130% of baseline, else `OK`
   - Simulates skew with configurable sleep delays

3. **Driver Loop**: Orchestrates tick progression
   - **Blocking mode**: Waits for all zones before finalizing
   - **Async mode**: Uses `ray.wait()` polling with partial-readiness policy
   - **Stress mode**: Async with harsher skew settings

### Decision Rule

```python
if recent_avg_demand > baseline_demand * 1.3:
    decision = "NEED"
else:
    decision = "OK"
```

### Partial-Readiness Policy

The async controller finalizes ticks when:
- `completion_fraction` (default 75%) of zones complete, OR
- `tick_timeout_s` (default 2.0s) expires

Late zones use fallback policy:
- `previous_else_ok`: Use last decision, or `OK` if first tick
- `always_previous`: Same as above (default behavior)

## Setup

### Requirements

```bash
pip install ray pandas pyarrow
```

### Data Preparation

Download two adjacent months of NYC TLC Green Taxi parquet files:
- Reference month (e.g., January 2023)
- Replay month (e.g., February 2023)

Files available at: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

## Usage

### 1. Prepare Assets

```bash
python prepare.py \
  --reference-parquet data/green_tripdata_2023-01.parquet \
  --replay-parquet data/green_tripdata_2023-02.parquet \
  --output-dir prepared/ \
  --n-zones 20 \
  --seed 42
```

**Output:**
- `prepared/active_zones.json`: Selected zone IDs
- `prepared/baseline_data.parquet`: Reference baselines by zone/hour/day
- `prepared/replay_data.parquet`: Aggregated 15-min tick data
- `prepared/tick_mapping.json`: Tick timestamp mappings

### 2. Run Blocking Mode

```bash
python run.py \
  --prepared-dir prepared/ \
  --output-dir results/ \
  --mode blocking \
  --slow-zone-fraction 0.25 \
  --slow-zone-sleep-s 1.0 \
  --seed 42
```

**Behavior:**
- Controller waits for all zone tasks to complete
- Tick latency dominated by slowest zones
- No fallback usage (all zones complete)

### 3. Run Async Mode

```bash
python run.py \
  --prepared-dir prepared/ \
  --output-dir results/ \
  --mode async \
  --completion-fraction 0.75 \
  --tick-timeout-s 2.0 \
  --slow-zone-fraction 0.25 \
  --slow-zone-sleep-s 1.0 \
  --fallback-policy previous_else_ok \
  --seed 42
```

**Behavior:**
- Controller polls actor readiness with `ray.wait()`
- Finalizes tick when 75% complete or 2s timeout
- Late zones use fallback policy
- Lower sensitivity to stragglers

### 4. Run Stress Test

```bash
python run.py \
  --prepared-dir prepared/ \
  --output-dir results/ \
  --mode stress \
  --seed 42
```

**Behavior:**
- Async mode with harsher skew:
  - `slow_zone_fraction = 0.5` (50% slow zones)
  - `slow_zone_sleep_s = 2.0` (2s delay)
  - `tick_timeout_s = 3.0` (3s timeout)

### 5. Docker Cluster Execution (Recommended for Demo)

#### Quick Start:

```bash
# 1. Start 3-node Ray cluster (1 head + 2 workers)
docker-compose up -d

# 2. Verify cluster is running
docker-compose ps
# Open dashboard: http://localhost:8265

# 3. Submit job to cluster
ray job submit --address http://localhost:8265 \
  --working-dir . \
  -- python run.py --prepared-dir prepared/ --output-dir results/ --mode blocking --seed 42

# 4. Stop cluster
docker-compose down
```

#### Full Instructions:

See **`DOCKER_SETUP.md`** for:
- Complete setup guide
- Cluster configuration
- Monitoring with Ray Dashboard
- Troubleshooting
- Video demo recommendations

## Output Artifacts

Each run produces:

1. **`run_config_{mode}.json`**: Configuration parameters
2. **`metrics_{mode}.csv`**: Per-tick metrics
   - `tick_latency_s`: Total tick duration
   - `mean_zone_latency_s`: Average zone task latency
   - `max_zone_latency_s`: Slowest zone latency
   - `skew_ratio`: max/mean latency ratio
   - `zones_completed`: Zones finished before finalization
   - `zones_fallback`: Zones using fallback

3. **`latency_log_{mode}.json`**: Per-task latency records
4. **`actor_metrics_{mode}.json`**: Per-actor counters
   - `duplicate_reports`: Duplicate decision deliveries
   - `late_reports`: Reports after tick finalized
   - `fallback_count`: Fallback usage count

5. **`decisions_{mode}.json`**: All accepted decisions by zone/tick
6. **`tick_summary_{mode}.json`**: Aggregate statistics

## Key Features

### Fault Tolerance
- **Idempotent writes**: `write_decision()` checks `tick_id` before mutating
- **Duplicate handling**: Actors reject duplicate reports for same tick
- **Late arrival handling**: Actors reject reports for inactive ticks
- **Retry-safe tasks**: Scoring tasks are pure functions

### Skew Simulation
- Configurable fraction of slow zones
- Artificial sleep delays in scoring tasks
- Demonstrates blocking vs. async behavior under load

### Observability
- Detailed logging at tick and zone level
- Comprehensive metrics (latency, skew, fallback usage)
- JSON artifacts for post-run analysis

## Example Analysis

Compare blocking vs. async performance:

```python
import pandas as pd

blocking = pd.read_csv("results/metrics_blocking.csv")
async_df = pd.read_csv("results/metrics_async.csv")

print("Blocking - Mean tick latency:", blocking["tick_latency_s"].mean())
print("Async - Mean tick latency:", async_df["tick_latency_s"].mean())
print("Async - Total fallbacks:", async_df["zones_fallback"].sum())
```

**Expected Results:**
- Blocking: Higher tick latency, sensitive to stragglers
- Async: Lower tick latency, controlled fallback usage
- Stress: Blocking degrades sharply, async remains stable

## Design Decisions

### First-Tick Edge Case
When no previous decision exists, fallback returns `"OK"` (conservative default).

### Baseline Calculation
Reference baselines computed by `(zone_id, hour_of_day, day_of_week)` to capture temporal patterns.

### Tick Window
Fixed 15-minute windows balance granularity vs. data sparsity.

### Partial-Readiness Threshold
Default 75% completion balances responsiveness vs. data coverage.

## Project Structure

```
.
├── prepare.py           # Data preparation script
├── run.py               # Replay execution script
├── main.py              # Alternative: combined script with subcommands
├── requirements.txt     # Python dependencies
├── README.md            # This file
├── design_doc.md        # Full specification
├── prepared/            # Prepared assets (generated)
│   ├── active_zones.json
│   ├── baseline_data.parquet
│   ├── replay_data.parquet
│   └── tick_mapping.json
└── results/             # Output artifacts (generated)
    ├── run_config_*.json
    ├── metrics_*.csv
    ├── latency_log_*.json
    ├── actor_metrics_*.json
    ├── decisions_*.json
    └── tick_summary_*.json
```

## Troubleshooting

**Issue**: `ValueError: Months are not adjacent`
- **Solution**: Ensure parquet files are consecutive months (e.g., Jan + Feb)

**Issue**: Ray initialization fails
- **Solution**: Check Ray is installed: `pip install ray`
- For cluster mode, verify `ray-address` is correct

**Issue**: No data for some zones
- **Solution**: Increase `--n-zones` or use busier months

## License

Educational project for Ray distributed systems course.
