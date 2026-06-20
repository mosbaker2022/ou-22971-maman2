"""
Replay execution script for TLC Green Taxi recommendation system.
Supports blocking, async, and stress test modes.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import ray
import psutil
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class ZoneSnapshot:
    zone_id: int
    tick_id: int
    recent_demand: List[int]
    baseline_demand: float
    hour_of_day: int
    day_of_week: int


@dataclass
class DecisionPayload:
    zone_id: int
    tick_id: int
    decision: str
    task_latency_s: float
    timestamp: float


@ray.remote
class ZoneActor:
    def __init__(self, zone_id: int, replay_data: pd.DataFrame, baseline_data: pd.DataFrame):
        self.zone_id = zone_id
        self.replay_data = replay_data.sort_values("tick_id").reset_index(drop=True)
        self.baseline_data = baseline_data
        
        self.active_tick_id: Optional[int] = None
        self.accepted_decisions: Dict[int, str] = {}
        self.recent_demand_history: List[int] = []
        self.current_tick_decision: Optional[str] = None
        
        self.duplicate_reports = 0
        self.late_reports = 0
        self.fallback_count = 0
        
        self.replay_cursor = 0

    def set_active_tick(self, tick_id: int) -> None:
        self.active_tick_id = tick_id
        self.current_tick_decision = None

    def get_snapshot(self, tick_id: int) -> Dict[str, Any]:
        if tick_id >= len(self.replay_data):
            return None
        
        row = self.replay_data.iloc[tick_id]
        hour_of_day = row["hour_of_day"]
        day_of_week = row["day_of_week"]
        
        baseline_match = self.baseline_data[
            (self.baseline_data["hour_of_day"] == hour_of_day) &
            (self.baseline_data["day_of_week"] == day_of_week)
        ]
        baseline_demand = baseline_match["avg_demand"].iloc[0] if not baseline_match.empty else 1.0
        
        snapshot = ZoneSnapshot(
            zone_id=self.zone_id,
            tick_id=tick_id,
            recent_demand=self.recent_demand_history[-4:] if self.recent_demand_history else [],
            baseline_demand=baseline_demand,
            hour_of_day=hour_of_day,
            day_of_week=day_of_week,
        )
        return asdict(snapshot)

    def report_decision(self, tick_id: int, decision: str) -> Dict[str, Any]:
        if tick_id != self.active_tick_id:
            self.late_reports += 1
            return {"accepted": False, "reason": "late", "active_tick": self.active_tick_id}
        
        if self.current_tick_decision is not None:
            self.duplicate_reports += 1
            return {"accepted": False, "reason": "duplicate", "existing_decision": self.current_tick_decision}
        
        self.current_tick_decision = decision
        return {"accepted": True, "decision": decision}

    def write_decision(self, tick_id: int, decision: str, used_fallback: bool = False) -> None:
        if tick_id in self.accepted_decisions:
            return
        
        self.accepted_decisions[tick_id] = decision
        
        if used_fallback:
            self.fallback_count += 1
        
        if tick_id < len(self.replay_data):
            current_demand = int(self.replay_data.iloc[tick_id]["pickup_count"])
            self.recent_demand_history.append(current_demand)
            if len(self.recent_demand_history) > 8:
                self.recent_demand_history.pop(0)

    def finalize_tick(self, tick_id: int, fallback_policy: str) -> str:
        if self.current_tick_decision is not None:
            decision = self.current_tick_decision
            self.write_decision(tick_id, decision, used_fallback=False)
        else:
            decision = self._apply_fallback(fallback_policy)
            self.write_decision(tick_id, decision, used_fallback=True)
        
        return decision

    def _apply_fallback(self, policy: str) -> str:
        if policy == "previous_else_ok":
            if self.accepted_decisions:
                last_tick = max(self.accepted_decisions.keys())
                return self.accepted_decisions[last_tick]
            return "OK"
        elif policy == "always_previous":
            if self.accepted_decisions:
                last_tick = max(self.accepted_decisions.keys())
                return self.accepted_decisions[last_tick]
            return "OK"
        else:
            return "OK"

    def has_decision_for_tick(self, tick_id: int) -> bool:
        return self.current_tick_decision is not None if tick_id == self.active_tick_id else False

    def get_metrics(self) -> Dict[str, int]:
        return {
            "zone_id": self.zone_id,
            "duplicate_reports": self.duplicate_reports,
            "late_reports": self.late_reports,
            "fallback_count": self.fallback_count,
            "total_decisions": len(self.accepted_decisions),
        }

    def get_all_decisions(self) -> Dict[int, str]:
        return self.accepted_decisions.copy()


@ray.remote
def score_zone(snapshot: dict, slow_zones: set, slow_zone_sleep_s: float) -> dict:
    start_time = time.time()
    
    zone_id = snapshot["zone_id"]
    if zone_id in slow_zones:
        time.sleep(slow_zone_sleep_s)
    
    recent_demand = snapshot["recent_demand"]
    baseline_demand = snapshot["baseline_demand"]
    
    if not recent_demand:
        decision = "OK"
    else:
        recent_avg = sum(recent_demand) / len(recent_demand)
        threshold = baseline_demand * 1.3
        decision = "NEED" if recent_avg > threshold else "OK"
    
    latency = time.time() - start_time
    
    payload = DecisionPayload(
        zone_id=zone_id,
        tick_id=snapshot["tick_id"],
        decision=decision,
        task_latency_s=latency,
        timestamp=time.time(),
    )
    return asdict(payload)


def run_blocking(prepared_dir: Path, output_dir: Path, args: argparse.Namespace) -> None:
    logger.info("Starting BLOCKING mode...")
    
    with open(prepared_dir / "active_zones.json") as f:
        active_zones = json.load(f)
    
    baseline_df = pd.read_parquet(prepared_dir / "baseline_data.parquet")
    replay_df = pd.read_parquet(prepared_dir / "replay_data.parquet")
    
    max_tick = replay_df["tick_id"].max()
    logger.info(f"Replay has {max_tick + 1} ticks")
    
    random.seed(args.seed)
    n_slow_zones = int(len(active_zones) * args.slow_zone_fraction)
    slow_zones = set(random.sample(active_zones, n_slow_zones))
    logger.info(f"Slow zones ({n_slow_zones}): {sorted(slow_zones)}")
    
    actors = {}
    for zone_id in active_zones:
        zone_replay = replay_df[replay_df["zone_id"] == zone_id].copy()
        zone_baseline = baseline_df[baseline_df["zone_id"] == zone_id].copy()
        actors[zone_id] = ZoneActor.remote(zone_id, zone_replay, zone_baseline)
    
    tick_metrics = []
    latency_log = []
    system_metrics = []
    start_time = time.time()
    
    num_ticks = min(args.num_ticks, max_tick + 1)
    
    for tick_id in range(num_ticks):
        # Step 1: Collect system metrics (CPU, memory) for performance analysis
        system_metrics.append({
            'timestamp': time.time() - start_time,
            'cpu_percent': psutil.cpu_percent(interval=0.1),
            'memory_percent': psutil.virtual_memory().percent,
            'cpu_per_core': psutil.cpu_percent(interval=0.1, percpu=True)
        })
        
        # Step 2: Start tick timer to measure total tick latency
        tick_start = time.time()
        logger.info(f"\n=== Tick {tick_id} (BLOCKING) ===")
        
        # Step 3: Activate this tick in all ZoneActors (prepare actors for new tick)
        ray.get([actor.set_active_tick.remote(tick_id) for actor in actors.values()])
        
        # Step 4: Get snapshots from all zones (current state: baseline + recent demand)
        snapshots = ray.get([actor.get_snapshot.remote(tick_id) for actor in actors.values()])
        snapshots = [s for s in snapshots if s is not None]
        
        # Step 5: Launch scoring tasks in parallel (non-blocking - returns immediately)
        # Each task runs on a worker node, slow zones will sleep for 2.0s
        task_refs = [score_zone.remote(snap, slow_zones, args.slow_zone_sleep_s) for snap in snapshots]
        
        # Step 6: BLOCKING POINT - Wait for ALL tasks to complete
        # This is where blocking mode waits for the slowest zone (~2.0s)
        # Even if 15 zones finish in 0.05s, we wait for the 5 slow zones
        results = ray.get(task_refs)
        
        # Step 7: Process all results and write decisions to actors
        # In blocking mode, all zones complete, so no fallback needed
        for result in results:
            zone_id = result["zone_id"]
            decision = result["decision"]
            latency_log.append(result)
            ray.get(actors[zone_id].write_decision.remote(tick_id, decision, False))
        
        # Step 8: Calculate tick latency (total time for this tick)
        tick_latency = time.time() - tick_start
        
        # Step 9: Calculate zone-level metrics and skew ratio
        zone_latencies = [r["task_latency_s"] for r in results]
        mean_latency = sum(zone_latencies) / len(zone_latencies) if zone_latencies else 0
        max_latency = max(zone_latencies) if zone_latencies else 0
        skew_ratio = max_latency / mean_latency if mean_latency > 0 else 1.0
        
        # Step 10: Store metrics for this tick
        tick_metrics.append({
            "tick_id": tick_id,
            "mode": "blocking",
            "tick_latency_s": tick_latency,
            "mean_zone_latency_s": mean_latency,
            "max_zone_latency_s": max_latency,
            "skew_ratio": skew_ratio,
            "zones_completed": len(results),  # Always 20 in blocking mode
            "zones_fallback": 0,              # Always 0 in blocking mode (no timeouts)
        })
        
        logger.info(f"Tick {tick_id} complete: {tick_latency:.3f}s, mean zone: {mean_latency:.3f}s, max zone: {max_latency:.3f}s")
    
    _write_artifacts(output_dir, "blocking", actors, tick_metrics, latency_log, args, system_metrics)
    logger.info("BLOCKING mode complete!")


def run_async(prepared_dir: Path, output_dir: Path, args: argparse.Namespace) -> None:
    logger.info("Starting ASYNC mode...")
    
    with open(prepared_dir / "active_zones.json") as f:
        active_zones = json.load(f)
    
    baseline_df = pd.read_parquet(prepared_dir / "baseline_data.parquet")
    replay_df = pd.read_parquet(prepared_dir / "replay_data.parquet")
    
    max_tick = replay_df["tick_id"].max()
    logger.info(f"Replay has {max_tick + 1} ticks")
    
    random.seed(args.seed)
    n_slow_zones = int(len(active_zones) * args.slow_zone_fraction)
    slow_zones = set(random.sample(active_zones, n_slow_zones))
    logger.info(f"Slow zones ({n_slow_zones}): {sorted(slow_zones)}")
    
    actors = {}
    for zone_id in active_zones:
        zone_replay = replay_df[replay_df["zone_id"] == zone_id].copy()
        zone_baseline = baseline_df[baseline_df["zone_id"] == zone_id].copy()
        actors[zone_id] = ZoneActor.remote(zone_id, zone_replay, zone_baseline)
    
    tick_metrics = []
    latency_log = []
    system_metrics = []
    start_time = time.time()
    
    num_ticks = min(args.num_ticks, max_tick + 1)
    
    for tick_id in range(num_ticks):
        # Step 1: Collect system metrics (CPU, memory) for performance analysis
        system_metrics.append({
            'timestamp': time.time() - start_time,
            'cpu_percent': psutil.cpu_percent(interval=0.1),
            'memory_percent': psutil.virtual_memory().percent,
            'cpu_per_core': psutil.cpu_percent(interval=0.1, percpu=True)
        })
        
        # Step 2: Start tick timer to measure total tick latency
        tick_start = time.time()
        logger.info(f"\n=== Tick {tick_id} (ASYNC) ===")
        
        # Step 3: Activate this tick in all ZoneActors
        ray.get([actor.set_active_tick.remote(tick_id) for actor in actors.values()])
        
        # Step 4: Get snapshots from all zones
        snapshots = ray.get([actor.get_snapshot.remote(tick_id) for actor in actors.values()])
        snapshots = [s for s in snapshots if s is not None]
        
        # Step 5: Launch scoring tasks in parallel (non-blocking)
        # Store task references in a dict to track which zone each task belongs to
        task_refs = {}
        for snap in snapshots:
            zone_id = snap["zone_id"]
            ref = score_zone.remote(snap, slow_zones, args.slow_zone_sleep_s)
            task_refs[ref] = zone_id
        
        # Step 6: Initialize async tracking variables
        pending = list(task_refs.keys())  # Tasks not yet completed
        completed_zones = set()           # Zones that finished before timeout
        task_results = []                 # Results from completed tasks
        
        # Step 7: Set timeout deadline and completion target
        deadline = time.time() + args.tick_timeout_s  # Timeout after 1.0s
        target_completion = int(len(active_zones) * args.completion_fraction)  # 75% of zones
        
        # Step 8: ASYNC LOOP - Wait for tasks with timeout (KEY DIFFERENCE from blocking!)
        # Exit when: (1) all tasks done, OR (2) 75% complete, OR (3) timeout reached
        while pending and len(completed_zones) < target_completion and time.time() < deadline:
            # ray.wait() is NON-BLOCKING - only waits 0.1s then returns whatever is ready
            ready, pending = ray.wait(pending, num_returns=1, timeout=0.1)
            
            # Step 9: Process completed tasks as they arrive
            for ref in ready:
                result = ray.get(ref)
                zone_id = task_refs[ref]
                decision = result["decision"]
                
                # Report decision to actor (may be rejected if too late)
                report_status = ray.get(actors[zone_id].report_decision.remote(tick_id, decision))
                
                if report_status["accepted"]:
                    completed_zones.add(zone_id)
                    task_results.append(result)
                    latency_log.append(result)
        
        # Step 10: Identify zones that didn't complete (will use fallback)
        zones_with_fallback = []
        for zone_id in active_zones:
            if zone_id not in completed_zones:
                zones_with_fallback.append(zone_id)
        
        # Step 11: Finalize tick - apply fallback policy to incomplete zones
        # Zones that didn't complete will reuse their previous decision
        finalized_decisions = ray.get([
            actors[zone_id].finalize_tick.remote(tick_id, args.fallback_policy)
            for zone_id in active_zones
        ])
        
        # Step 12: Calculate tick latency (total time for this tick)
        tick_latency = time.time() - tick_start
        
        # Step 13: Calculate zone-level metrics (only for completed zones)
        zone_latencies = [r["task_latency_s"] for r in task_results]
        mean_latency = sum(zone_latencies) / len(zone_latencies) if zone_latencies else 0
        max_latency = max(zone_latencies) if zone_latencies else 0
        skew_ratio = max_latency / mean_latency if mean_latency > 0 else 1.0
        
        # Step 14: Store metrics for this tick
        tick_metrics.append({
            "tick_id": tick_id,
            "mode": "async",
            "tick_latency_s": tick_latency,
            "mean_zone_latency_s": mean_latency,
            "max_zone_latency_s": max_latency,
            "skew_ratio": skew_ratio,
            "zones_completed": len(completed_zones),      # Zones that finished before timeout
            "zones_fallback": len(zones_with_fallback),   # Zones that used fallback
        })
        
        logger.info(f"Tick {tick_id} complete: {tick_latency:.3f}s, completed: {len(completed_zones)}/{len(active_zones)}, fallback: {len(zones_with_fallback)}")
    
    mode_name = getattr(args, 'mode', 'async')  # Use args.mode if available, default to 'async'
    _write_artifacts(output_dir, mode_name, actors, tick_metrics, latency_log, args, system_metrics)
    logger.info(f"{mode_name.upper()} mode complete!")


def run_stress(prepared_dir: Path, output_dir: Path, args: argparse.Namespace) -> None:
    logger.info("Starting STRESS mode (extreme skew test)...")
    logger.info("This will run BOTH blocking and async under extreme skew conditions")
    
    # Configure stress parameters (extreme skew)
    stress_args_blocking = argparse.Namespace(**vars(args))
    stress_args_blocking.slow_zone_fraction = 0.25  # Same 25% as normal
    stress_args_blocking.slow_zone_sleep_s = 5.0    # MUCH slower (5s vs 2s) = extreme skew!
    stress_args_blocking.mode = "stress_blocking"   # Write files with 'stress_blocking' prefix
    
    stress_args_async = argparse.Namespace(**vars(args))
    stress_args_async.slow_zone_fraction = 0.25
    stress_args_async.slow_zone_sleep_s = 5.0
    stress_args_async.tick_timeout_s = 1.5          # Timeout for async
    stress_args_async.mode = "stress_async"         # Write files with 'stress_async' prefix
    
    logger.info(f"Stress settings: slow_zone_fraction={stress_args_blocking.slow_zone_fraction}, slow_zone_sleep_s={stress_args_blocking.slow_zone_sleep_s}")
    logger.info(f"Expected skew ratio: ~100x (5.0s / 0.05s)")
    
    # Run blocking under stress
    logger.info("\n" + "="*80)
    logger.info("Running BLOCKING mode under STRESS conditions...")
    logger.info("="*80)
    run_blocking(prepared_dir, output_dir, stress_args_blocking)
    
    # Run async under stress
    logger.info("\n" + "="*80)
    logger.info("Running ASYNC mode under STRESS conditions...")
    logger.info("="*80)
    run_async(prepared_dir, output_dir, stress_args_async)


def _convert_to_python_types(obj):
    """Convert numpy/pandas types to Python native types for JSON serialization."""
    if isinstance(obj, (np.integer, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: _convert_to_python_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_to_python_types(item) for item in obj]
    return obj


def _create_performance_charts(output_dir: Path, mode: str, system_metrics: List[Dict]) -> None:
    """Create performance visualization charts from collected system metrics."""
    if not system_metrics:
        logger.warning("No system metrics to visualize")
        return
    
    df = pd.DataFrame(system_metrics)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'System Performance - {mode.upper()} Mode', fontsize=16)
    
    # CPU Usage over time
    axes[0, 0].plot(df['timestamp'], df['cpu_percent'], 'b-', linewidth=2)
    axes[0, 0].set_title('CPU Usage Over Time')
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('CPU %')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].fill_between(df['timestamp'], df['cpu_percent'], alpha=0.3)
    
    # Memory Usage over time
    axes[0, 1].plot(df['timestamp'], df['memory_percent'], 'g-', linewidth=2)
    axes[0, 1].set_title('Memory Usage Over Time')
    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].set_ylabel('Memory %')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].fill_between(df['timestamp'], df['memory_percent'], alpha=0.3, color='green')
    
    # CPU per core
    if 'cpu_per_core' in df.columns and df['cpu_per_core'].iloc[0]:
        cpu_cores = pd.DataFrame(df['cpu_per_core'].tolist())
        for i in range(min(4, len(cpu_cores.columns))):  # Show up to 4 cores
            axes[1, 0].plot(df['timestamp'], cpu_cores[i], label=f'Core {i}', linewidth=1.5)
        axes[1, 0].set_title('CPU Usage Per Core')
        axes[1, 0].set_xlabel('Time (s)')
        axes[1, 0].set_ylabel('CPU %')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    else:
        axes[1, 0].text(0.5, 0.5, 'Per-core data not available', 
                       ha='center', va='center', transform=axes[1, 0].transAxes)
    
    # Summary statistics
    summary_text = f"""
    Performance Summary:
    
    CPU:
      Mean: {df['cpu_percent'].mean():.1f}%
      Max: {df['cpu_percent'].max():.1f}%
      Min: {df['cpu_percent'].min():.1f}%
    
    Memory:
      Mean: {df['memory_percent'].mean():.1f}%
      Max: {df['memory_percent'].max():.1f}%
      Min: {df['memory_percent'].min():.1f}%
    
    Duration: {df['timestamp'].max():.1f}s
    Samples: {len(df)}
    """
    axes[1, 1].text(0.1, 0.5, summary_text, fontsize=10, family='monospace',
                   verticalalignment='center', transform=axes[1, 1].transAxes)
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    chart_path = output_dir / f"performance_chart_{mode}.png"
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Performance chart saved to {chart_path}")


def _write_artifacts(output_dir: Path, mode: str, actors: Dict, tick_metrics: List, latency_log: List, args: argparse.Namespace, system_metrics: List[Dict] = None) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate performance charts if system metrics were collected
    if system_metrics:
        _create_performance_charts(output_dir, mode, system_metrics)
        # Save raw system metrics
        with open(output_dir / f"system_metrics_{mode}.json", "w") as f:
            json.dump(_convert_to_python_types(system_metrics), f, indent=2)
    
    run_config = {
        "mode": mode,
        "max_inflight_zones": int(args.max_inflight_zones),
        "tick_timeout_s": float(args.tick_timeout_s),
        "completion_fraction": float(args.completion_fraction),
        "slow_zone_fraction": float(args.slow_zone_fraction),
        "slow_zone_sleep_s": float(args.slow_zone_sleep_s),
        "fallback_policy": args.fallback_policy,
        "seed": int(args.seed),
    }
    with open(output_dir / f"run_config_{mode}.json", "w") as f:
        json.dump(run_config, f, indent=2)
    
    metrics_df = pd.DataFrame(tick_metrics)
    metrics_df.to_csv(output_dir / f"metrics_{mode}.csv", index=False)
    
    with open(output_dir / f"latency_log_{mode}.json", "w") as f:
        json.dump(_convert_to_python_types(latency_log), f, indent=2)
    
    actor_metrics = ray.get([actor.get_metrics.remote() for actor in actors.values()])
    with open(output_dir / f"actor_metrics_{mode}.json", "w") as f:
        json.dump(_convert_to_python_types(actor_metrics), f, indent=2)
    
    all_decisions = {}
    for zone_id, actor in actors.items():
        decisions = ray.get(actor.get_all_decisions.remote())
        all_decisions[str(zone_id)] = {str(k): v for k, v in decisions.items()}
    
    with open(output_dir / f"decisions_{mode}.json", "w") as f:
        json.dump(all_decisions, f, indent=2)
    
    summary = {
        "mode": mode,
        "total_ticks": int(len(tick_metrics)),
        "mean_tick_latency_s": float(metrics_df["tick_latency_s"].mean()),
        "max_tick_latency_s": float(metrics_df["tick_latency_s"].max()),
        "mean_skew_ratio": float(metrics_df["skew_ratio"].mean()),
        "total_fallbacks": int(metrics_df["zones_fallback"].sum()),
        "total_late_reports": int(sum(m["late_reports"] for m in actor_metrics)),
        "total_duplicate_reports": int(sum(m["duplicate_reports"] for m in actor_metrics)),
    }
    with open(output_dir / f"tick_summary_{mode}.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"Artifacts written to {output_dir}")
    logger.info(f"Summary: {summary}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run TLC Green Taxi replay with blocking, async, or stress mode"
    )
    parser.add_argument("--prepared-dir", type=Path, required=True,
                       help="Directory containing prepared assets")
    parser.add_argument("--output-dir", type=Path, required=True,
                       help="Directory to write output artifacts")
    parser.add_argument("--mode", choices=("blocking", "async", "stress"), required=True,
                       help="Execution mode")
    parser.add_argument("--max-inflight-zones", type=int, default=4,
                       help="Max concurrent zone tasks (default: 4)")
    parser.add_argument("--tick-timeout-s", type=float, default=1.0,
                       help="Tick timeout in seconds (default: 1.0)")
    parser.add_argument("--completion-fraction", type=float, default=0.75,
                       help="Fraction of zones to complete before finalizing (default: 0.75)")
    parser.add_argument("--slow-zone-fraction", type=float, default=0.25,
                       help="Fraction of zones to make slow (default: 0.25)")
    parser.add_argument("--slow-zone-sleep-s", type=float, default=2.0,
                       help="Sleep duration for slow zones (default: 2.0)")
    parser.add_argument("--fallback-policy", default="previous_else_ok",
                       help="Fallback policy for late zones (default: previous_else_ok)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed (default: 42)")
    parser.add_argument("--num-ticks", type=int, default=40,
                       help="Number of ticks to run (default: 40)")
    parser.add_argument("--ray-address", default=None,
                       help="Ray cluster address (default: None, starts local)")
    
    args = parser.parse_args()
    
    # Only initialize Ray if not already in a Ray cluster (e.g., when using ray job submit)
    if not ray.is_initialized():
        if args.ray_address:
            ray.init(address=args.ray_address, ignore_reinit_error=True)
        else:
            ray.init(
                ignore_reinit_error=True,
                logging_level="ERROR"
            )
    
    try:
        if args.mode == "blocking":
            run_blocking(args.prepared_dir, args.output_dir, args)
        elif args.mode == "async":
            run_async(args.prepared_dir, args.output_dir, args)
        else:
            run_stress(args.prepared_dir, args.output_dir, args)
    finally:
        # Only shutdown if we initialized it
        if not args.ray_address:
            ray.shutdown()
    
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
