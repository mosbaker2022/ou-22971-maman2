"""
Data preparation script for TLC Green Taxi replay system.
Validates adjacent months, selects active zones, and builds baseline/replay assets.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import pandas as pd


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def prepare_assets(
    reference_parquet: Path,
    replay_parquet: Path,
    output_dir: Path,
    n_zones: int = 20,
    seed: int = 42,
) -> None:
    logger.info("Loading parquet files...")
    ref_df = pd.read_parquet(reference_parquet)
    replay_df = pd.read_parquet(replay_parquet)
    
    logger.info("Validating adjacent months...")
    ref_df["pickup_datetime"] = pd.to_datetime(ref_df["lpep_pickup_datetime"])
    replay_df["pickup_datetime"] = pd.to_datetime(replay_df["lpep_pickup_datetime"])
    
    ref_month = ref_df["pickup_datetime"].dt.to_period("M").mode()[0]
    replay_month = replay_df["pickup_datetime"].dt.to_period("M").mode()[0]
    
    if (replay_month - ref_month).n != 1:
        raise ValueError(f"Months are not adjacent: {ref_month} and {replay_month}")
    
    logger.info(f"Reference month: {ref_month}, Replay month: {replay_month}")
    
    logger.info("Selecting active zones...")
    zone_counts = ref_df["PULocationID"].value_counts()
    random.seed(seed)
    top_zones = zone_counts.head(n_zones * 2).index.tolist()
    active_zones = sorted(random.sample(top_zones, min(n_zones, len(top_zones))))
    
    logger.info(f"Selected {len(active_zones)} active zones: {active_zones[:5]}...")
    
    logger.info("Building reference baselines...")
    ref_df = ref_df[ref_df["PULocationID"].isin(active_zones)].copy()
    ref_df["hour_of_day"] = ref_df["pickup_datetime"].dt.hour
    ref_df["day_of_week"] = ref_df["pickup_datetime"].dt.dayofweek
    
    baseline_data = ref_df.groupby(["PULocationID", "hour_of_day", "day_of_week"]).size().reset_index(name="avg_demand")
    baseline_data.columns = ["zone_id", "hour_of_day", "day_of_week", "avg_demand"]
    
    logger.info("Aggregating replay data into 15-minute ticks...")
    replay_df = replay_df[replay_df["PULocationID"].isin(active_zones)].copy()
    replay_df["tick_time"] = replay_df["pickup_datetime"].dt.floor("15min")
    replay_df["hour_of_day"] = replay_df["pickup_datetime"].dt.hour
    replay_df["day_of_week"] = replay_df["pickup_datetime"].dt.dayofweek
    
    replay_agg = replay_df.groupby(["PULocationID", "tick_time"]).agg({
        "hour_of_day": "first",
        "day_of_week": "first",
    }).reset_index()
    replay_agg["pickup_count"] = replay_df.groupby(["PULocationID", "tick_time"]).size().values
    replay_agg.columns = ["zone_id", "tick_time", "hour_of_day", "day_of_week", "pickup_count"]
    
    all_ticks = sorted(replay_agg["tick_time"].unique())
    tick_mapping = {tick: idx for idx, tick in enumerate(all_ticks)}
    replay_agg["tick_id"] = replay_agg["tick_time"].map(tick_mapping)
    
    logger.info(f"Total ticks: {len(all_ticks)}")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("Writing prepared assets...")
    with open(output_dir / "active_zones.json", "w") as f:
        json.dump(active_zones, f)
    
    baseline_data.to_parquet(output_dir / "baseline_data.parquet", index=False)
    replay_agg.to_parquet(output_dir / "replay_data.parquet", index=False)
    
    with open(output_dir / "tick_mapping.json", "w") as f:
        json.dump({str(k): v for k, v in tick_mapping.items()}, f)
    
    logger.info("Preparation complete!")
    
    sample_tick = 10
    sample_validation = replay_agg[replay_agg["tick_id"] == sample_tick]
    logger.info(f"Validation sample (tick {sample_tick}): {len(sample_validation)} zones with data")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare TLC Green Taxi data for replay execution"
    )
    parser.add_argument("--reference-parquet", type=Path, required=True,
                       help="Path to reference month parquet file")
    parser.add_argument("--replay-parquet", type=Path, required=True,
                       help="Path to replay month parquet file")
    parser.add_argument("--output-dir", type=Path, required=True,
                       help="Directory to write prepared assets")
    parser.add_argument("--n-zones", type=int, default=20,
                       help="Number of active zones to select (default: 20)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for deterministic zone selection (default: 42)")
    
    args = parser.parse_args()
    
    prepare_assets(
        args.reference_parquet,
        args.replay_parquet,
        args.output_dir,
        args.n_zones,
        args.seed,
    )
    
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
