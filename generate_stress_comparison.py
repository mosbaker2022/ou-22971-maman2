"""
Generate comparison showing Normal vs Stress conditions.
Shows how blocking and async perform under normal (2s slow zones) vs stress (5s slow zones).
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys

def load_mode_data(mode):
    """Load metrics and summary for a specific mode."""
    results_dir = Path("results")
    
    metrics_file = results_dir / f"metrics_{mode}.csv"
    if not metrics_file.exists():
        print(f"❌ Missing: {metrics_file}")
        return None, None
    
    metrics_df = pd.read_csv(metrics_file)
    
    summary_file = results_dir / f"tick_summary_{mode}.json"
    if not summary_file.exists():
        print(f"❌ Missing: {summary_file}")
        return None, None
    
    with open(summary_file) as f:
        summary = json.load(f)
    
    return metrics_df, summary


def create_comparison():
    print("📊 Loading data...")
    
    # Load normal conditions
    blocking_metrics, blocking_summary = load_mode_data("blocking")
    async_metrics, async_summary = load_mode_data("async")
    
    # Load stress conditions
    stress_blocking_metrics, stress_blocking_summary = load_mode_data("stress_blocking")
    stress_async_metrics, stress_async_summary = load_mode_data("stress_async")
    
    if None in [blocking_summary, async_summary, stress_blocking_summary, stress_async_summary]:
        print("\n❌ Missing data! Run stress mode first.")
        return False
    
    print("✅ All data loaded!\n")
    
    # Create figure
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Normal vs Stress Conditions Comparison', fontsize=16, fontweight='bold')
    
    # 1. Latency Comparison - Normal Conditions
    ax1.bar(['Blocking\n(2s slow)', 'Async\n(2s slow)'], 
            [blocking_summary['mean_tick_latency_s'], async_summary['mean_tick_latency_s']],
            color=['blue', 'red'], alpha=0.7)
    ax1.set_ylabel('Mean Tick Latency (s)')
    ax1.set_title('Normal Conditions (4x skew)', fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    speedup_normal = blocking_summary['mean_tick_latency_s'] / async_summary['mean_tick_latency_s']
    ax1.text(1, async_summary['mean_tick_latency_s'], f'{speedup_normal:.2f}x faster', 
             ha='center', va='bottom', fontweight='bold', color='red')
    
    # 2. Latency Comparison - Stress Conditions
    ax2.bar(['Blocking\n(5s slow)', 'Async\n(5s slow)'], 
            [stress_blocking_summary['mean_tick_latency_s'], stress_async_summary['mean_tick_latency_s']],
            color=['darkblue', 'darkred'], alpha=0.7)
    ax2.set_ylabel('Mean Tick Latency (s)')
    ax2.set_title('Stress Conditions (100x skew)', fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    speedup_stress = stress_blocking_summary['mean_tick_latency_s'] / stress_async_summary['mean_tick_latency_s']
    ax2.text(1, stress_async_summary['mean_tick_latency_s'], f'{speedup_stress:.2f}x faster', 
             ha='center', va='bottom', fontweight='bold', color='darkred')
    
    # 3. Blocking: Normal vs Stress
    ax3.bar(['Normal\n(2s slow)', 'Stress\n(5s slow)'], 
            [blocking_summary['mean_tick_latency_s'], stress_blocking_summary['mean_tick_latency_s']],
            color=['blue', 'darkblue'], alpha=0.7)
    ax3.set_ylabel('Mean Tick Latency (s)')
    ax3.set_title('Blocking Mode: Impact of Skew', fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    slowdown = stress_blocking_summary['mean_tick_latency_s'] / blocking_summary['mean_tick_latency_s']
    ax3.text(1, stress_blocking_summary['mean_tick_latency_s'], f'{slowdown:.2f}x slower', 
             ha='center', va='bottom', fontweight='bold', color='darkblue')
    
    # 4. Async: Normal vs Stress
    ax4.bar(['Normal\n(2s slow)', 'Stress\n(5s slow)'], 
            [async_summary['mean_tick_latency_s'], stress_async_summary['mean_tick_latency_s']],
            color=['red', 'darkred'], alpha=0.7)
    ax4.set_ylabel('Mean Tick Latency (s)')
    ax4.set_title('Async Mode: Impact of Skew', fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    slowdown_async = stress_async_summary['mean_tick_latency_s'] / async_summary['mean_tick_latency_s']
    ax4.text(1, stress_async_summary['mean_tick_latency_s'], f'{slowdown_async:.2f}x slower', 
             ha='center', va='bottom', fontweight='bold', color='darkred')
    
    plt.tight_layout()
    
    output_file = Path("results") / "stress_comparison.png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✅ Comparison saved to: {output_file}")
    plt.close()
    
    # Print summary
    print("\n" + "="*80)
    print("STRESS TEST RESULTS")
    print("="*80)
    print(f"\nNORMAL CONDITIONS (2s slow zones, 4x skew):")
    print(f"  Blocking: {blocking_summary['mean_tick_latency_s']:.2f}s")
    print(f"  Async:    {async_summary['mean_tick_latency_s']:.2f}s ({speedup_normal:.2f}x faster)")
    
    print(f"\nSTRESS CONDITIONS (5s slow zones, 100x skew):")
    print(f"  Blocking: {stress_blocking_summary['mean_tick_latency_s']:.2f}s")
    print(f"  Async:    {stress_async_summary['mean_tick_latency_s']:.2f}s ({speedup_stress:.2f}x faster)")
    
    print(f"\nIMPACT OF EXTREME SKEW:")
    print(f"  Blocking: {slowdown:.2f}x slower under stress")
    print(f"  Async:    {slowdown_async:.2f}x slower under stress")
    
    print(f"\nKEY INSIGHT:")
    print(f"  Async advantage INCREASES with skew!")
    print(f"  Normal: {speedup_normal:.2f}x faster")
    print(f"  Stress: {speedup_stress:.2f}x faster")
    print("="*80 + "\n")
    
    return True


if __name__ == "__main__":
    success = create_comparison()
    if success:
        print("📊 Open: results/stress_comparison.png")
    else:
        sys.exit(1)
