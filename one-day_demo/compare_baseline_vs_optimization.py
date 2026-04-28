from pathlib import Path
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parent

baseline_summary_path = root / "output" / "baseline" / "baseline_summary.csv"
optimization_summary_path = root / "output" / "optimization" / "hourly_optimization_summary_equal.csv"
optimization_hourly_path = root / "output" / "optimization" / "hourly_optimization_results_equal.csv"

output_dir = root / "output" / "metrics"
output_dir.mkdir(parents=True, exist_ok=True)

baseline_summary = pd.read_csv(baseline_summary_path).iloc[0]
optimization_summary = pd.read_csv(optimization_summary_path).iloc[0]
optimization_hourly = pd.read_csv(optimization_hourly_path)

# Energy for optimization: sum hourly energy
optimization_total_energy = float(
    pd.to_numeric(optimization_hourly["Energy_MWh"], errors="coerce").sum()
)

# Correct definition of "unprocessed demand" for the optimization model:
# delayed demand should NOT be counted as unprocessed.
# Therefore use only end-of-day remaining backlog.
if "Backlog" in optimization_hourly.columns:
    optimization_unprocessed = float(
        pd.to_numeric(optimization_hourly["Backlog"], errors="coerce").iloc[-1]
    )
else:
    optimization_unprocessed = 0.0

# Numerical cleanup: if solver leaves a tiny residual, treat it as zero
if abs(optimization_unprocessed) < 1e-6:
    optimization_unprocessed = 0.0

comparison = pd.DataFrame([
    {
        "Model": "Optimization",
        "Profit": float(optimization_summary["TrueProfit_without_penalty"]),
        "Energy_MWh": optimization_total_energy,
        "UnprocessedDemand": optimization_unprocessed,
    },
    {
        "Model": "Baseline",
        "Profit": float(baseline_summary["TrueProfit_without_penalty"]),
        "Energy_MWh": float(baseline_summary["TotalEnergy_MWh"]),
        "UnprocessedDemand": float(baseline_summary["TotalLostDemand"]),
    },
])

optimization_row = comparison.loc[comparison["Model"] == "Optimization"].iloc[0]
comparison["Profit_vs_Optimization"] = comparison["Profit"] - optimization_row["Profit"]
comparison["Energy_MWh_vs_Optimization"] = comparison["Energy_MWh"] - optimization_row["Energy_MWh"]
comparison["UnprocessedDemand_vs_Optimization"] = (
    comparison["UnprocessedDemand"] - optimization_row["UnprocessedDemand"]
)

csv_path = output_dir / "baseline_vs_optimization_metrics.csv"
txt_path = output_dir / "baseline_vs_optimization_metrics.txt"

comparison.to_csv(csv_path, index=False)

lines = []
lines.append("Baseline vs Optimization")
lines.append("=" * 60)
lines.append("Definition notes:")
lines.append("- Profit = TrueProfit_without_penalty")
lines.append("- Energy_MWh = total daily allocated energy")
lines.append("- UnprocessedDemand:")
lines.append("  * Optimization: end-of-day backlog only")
lines.append("  * Baseline: total lost demand")
lines.append("")
lines.append("Why the previous optimization unprocessed demand was wrong:")
lines.append("It used sum(max(Demand - TotalDone, 0)) hour by hour.")
lines.append("That counts delayed service as if it were permanently unprocessed.")
lines.append("For the optimization model, unmet demand can be shifted to backlog and")
lines.append("served later, so the correct measure is the final remaining backlog.")
lines.append("")

for _, row in comparison.iterrows():
    lines.append(f"Model: {row['Model']}")
    lines.append(f"  Profit: {row['Profit']:.6f}")
    lines.append(f"  Energy_MWh: {row['Energy_MWh']:.6f}")
    lines.append(f"  UnprocessedDemand: {row['UnprocessedDemand']:.6f}")
    lines.append(f"  Profit_vs_Optimization: {row['Profit_vs_Optimization']:.6f}")
    lines.append(f"  Energy_MWh_vs_Optimization: {row['Energy_MWh_vs_Optimization']:.6f}")
    lines.append(f"  UnprocessedDemand_vs_Optimization: {row['UnprocessedDemand_vs_Optimization']:.6f}")
    lines.append("-" * 60)

txt_path.write_text("\n".join(lines), encoding="utf-8")

print(f"Saved CSV: {csv_path}")
print(f"Saved TXT: {txt_path}")
