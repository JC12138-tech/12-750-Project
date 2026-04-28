"""
Compare monthly baseline and extended optimization outputs.

Run this after:
1. baseline_monthly.py
2. optimization_extended_monthly_v2.py

Expected files:
output/baseline_monthly/hourly_baseline_monthly_results.csv
output/baseline_monthly/daily_baseline_monthly_summary.csv
output/baseline_monthly/baseline_monthly_summary.csv

output/optimization_extended_monthly/hourly_optimization_extended_monthly_results.csv
output/optimization_extended_monthly/daily_optimization_extended_monthly_summary.csv
output/optimization_extended_monthly/optimization_extended_monthly_summary.csv

Outputs:
output/comparison_monthly/
"""

import os
import numpy as np
import pandas as pd


base_dir = os.path.dirname(os.path.abspath(__file__))

baseline_dir = os.path.join(base_dir, "output", "baseline_monthly")
opt_dir = os.path.join(base_dir, "output", "optimization_extended_monthly")
out_dir = os.path.join(base_dir, "output", "comparison_monthly")
os.makedirs(out_dir, exist_ok=True)

baseline_hourly_path = os.path.join(baseline_dir, "hourly_baseline_monthly_results.csv")
baseline_daily_path = os.path.join(baseline_dir, "daily_baseline_monthly_summary.csv")
baseline_summary_path = os.path.join(baseline_dir, "baseline_monthly_summary.csv")

opt_hourly_path = os.path.join(opt_dir, "hourly_optimization_extended_monthly_results.csv")
opt_daily_path = os.path.join(opt_dir, "daily_optimization_extended_monthly_summary.csv")
opt_summary_path = os.path.join(opt_dir, "optimization_extended_monthly_summary.csv")

for path in [
    baseline_hourly_path, baseline_daily_path, baseline_summary_path,
    opt_hourly_path, opt_daily_path, opt_summary_path
]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required output file not found:\n{path}")

b_h = pd.read_csv(baseline_hourly_path)
b_d = pd.read_csv(baseline_daily_path)
b_s = pd.read_csv(baseline_summary_path)

o_h = pd.read_csv(opt_hourly_path)
o_d = pd.read_csv(opt_daily_path)
o_s = pd.read_csv(opt_summary_path)


def safe_div(a, b):
    return np.nan if abs(b) < 1e-12 else a / b


def first_existing_col(df, candidates, default=None):
    for c in candidates:
        if c in df.columns:
            return c
    return default


def add_common_fields(hourly):
    hourly = hourly.copy()

    if "TotalDemand_Mtokens" not in hourly.columns:
        hourly["TotalDemand_Mtokens"] = (
            hourly.get("UrgentDemand_Mtokens", 0.0) +
            hourly.get("FlexibleDemand_Mtokens", 0.0)
        )

    if "TotalLost" not in hourly.columns:
        hourly["TotalLost"] = np.maximum(
            hourly["TotalDemand_Mtokens"] - hourly["TotalDone"], 0.0
        )

    if "Revenue" not in hourly.columns:
        hourly["Revenue"] = (
            3.77 * hourly.get("UrgentTotalDone", 0.0) +
            3.20 * hourly.get("FlexibleTotalDone", 0.0)
        )

    if "ElectricityCost" not in hourly.columns:
        hourly["ElectricityCost"] = hourly["Price_$_per_MWh"] * hourly["EnergyFacility_MWh"]

    if "DelayPenalty" not in hourly.columns:
        hourly["DelayPenalty"] = 0.0

    if "LostPenalty" not in hourly.columns:
        # For optimization output, lost is not always stored hourly. This estimate uses unprocessed by hour.
        urgent_lost = np.maximum(
            hourly.get("UrgentDemand_Mtokens", 0.0) - hourly.get("UrgentTotalDone", 0.0),
            0.0
        )
        flexible_lost = np.maximum(
            hourly.get("FlexibleDemand_Mtokens", 0.0) - hourly.get("FlexibleTotalDone", 0.0),
            0.0
        )
        hourly["LostPenalty"] = 20.0 * urgent_lost + 4.0 * flexible_lost

    if "Period" not in hourly.columns:
        h = hourly["Hour"].astype(int)
        hourly["Period"] = np.where(
            ((h >= 0) & (h <= 5)) | (h == 23),
            "super_off_peak",
            np.where((h >= 15) & (h <= 20), "peak", "off_peak")
        )

    return hourly


b_h = add_common_fields(b_h)
o_h = add_common_fields(o_h)


def overall_metrics(hourly, daily, summary, model_name):
    demand = float(hourly["TotalDemand_Mtokens"].sum())
    processed = float(hourly["TotalDone"].sum())

    if "TotalLostDemand_Mtokens" in summary.columns:
        lost = float(summary["TotalLostDemand_Mtokens"].iloc[0])
    else:
        lost = max(demand - processed, 0.0)

    facility_energy = float(hourly["EnergyFacility_MWh"].sum())
    compute_energy = float(hourly.get("EnergyCompute_MWh", pd.Series(0.0, index=hourly.index)).sum())
    cooling_energy = float(hourly.get("EnergyCooling_MWh", pd.Series(0.0, index=hourly.index)).sum())
    revenue = float(hourly["Revenue"].sum())
    elec_cost = float(hourly["ElectricityCost"].sum())

    if "DelayPenalty" in daily.columns:
        delay_penalty = float(daily["DelayPenalty"].sum())
    elif "TotalDelayPenalty" in summary.columns:
        delay_penalty = float(summary["TotalDelayPenalty"].iloc[0])
    else:
        delay_penalty = float(hourly["DelayPenalty"].sum())

    if "LostPenalty" in daily.columns:
        lost_penalty = float(daily["LostPenalty"].sum())
    elif "TotalLostPenalty" in summary.columns:
        lost_penalty = float(summary["TotalLostPenalty"].iloc[0])
    else:
        lost_penalty = float(hourly["LostPenalty"].sum())

    true_profit = revenue - elec_cost
    objective = true_profit - delay_penalty - lost_penalty
    on_hours = float(hourly.get("OnBinary", pd.Series(0.0, index=hourly.index)).sum())
    max_heat = float(hourly.get("HeatState", pd.Series(np.nan, index=hourly.index)).max())

    urgent_demand = float(hourly.get("UrgentDemand_Mtokens", pd.Series(0.0, index=hourly.index)).sum())
    flex_demand = float(hourly.get("FlexibleDemand_Mtokens", pd.Series(0.0, index=hourly.index)).sum())
    urgent_done = float(hourly.get("UrgentTotalDone", pd.Series(0.0, index=hourly.index)).sum())
    flex_done = float(hourly.get("FlexibleTotalDone", pd.Series(0.0, index=hourly.index)).sum())

    return {
        "Model": model_name,
        "TotalDemand_Mtokens": demand,
        "TotalProcessed_Mtokens": processed,
        "TotalLost_or_Unprocessed_Mtokens": lost,
        "ServiceRate": safe_div(processed, demand),
        "UrgentServiceRate": safe_div(urgent_done, urgent_demand),
        "FlexibleServiceRate": safe_div(flex_done, flex_demand),
        "TotalFacilityEnergy_MWh": facility_energy,
        "TotalComputeEnergy_MWh": compute_energy,
        "TotalCoolingEnergy_MWh": cooling_energy,
        "CoolingShare": safe_div(cooling_energy, facility_energy),
        "ElectricityCost": elec_cost,
        "Revenue": revenue,
        "TrueProfit_without_penalty": true_profit,
        "DelayPenalty": delay_penalty,
        "LostPenalty": lost_penalty,
        "ObjectiveValue_with_penalty": objective,
        "OperatingHours": on_hours,
        "AverageOperatingHoursPerDay": safe_div(on_hours, hourly["Day"].nunique()),
        "EnergyPerProcessedMtoken_MWh": safe_div(facility_energy, processed),
        "CostPerProcessedMtoken": safe_div(elec_cost, processed),
        "ProfitPerMWh": safe_div(true_profit, facility_energy),
        "MaxHeatState": max_heat,
        "PeakEnergy_MWh": float(hourly.loc[hourly["Period"] == "peak", "EnergyFacility_MWh"].sum()),
        "OffPeakEnergy_MWh": float(hourly.loc[hourly["Period"] == "off_peak", "EnergyFacility_MWh"].sum()),
        "SuperOffPeakEnergy_MWh": float(hourly.loc[hourly["Period"] == "super_off_peak", "EnergyFacility_MWh"].sum()),
        "PeakProcessed_Mtokens": float(hourly.loc[hourly["Period"] == "peak", "TotalDone"].sum()),
        "OffPeakProcessed_Mtokens": float(hourly.loc[hourly["Period"] == "off_peak", "TotalDone"].sum()),
        "SuperOffPeakProcessed_Mtokens": float(hourly.loc[hourly["Period"] == "super_off_peak", "TotalDone"].sum()),
    }


overall_rows = [
    overall_metrics(b_h, b_d, b_s, "Baseline"),
    overall_metrics(o_h, o_d, o_s, "Optimization"),
]
overall_df = pd.DataFrame(overall_rows)

# Add delta and percent improvement row.
base_row = overall_df[overall_df["Model"] == "Baseline"].iloc[0]
opt_row = overall_df[overall_df["Model"] == "Optimization"].iloc[0]

delta = {"Model": "Optimization - Baseline"}
pct = {"Model": "Percent change vs Baseline"}

for col in overall_df.columns:
    if col == "Model":
        continue
    b = float(base_row[col])
    o = float(opt_row[col])
    delta[col] = o - b
    pct[col] = safe_div(o - b, abs(b)) * 100.0 if not np.isnan(safe_div(o - b, abs(b))) else np.nan

overall_with_delta = pd.concat([overall_df, pd.DataFrame([delta, pct])], ignore_index=True)
overall_path = os.path.join(out_dir, "overall_comparison_metrics.csv")
overall_with_delta.to_csv(overall_path, index=False)


# Daily comparison
daily_merge = b_d.add_prefix("Baseline_").merge(
    o_d.add_prefix("Optimization_"),
    left_on="Baseline_Day",
    right_on="Optimization_Day",
    how="inner"
)
daily_merge["Day"] = daily_merge["Baseline_Day"]

daily_metric_map = {
    "Processed_Mtokens": ("Baseline_Processed_Mtokens", "Optimization_Processed_Mtokens"),
    "FacilityEnergy_MWh": ("Baseline_FacilityEnergy_MWh", "Optimization_FacilityEnergy_MWh"),
    "ElectricityCost": ("Baseline_ElectricityCost", "Optimization_ElectricityCost"),
    "Revenue": ("Baseline_Revenue", "Optimization_Revenue"),
    "ObjectiveValue": ("Baseline_ObjectiveValue", "Optimization_ObjectiveValue"),
    "OperatingHoursBinary": ("Baseline_OperatingHoursBinary", "Optimization_OperatingHoursBinary"),
    "CoolingEnergy_MWh": ("Baseline_CoolingEnergy_MWh", "Optimization_CoolingEnergy_MWh"),
    "MaxHeatState": ("Baseline_MaxHeatState", "Optimization_MaxHeatState"),
}

for metric, (bc, oc) in daily_metric_map.items():
    if bc in daily_merge.columns and oc in daily_merge.columns:
        daily_merge[f"Delta_{metric}"] = daily_merge[oc] - daily_merge[bc]
        daily_merge[f"PctChange_{metric}"] = np.where(
            daily_merge[bc].abs() > 1e-12,
            100.0 * (daily_merge[oc] - daily_merge[bc]) / daily_merge[bc].abs(),
            np.nan
        )

daily_path = os.path.join(out_dir, "daily_comparison_metrics.csv")
daily_merge.to_csv(daily_path, index=False)


# Scenario comparison
def scenario_metrics(hourly, model_name):
    rows = []
    for scenario, g in hourly.groupby("Scenario"):
        demand = float(g["TotalDemand_Mtokens"].sum())
        processed = float(g["TotalDone"].sum())
        energy = float(g["EnergyFacility_MWh"].sum())
        revenue = float(g["Revenue"].sum())
        cost = float(g["ElectricityCost"].sum())
        rows.append({
            "Model": model_name,
            "Scenario": scenario,
            "Hours": int(len(g)),
            "Demand_Mtokens": demand,
            "Processed_Mtokens": processed,
            "ServiceRate": safe_div(processed, demand),
            "FacilityEnergy_MWh": energy,
            "ElectricityCost": cost,
            "Revenue": revenue,
            "TrueProfit_without_penalty": revenue - cost,
            "OperatingHours": float(g.get("OnBinary", pd.Series(0.0, index=g.index)).sum()),
            "MaxHeatState": float(g.get("HeatState", pd.Series(np.nan, index=g.index)).max()),
            "EnergyPerProcessedMtoken_MWh": safe_div(energy, processed),
        })
    return pd.DataFrame(rows)

scenario_df = pd.concat([
    scenario_metrics(b_h, "Baseline"),
    scenario_metrics(o_h, "Optimization")
], ignore_index=True)

scenario_wide = scenario_df.pivot(index="Scenario", columns="Model")
scenario_path = os.path.join(out_dir, "scenario_comparison_metrics.csv")
scenario_df.to_csv(scenario_path, index=False)


# Text report
txt_path = os.path.join(out_dir, "comparison_metrics_report.txt")
with open(txt_path, "w", encoding="utf-8") as f:
    f.write("Monthly Baseline vs Extended Optimization Metrics\n")
    f.write("=" * 60 + "\n\n")

    display_metrics = [
        "TotalDemand_Mtokens",
        "TotalProcessed_Mtokens",
        "TotalLost_or_Unprocessed_Mtokens",
        "ServiceRate",
        "UrgentServiceRate",
        "FlexibleServiceRate",
        "TotalFacilityEnergy_MWh",
        "TotalCoolingEnergy_MWh",
        "CoolingShare",
        "Revenue",
        "ElectricityCost",
        "TrueProfit_without_penalty",
        "DelayPenalty",
        "LostPenalty",
        "ObjectiveValue_with_penalty",
        "OperatingHours",
        "AverageOperatingHoursPerDay",
        "EnergyPerProcessedMtoken_MWh",
        "CostPerProcessedMtoken",
        "ProfitPerMWh",
        "MaxHeatState",
        "PeakEnergy_MWh",
        "OffPeakEnergy_MWh",
        "SuperOffPeakEnergy_MWh",
    ]

    for metric in display_metrics:
        b = float(base_row[metric])
        o = float(opt_row[metric])
        d = o - b
        p = safe_div(d, abs(b)) * 100.0 if abs(b) > 1e-12 else np.nan
        f.write(f"{metric}\n")
        f.write(f"  Baseline:     {b:,.6f}\n")
        f.write(f"  Optimization: {o:,.6f}\n")
        f.write(f"  Delta:        {d:,.6f}\n")
        if not np.isnan(p):
            f.write(f"  Percent:      {p:,.2f}%\n")
        f.write("\n")

    f.write("\nNotes:\n")
    f.write("- Baseline is a reactive no-backlog policy: unprocessed demand in each hour is treated as lost.\n")
    f.write("- Optimization uses arrival-time-based delay variables, so delayed work is penalized by actual waiting time.\n")
    f.write("- Scenario-level processed tokens are grouped by processing hour, not original arrival hour.\n")
    f.write("- If optimization was solved with relaxed on/off variables, the plotted OnBinary uses a 0.5 threshold.\n")



# -----------------------------
# Comparison plots
# -----------------------------
import matplotlib.pyplot as plt

def plot_daily_comparison(metric, ylabel, title, filename):
    if f"Baseline_{metric}" not in daily_merge.columns or f"Optimization_{metric}" not in daily_merge.columns:
        return
    x = daily_merge["Day"].to_numpy()
    width = 0.38
    plt.figure(figsize=(12, 5))
    plt.bar(x - width / 2, daily_merge[f"Baseline_{metric}"], width=width, label="Baseline")
    plt.bar(x + width / 2, daily_merge[f"Optimization_{metric}"], width=width, label="Optimization")
    plt.xlabel("Day")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, axis="y")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, filename), dpi=200)
    plt.close()

def plot_hourly_overlay(day, metric, ylabel, title, filename):
    b_day = b_h[b_h["Day"] == day].copy()
    o_day = o_h[o_h["Day"] == day].copy()
    if metric not in b_day.columns or metric not in o_day.columns:
        return
    hours = b_day["Hour"].astype(int).to_numpy()
    plt.figure(figsize=(10, 5))
    plt.plot(hours, b_day[metric].to_numpy(), marker="o", label="Baseline")
    plt.plot(hours, o_day[metric].to_numpy(), marker="o", label="Optimization")
    plt.xticks(hours)
    plt.xlabel("Hour")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, filename), dpi=200)
    plt.close()

def plot_daily_delta(metric, ylabel, title, filename):
    delta_col = f"Delta_{metric}"
    if delta_col not in daily_merge.columns:
        return
    plt.figure(figsize=(12, 5))
    plt.bar(daily_merge["Day"], daily_merge[delta_col])
    plt.axhline(0, linewidth=1)
    plt.xlabel("Day")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, filename), dpi=200)
    plt.close()

# Daily comparison figures for report.
plot_daily_comparison(
    "FacilityEnergy_MWh",
    "Facility energy (MWh)",
    "Daily facility energy: baseline vs optimization",
    "compare_daily_facility_energy.png"
)
plot_daily_comparison(
    "Processed_Mtokens",
    "Processed tokens (Mtokens)",
    "Daily processed tokens: baseline vs optimization",
    "compare_daily_processed_tokens.png"
)
plot_daily_comparison(
    "ElectricityCost",
    "Electricity cost ($)",
    "Daily electricity cost: baseline vs optimization",
    "compare_daily_electricity_cost.png"
)
plot_daily_comparison(
    "ObjectiveValue",
    "Objective value ($)",
    "Daily objective value: baseline vs optimization",
    "compare_daily_objective_value.png"
)
plot_daily_comparison(
    "OperatingHoursBinary",
    "Operating hours",
    "Daily operating hours: baseline vs optimization",
    "compare_daily_operating_hours.png"
)
plot_daily_comparison(
    "CoolingEnergy_MWh",
    "Cooling energy (MWh)",
    "Daily cooling energy: baseline vs optimization",
    "compare_daily_cooling_energy.png"
)

# Delta plots.
plot_daily_delta(
    "FacilityEnergy_MWh",
    "Optimization - baseline (MWh)",
    "Daily facility energy difference",
    "delta_daily_facility_energy.png"
)
plot_daily_delta(
    "Processed_Mtokens",
    "Optimization - baseline (Mtokens)",
    "Daily processed token difference",
    "delta_daily_processed_tokens.png"
)
plot_daily_delta(
    "ObjectiveValue",
    "Optimization - baseline ($)",
    "Daily objective value difference",
    "delta_daily_objective_value.png"
)

# Representative daily hourly overlays.
for day in [9, 10, 11, 12, 13, 14]:
    plot_hourly_overlay(
        day,
        "EnergyFacility_MWh",
        "Facility energy (MWh)",
        f"D{day}: hourly facility energy comparison",
        f"compare_day_{day}_hourly_facility_energy.png"
    )
    plot_hourly_overlay(
        day,
        "TotalDone",
        "Processed tokens (Mtokens)",
        f"D{day}: hourly processed tokens comparison",
        f"compare_day_{day}_hourly_processed_tokens.png"
    )
    plot_hourly_overlay(
        day,
        "OnBinary",
        "On/off",
        f"D{day}: hourly on/off comparison",
        f"compare_day_{day}_hourly_onoff.png"
    )


print("Saved comparison files:")
print(os.path.abspath(overall_path))
print(os.path.abspath(daily_path))
print(os.path.abspath(scenario_path))
print(os.path.abspath(txt_path))
