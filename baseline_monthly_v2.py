"""
Monthly baseline model for AI data center power allocation.

This is the monthly-scale version of the original rule-based baseline:
1. Reads the same 28-day demand CSV as the optimization model.
2. Serves only newly arrived demand in the current hour.
3. Does not carry backlog to future hours.
4. Uses a simple reactive on/off rule, with at least 8 operating hours per day.
5. Applies the same revenue, electricity price, fixed operating loss, and thermal accounting style
   used by the extended optimization model, so outputs can be compared.

Expected input:
<project_root>/data/monthly_demand_28d.csv

Outputs:
<project_root>/output/baseline_monthly/
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -----------------------------
# Parameters
# -----------------------------
r_urgent = 3.77
r_flexible = 3.20

alpha = 89863.634

E_hour_max = 500.0
E_day_max = 9600.0

P_fix = 40.0
N_min_on_per_day = 8

base_overhead_rate = 0.05

lost_penalty_urgent = 20.0
lost_penalty_flexible = 4.0

H0_default = 45.0
H_safe = 75.0
H_max = 125.0
eta = 0.70
heat_a = 0.020
heat_b = 0.000080
fixed_heat_on = 0.35
cooling_eff = 0.65
cooling_phi = 0.020
slowdown_theta = 350000.0


# -----------------------------
# Paths
# -----------------------------
base_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(base_dir, "data", "monthly_demand_28d.csv")

output_dir = os.path.join(base_dir, "output", "baseline_monthly")
os.makedirs(output_dir, exist_ok=True)

if not os.path.exists(data_path):
    raise FileNotFoundError(
        "Demand CSV not found. Expected file at:\n"
        f"{data_path}\n"
        "Place monthly_demand_28d.csv inside the root-level data folder."
    )


# -----------------------------
# Helper functions
# -----------------------------
def price_by_hour(hour_array):
    hour_array = np.asarray(hour_array)
    return np.where(
        ((hour_array >= 0) & (hour_array <= 5)) | (hour_array == 23),
        55.0,
        np.where((hour_array >= 15) & (hour_array <= 20), 130.0, 88.0)
    )


def period_label(hour):
    if (0 <= hour <= 5) or hour == 23:
        return "super_off_peak"
    if 15 <= hour <= 20:
        return "peak"
    return "off_peak"


def estimate_hour_profit(urgent_demand, flexible_demand, price):
    total_demand = urgent_demand + flexible_demand
    if total_demand <= 0:
        return -1e18

    compute_needed = total_demand / alpha
    facility_needed = (1.0 + base_overhead_rate) * compute_needed + P_fix

    if facility_needed > E_hour_max:
        scale = max((E_hour_max - P_fix) / max((1.0 + base_overhead_rate) * compute_needed, 1e-9), 0.0)
        urgent_done = urgent_demand * scale
        flexible_done = flexible_demand * scale
        facility_needed = E_hour_max
    else:
        urgent_done = urgent_demand
        flexible_done = flexible_demand

    revenue = r_urgent * urgent_done + r_flexible * flexible_done
    cost = price * facility_needed
    return revenue - cost


def simulate_one_on_hour(urgent_demand, flexible_demand, price, remaining_day_energy, previous_heat, ambient_heat):
    """
    Reactive baseline:
    - If on, it tries to serve current urgent demand first, then current flexible demand.
    - It does not process previous backlog.
    - It does not optimize; it greedily uses enough compute energy for current demand, limited by power and thermal effects.
    """

    max_facility_now = min(E_hour_max, remaining_day_energy)
    if max_facility_now <= P_fix:
        return {
            "E_comp": 0.0, "E_cool": 0.0, "E_fac": 0.0,
            "urgent_done": 0.0, "flexible_done": 0.0,
            "heat_generated": 0.0, "heat_state": eta * previous_heat + ambient_heat,
            "heat_above_safe": max(eta * previous_heat + ambient_heat - H_safe, 0.0)
        }

    total_demand = urgent_demand + flexible_demand

    # Upper bound on compute energy ignoring cooling first.
    max_compute_by_facility = max((max_facility_now - P_fix) / (1.0 + base_overhead_rate), 0.0)
    target_compute = min(total_demand / alpha, max_compute_by_facility)

    def eval_compute(E_comp):
        G = heat_a * E_comp + heat_b * (E_comp ** 2) + fixed_heat_on
        H_pre = eta * previous_heat + G + ambient_heat
        q_pre = max(H_pre - H_safe, 0.0)
        E_cool = cooling_phi * (q_pre ** 2)
        H = H_pre - cooling_eff * E_cool
        q = max(H - H_safe, 0.0)
        capacity = max(alpha * E_comp - slowdown_theta * q, 0.0)
        E_fac = (1.0 + base_overhead_rate) * E_comp + E_cool + P_fix
        return E_fac, E_cool, G, H, q, capacity

    # If target violates facility limit due to cooling, binary search down.
    lo, hi = 0.0, target_compute
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        E_fac_mid, _, _, H_mid, _, _ = eval_compute(mid)
        if E_fac_mid <= max_facility_now and H_mid <= H_max:
            lo = mid
        else:
            hi = mid

    E_comp = lo
    E_fac, E_cool, G, H, q, capacity = eval_compute(E_comp)

    # Serve urgent first, then flexible.
    urgent_done = min(urgent_demand, capacity)
    remaining_capacity = max(capacity - urgent_done, 0.0)
    flexible_done = min(flexible_demand, remaining_capacity)

    # If demand is much lower than thermal-adjusted capacity, recompute using only necessary compute energy.
    processed = urgent_done + flexible_done
    if processed < capacity and processed > 0:
        target_compute2 = min(processed / alpha, E_comp)
        lo, hi = 0.0, target_compute2
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            E_fac_mid, _, _, H_mid, q_mid, cap_mid = eval_compute(mid)
            if E_fac_mid <= max_facility_now and H_mid <= H_max and cap_mid >= processed:
                hi = mid
            else:
                lo = mid
        E_comp = hi
        E_fac, E_cool, G, H, q, capacity = eval_compute(E_comp)

    return {
        "E_comp": float(E_comp),
        "E_cool": float(E_cool),
        "E_fac": float(E_fac),
        "urgent_done": float(urgent_done),
        "flexible_done": float(flexible_done),
        "heat_generated": float(G),
        "heat_state": float(H),
        "heat_above_safe": float(q),
    }


# -----------------------------
# Read demand data
# -----------------------------
demand_df = pd.read_csv(data_path)
required_cols = [
    "Day",
    "Hour",
    "Timestamp",
    "UrgentDemand_Mtokens",
    "FlexibleDemand_Mtokens",
    "AmbientHeat",
]
missing = [c for c in required_cols if c not in demand_df.columns]
if missing:
    raise ValueError(f"Missing required CSV columns: {missing}")

demand_df = demand_df.sort_values(["Day", "Hour"]).reset_index(drop=True)
unique_days = sorted(demand_df["Day"].unique())

all_rows = []
daily_rows = []
initial_heat = H0_default

for day in unique_days:
    day_df = demand_df[demand_df["Day"] == day].copy().sort_values("Hour").reset_index(drop=True)
    hours = day_df["Hour"].to_numpy(dtype=int)
    prices = price_by_hour(hours)

    D_u = day_df["UrgentDemand_Mtokens"].to_numpy(dtype=float)
    D_f = day_df["FlexibleDemand_Mtokens"].to_numpy(dtype=float)
    H_amb = day_df["AmbientHeat"].to_numpy(dtype=float)

    # Reactive on/off rule:
    # Turn on when immediate-hour estimated net value is positive.
    # If fewer than 8 hours are on, force the highest-demand hours to be on until the minimum is met.
    estimated_profit = np.array([
        estimate_hour_profit(D_u[i], D_f[i], prices[i])
        for i in range(len(day_df))
    ])
    on = estimated_profit > 0

    if int(on.sum()) < N_min_on_per_day:
        ranked = np.argsort(-(D_u + D_f))
        for idx in ranked:
            on[idx] = True
            if int(on.sum()) >= N_min_on_per_day:
                break

    remaining_day_energy = E_day_max
    previous_heat = initial_heat

    day_rows = []
    for i in range(len(day_df)):
        if on[i] and remaining_day_energy > P_fix:
            result = simulate_one_on_hour(
                urgent_demand=D_u[i],
                flexible_demand=D_f[i],
                price=prices[i],
                remaining_day_energy=remaining_day_energy,
                previous_heat=previous_heat,
                ambient_heat=H_amb[i],
            )
        else:
            passive_heat = eta * previous_heat + H_amb[i]
            result = {
                "E_comp": 0.0,
                "E_cool": 0.0,
                "E_fac": 0.0,
                "urgent_done": 0.0,
                "flexible_done": 0.0,
                "heat_generated": 0.0,
                "heat_state": passive_heat,
                "heat_above_safe": max(passive_heat - H_safe, 0.0),
            }

        remaining_day_energy -= result["E_fac"]
        previous_heat = result["heat_state"]

        urgent_lost = max(D_u[i] - result["urgent_done"], 0.0)
        flexible_lost = max(D_f[i] - result["flexible_done"], 0.0)

        row = day_df.iloc[i].to_dict()
        row.update({
            "Model": "baseline_reactive_no_backlog",
            "Price_$_per_MWh": float(prices[i]),
            "Period": period_label(int(hours[i])),
            "OnBinary": int(on[i] and result["E_fac"] > 0.0),
            "EnergyCompute_MWh": result["E_comp"],
            "EnergyCooling_MWh": result["E_cool"],
            "EnergyFacility_MWh": result["E_fac"],
            "EnergyFacility_kWh": result["E_fac"] * 1000.0,
            "UrgentTotalDone": result["urgent_done"],
            "FlexibleTotalDone": result["flexible_done"],
            "TotalDone": result["urgent_done"] + result["flexible_done"],
            "UrgentBacklog": 0.0,
            "FlexibleBacklog": 0.0,
            "TotalBacklog": 0.0,
            "UrgentLost": urgent_lost,
            "FlexibleLost": flexible_lost,
            "TotalLost": urgent_lost + flexible_lost,
            "DelayPenalty": 0.0,
            "LostPenalty": lost_penalty_urgent * urgent_lost + lost_penalty_flexible * flexible_lost,
            "HeatGenerated": result["heat_generated"],
            "HeatState": result["heat_state"],
            "HeatAboveSafe": result["heat_above_safe"],
            "Revenue": r_urgent * result["urgent_done"] + r_flexible * result["flexible_done"],
            "ElectricityCost": prices[i] * result["E_fac"],
        })
        row["Profit_without_penalty"] = row["Revenue"] - row["ElectricityCost"]
        row["ObjectiveValue"] = row["Revenue"] - row["ElectricityCost"] - row["LostPenalty"]
        day_rows.append(row)

    day_out = pd.DataFrame(day_rows)
    all_rows.append(day_out)

    daily_rows.append({
        "Day": int(day),
        "Demand_Mtokens": float(np.sum(D_u + D_f)),
        "Processed_Mtokens": float(day_out["TotalDone"].sum()),
        "LostDemand_Mtokens": float(day_out["TotalLost"].sum()),
        "UrgentDemand_Mtokens": float(np.sum(D_u)),
        "FlexibleDemand_Mtokens": float(np.sum(D_f)),
        "UrgentProcessed_Mtokens": float(day_out["UrgentTotalDone"].sum()),
        "FlexibleProcessed_Mtokens": float(day_out["FlexibleTotalDone"].sum()),
        "UrgentLost_Mtokens": float(day_out["UrgentLost"].sum()),
        "FlexibleLost_Mtokens": float(day_out["FlexibleLost"].sum()),
        "FacilityEnergy_MWh": float(day_out["EnergyFacility_MWh"].sum()),
        "ComputeEnergy_MWh": float(day_out["EnergyCompute_MWh"].sum()),
        "CoolingEnergy_MWh": float(day_out["EnergyCooling_MWh"].sum()),
        "OperatingHoursBinary": int(day_out["OnBinary"].sum()),
        "Revenue": float(day_out["Revenue"].sum()),
        "ElectricityCost": float(day_out["ElectricityCost"].sum()),
        "DelayPenalty": 0.0,
        "LostPenalty": float(day_out["LostPenalty"].sum()),
        "ObjectiveValue": float(day_out["ObjectiveValue"].sum()),
        "TrueProfit_without_penalty": float(day_out["Profit_without_penalty"].sum()),
        "MaxHeatState": float(day_out["HeatState"].max()),
    })

    # Carry heat state forward mildly between days.
    initial_heat = max(H0_default, 0.50 * previous_heat + 0.50 * H0_default)

hourly_df = pd.concat(all_rows, ignore_index=True)
daily_df = pd.DataFrame(daily_rows)

hourly_path = os.path.join(output_dir, "hourly_baseline_monthly_results.csv")
daily_path = os.path.join(output_dir, "daily_baseline_monthly_summary.csv")
summary_path = os.path.join(output_dir, "baseline_monthly_summary.csv")

hourly_df.to_csv(hourly_path, index=False)
daily_df.to_csv(daily_path, index=False)

summary_df = pd.DataFrame([{
    "Model": "baseline_reactive_no_backlog",
    "TotalObjectiveValue": float(daily_df["ObjectiveValue"].sum()),
    "TotalRevenue": float(daily_df["Revenue"].sum()),
    "TotalElectricityCost": float(daily_df["ElectricityCost"].sum()),
    "TotalDelayPenalty": 0.0,
    "TotalLostPenalty": float(daily_df["LostPenalty"].sum()),
    "TotalDemand_Mtokens": float(daily_df["Demand_Mtokens"].sum()),
    "TotalProcessed_Mtokens": float(daily_df["Processed_Mtokens"].sum()),
    "TotalLostDemand_Mtokens": float(daily_df["LostDemand_Mtokens"].sum()),
    "TotalFacilityEnergy_MWh": float(daily_df["FacilityEnergy_MWh"].sum()),
    "TotalComputeEnergy_MWh": float(daily_df["ComputeEnergy_MWh"].sum()),
    "TotalCoolingEnergy_MWh": float(daily_df["CoolingEnergy_MWh"].sum()),
    "AverageBinaryOperatingHoursPerDay": float(daily_df["OperatingHoursBinary"].mean()),
    "MaxHeatState": float(daily_df["MaxHeatState"].max()),
    "TrueProfit_without_penalty": float(daily_df["TrueProfit_without_penalty"].sum()),
}])
summary_df.to_csv(summary_path, index=False)


# -----------------------------
# Plots
# -----------------------------
plt.figure(figsize=(11, 5))
plt.bar(daily_df["Day"], daily_df["FacilityEnergy_MWh"])
plt.xlabel("Day")
plt.ylabel("Facility energy (MWh)")
plt.title("Baseline: monthly daily facility energy use")
plt.grid(True, axis="y")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "baseline_monthly_daily_facility_energy.png"), dpi=200)
plt.close()

x = np.arange(len(hourly_df))
tick_positions = list(range(0, len(hourly_df), 24))
tick_labels = [f"D{int(hourly_df.loc[i, 'Day'])}" for i in tick_positions]

plt.figure(figsize=(14, 4))
plt.step(x, hourly_df["OnBinary"].to_numpy(), where="mid")
plt.yticks([0, 1])
plt.xticks(tick_positions, tick_labels)
plt.xlabel("Day")
plt.ylabel("On/off")
plt.title("Baseline: monthly binary on/off schedule")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "baseline_monthly_binary_onoff_schedule.png"), dpi=200)
plt.close()



def plot_range(df_range, prefix, title_prefix):
    local_x = np.arange(len(df_range))

    if df_range["Day"].nunique() > 1:
        tick_positions = []
        tick_labels = []
        idx_list = list(df_range.index)
        for day in sorted(df_range["Day"].unique()):
            first_idx = df_range.index[df_range["Day"] == day][0]
            tick_positions.append(idx_list.index(first_idx))
            tick_labels.append(f"D{int(day)}")
        xlabel = "Day"
    else:
        tick_positions = list(range(0, len(df_range), 3))
        tick_labels = [f"{int(df_range.iloc[i]['Hour']):02d}" for i in tick_positions]
        xlabel = "Hour"

    plt.figure(figsize=(14, 5))
    plt.plot(local_x, df_range["EnergyCompute_MWh"].to_numpy(), label="Compute energy")
    plt.plot(local_x, df_range["EnergyCooling_MWh"].to_numpy(), label="Cooling energy")
    plt.plot(local_x, df_range["EnergyFacility_MWh"].to_numpy(), label="Facility energy")
    plt.xticks(tick_positions, tick_labels)
    plt.xlabel(xlabel)
    plt.ylabel("Energy (MWh)")
    plt.title(f"{title_prefix}: energy allocation")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{prefix}_energy_allocation.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(14, 4))
    plt.step(local_x, df_range["OnBinary"].to_numpy(), where="mid")
    plt.yticks([0, 1])
    plt.xticks(tick_positions, tick_labels)
    plt.xlabel(xlabel)
    plt.ylabel("On/off")
    plt.title(f"{title_prefix}: binary on/off schedule")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{prefix}_binary_onoff_schedule.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(14, 5))
    plt.plot(local_x, df_range["TotalDemand_Mtokens"].to_numpy(), label="Hourly demand")
    plt.plot(local_x, df_range["TotalDone"].to_numpy(), label="Hourly processed")
    plt.plot(local_x, df_range["TotalLost"].to_numpy(), label="Hourly lost demand")
    plt.xticks(tick_positions, tick_labels)
    plt.xlabel(xlabel)
    plt.ylabel("Mtokens")
    plt.title(f"{title_prefix}: demand, processed tokens, and lost demand")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{prefix}_demand_processed_lost.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(14, 5))
    plt.plot(local_x, df_range["HeatState"].to_numpy(), label="Heat state")
    plt.plot(local_x, np.full(len(df_range), H_safe), linestyle="--", label="Safe heat threshold")
    plt.plot(local_x, np.full(len(df_range), H_max), linestyle="--", label="Maximum heat")
    plt.xticks(tick_positions, tick_labels)
    plt.xlabel(xlabel)
    plt.ylabel("Heat index")
    plt.title(f"{title_prefix}: thermal state")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{prefix}_heat_state.png"), dpi=200)
    plt.close()


# Representative week and days, matching optimization plots.
rep_week = hourly_df[(hourly_df["Day"] >= 8) & (hourly_df["Day"] <= 14)].copy()
plot_range(rep_week, "baseline_representative_week", "Baseline representative week D8-D14")

representative_days = [9, 10, 11, 12, 13, 14]
for day in representative_days:
    day_df = hourly_df[hourly_df["Day"] == day].copy()
    scenario_names = sorted(set(day_df["Scenario"].astype(str)))
    title = f"Baseline representative day D{day} ({', '.join(scenario_names[:2])})"
    plot_range(day_df, f"baseline_representative_day_{day}", title)

print("Saved files:")
print(os.path.abspath(hourly_path))
print(os.path.abspath(daily_path))
print(os.path.abspath(summary_path))
print(os.path.abspath(os.path.join(output_dir, "baseline_monthly_daily_facility_energy.png")))
print(os.path.abspath(os.path.join(output_dir, "baseline_monthly_binary_onoff_schedule.png")))
