"""
Monthly extended optimization model for AI data center power allocation.

Key changes in this version:
1. Reads 28-day demand data from the root-level data folder.
2. Uses fixed start-up/on energy loss P_fix = 40 MWh per operating hour.
3. Keeps relaxed fallback unchanged, but all on/off plots are rounded to 0/1.
4. Uses peak/off-peak/super-off-peak backlog delay coefficients.
5. Uses arrival-time-based delay penalty:
   demand arriving at hour s and processed at hour t is penalized by accumulated delay from s to t.
6. Solves one day at a time to keep the age-based delay model tractable.
7. Produces:
   - monthly daily energy plot
   - monthly binary on/off plot
   - representative week plots
   - representative day plots for several extreme days
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cvxpy as cp


# -----------------------------
# Parameters
# -----------------------------
r_urgent = 3.77
r_flexible = 3.20

alpha = 89863.634

E_hour_max = 500.0
E_day_max = 9600.0

# Increased fixed operating loss
P_fix = 40.0

# Minimum operating hours per day
N_min_on_per_day = 8

base_overhead_rate = 0.05

# Urgent SLA
beta_urgent = 0.10

# Daily service and final flexible backlog controls
daily_service_fraction = 0.75
flex_end_backlog_fraction = 0.05

# Lost demand penalty, $ per Mtoken not processed by end of the day
lost_penalty_urgent = 20.0
lost_penalty_flexible = 4.0

# Thermal parameters, abstract heat-index units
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

M_energy = E_hour_max
USE_BINARY = True


# -----------------------------
# Paths
# -----------------------------
base_dir = os.path.dirname(os.path.abspath(__file__))

# Root-level data folder. Put the CSV here:
# <project_root>/data/monthly_demand_28d.csv
data_path = os.path.join(base_dir, "data", "monthly_demand_28d.csv")

output_dir = os.path.join(base_dir, "output", "optimization_extended_monthly")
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


def delay_coefficients(hour_array):
    """
    Backlog delay coefficients by waiting hour.
    Units: $ per Mtoken per hour delayed.
    These are not electricity prices; they represent service-delay cost.

    The coefficient is highest during peak hours because delayed work during peak
    business periods is assumed to create higher service pressure.
    """
    urgent = []
    flexible = []
    for h in hour_array:
        label = period_label(int(h))
        if label == "super_off_peak":
            urgent.append(0.35)
            flexible.append(0.04)
        elif label == "off_peak":
            urgent.append(0.65)
            flexible.append(0.12)
        else:
            urgent.append(1.20)
            flexible.append(0.28)
    return np.array(urgent, dtype=float), np.array(flexible, dtype=float)


def cumulative_delay_matrix(hour_array, coeff):
    """
    delay_cost[s, t] = accumulated delay coefficient for demand arriving at s
    and processed at t. If t == s, cost is zero.
    For t > s, the cost is sum of coefficients for hours s+1 ... t.
    """
    T = len(hour_array)
    mat = np.zeros((T, T), dtype=float)
    for s in range(T):
        running = 0.0
        for t in range(s + 1, T):
            running += coeff[t]
            mat[s, t] = running
    return mat


def solve_day(day_df, initial_heat):
    day_df = day_df.sort_values("Hour").reset_index(drop=True)

    T = len(day_df)
    hours = day_df["Hour"].to_numpy(dtype=int)

    D_u = day_df["UrgentDemand_Mtokens"].to_numpy(dtype=float)
    D_f = day_df["FlexibleDemand_Mtokens"].to_numpy(dtype=float)
    H_amb = day_df["AmbientHeat"].to_numpy(dtype=float)

    c = price_by_hour(hours)
    delay_u_hour, delay_f_hour = delay_coefficients(hours)
    delay_u = cumulative_delay_matrix(hours, delay_u_hour)
    delay_f = cumulative_delay_matrix(hours, delay_f_hour)

    def build_problem(use_binary=True):
        if use_binary:
            y = cp.Variable(T, boolean=True)
        else:
            y = cp.Variable(T)

        E_comp = cp.Variable(T, nonneg=True)
        E_cool = cp.Variable(T, nonneg=True)
        E_fac = cp.Variable(T, nonneg=True)

        # z[s, t] means demand arriving at hour s and processed at hour t.
        z_u = cp.Variable((T, T), nonneg=True)
        z_f = cp.Variable((T, T), nonneg=True)

        # demand not processed by end of day
        L_u = cp.Variable(T, nonneg=True)
        L_f = cp.Variable(T, nonneg=True)

        G = cp.Variable(T, nonneg=True)
        H = cp.Variable(T, nonneg=True)
        q = cp.Variable(T, nonneg=True)

        constraints = []

        if not use_binary:
            constraints += [y >= 0, y <= 1]

        # No processing before arrival.
        for s in range(T):
            for t in range(s):
                constraints += [z_u[s, t] == 0, z_f[s, t] == 0]

        # Each arrival-hour demand is either processed later or left unprocessed.
        for s in range(T):
            constraints += [cp.sum(z_u[s, s:T]) + L_u[s] == D_u[s]]
            constraints += [cp.sum(z_f[s, s:T]) + L_f[s] == D_f[s]]

        # Processed amount in each operating hour.
        proc_u_t = []
        proc_f_t = []
        for t in range(T):
            proc_u_t.append(cp.sum(z_u[:t + 1, t]))
            proc_f_t.append(cp.sum(z_f[:t + 1, t]))

        proc_u = cp.hstack(proc_u_t)
        proc_f = cp.hstack(proc_f_t)
        proc_total = proc_u + proc_f

        # Energy balance
        constraints += [
            E_fac == (1.0 + base_overhead_rate) * E_comp + E_cool + P_fix * y
        ]

        constraints += [E_fac <= E_hour_max]
        constraints += [cp.sum(E_fac) <= E_day_max]

        # On/off coupling
        constraints += [E_comp <= M_energy * y]
        constraints += [E_cool <= M_energy * y]
        constraints += [cp.sum(y) >= N_min_on_per_day]

        # Daily service floor
        constraints += [
            cp.sum(proc_total) >= daily_service_fraction * float(np.sum(D_u + D_f))
        ]

        # Flexible end-of-day allowance
        constraints += [
            cp.sum(L_f) <= flex_end_backlog_fraction * float(np.sum(D_f))
        ]

        # Thermal-affected processing capacity
        constraints += [
            proc_total <= alpha * E_comp - slowdown_theta * q
        ]

        # Urgent SLA by hour:
        # backlog at end of hour t = all urgent demand arrived up to t minus all urgent processed up to t.
        for t in range(T):
            arrived = float(np.sum(D_u[:t + 1]))
            processed_until_t = cp.sum(z_u[:t + 1, :t + 1])
            constraints += [
                arrived - processed_until_t <= beta_urgent * max(D_u[t], 1.0)
            ]

        # Heat generation and dynamics
        constraints += [
            G >= heat_a * E_comp + heat_b * cp.square(E_comp) + fixed_heat_on * y
        ]

        constraints += [
            H[0] == eta * initial_heat + G[0] + H_amb[0] - cooling_eff * E_cool[0]
        ]
        for t in range(1, T):
            constraints += [
                H[t] == eta * H[t - 1] + G[t] + H_amb[t] - cooling_eff * E_cool[t]
            ]

        constraints += [H <= H_max]
        constraints += [q >= H - H_safe]
        constraints += [q >= 0]
        constraints += [E_cool >= cooling_phi * cp.square(q)]

        revenue = cp.sum(r_urgent * proc_u + r_flexible * proc_f)
        electricity_cost = cp.sum(cp.multiply(c, E_fac))

        delay_penalty = cp.sum(cp.multiply(delay_u, z_u)) + cp.sum(cp.multiply(delay_f, z_f))
        lost_penalty = lost_penalty_urgent * cp.sum(L_u) + lost_penalty_flexible * cp.sum(L_f)

        objective = cp.Maximize(revenue - electricity_cost - delay_penalty - lost_penalty)

        problem = cp.Problem(objective, constraints)

        vars_dict = {
            "y": y,
            "E_comp": E_comp,
            "E_cool": E_cool,
            "E_fac": E_fac,
            "z_u": z_u,
            "z_f": z_f,
            "L_u": L_u,
            "L_f": L_f,
            "G": G,
            "H": H,
            "q": q,
            "proc_u": proc_u,
            "proc_f": proc_f,
            "revenue": revenue,
            "electricity_cost": electricity_cost,
            "delay_penalty": delay_penalty,
            "lost_penalty": lost_penalty,
        }

        return problem, vars_dict

    def solve_problem():
        installed = cp.installed_solvers()
        preferred_mip_solvers = ["GUROBI", "MOSEK", "CPLEX", "SCIP", "ECOS_BB"]

        if USE_BINARY:
            for solver in preferred_mip_solvers:
                if solver in installed:
                    problem, vars_dict = build_problem(use_binary=True)
                    try:
                        problem.solve(solver=solver, verbose=False)
                        if problem.status in ["optimal", "optimal_inaccurate"]:
                            return problem, vars_dict, f"binary_{solver}"
                    except Exception as exc:
                        print(f"Day {int(day_df['Day'].iloc[0])}: solver {solver} failed: {exc}")

        # Keep relaxed fallback unchanged.
        problem, vars_dict = build_problem(use_binary=False)
        for solver in ["CLARABEL", "SCS"]:
            if solver in installed:
                try:
                    problem.solve(solver=solver, verbose=False)
                    if problem.status in ["optimal", "optimal_inaccurate"]:
                        return problem, vars_dict, f"relaxed_{solver}"
                except Exception as exc:
                    print(f"Day {int(day_df['Day'].iloc[0])}: relaxed solver {solver} failed: {exc}")

        problem.solve(verbose=False)
        return problem, vars_dict, "relaxed_default"

    problem, v, solve_mode = solve_problem()

    if problem.status not in ["optimal", "optimal_inaccurate"]:
        raise RuntimeError(
            f"Optimization failed for day {int(day_df['Day'].iloc[0])} "
            f"with status {problem.status}"
        )

    def arr(name):
        return np.asarray(v[name].value)

    y_val = arr("y").reshape(-1)
    E_comp_val = arr("E_comp").reshape(-1)
    E_cool_val = arr("E_cool").reshape(-1)
    E_fac_val = arr("E_fac").reshape(-1)

    proc_u_val = arr("proc_u").reshape(-1)
    proc_f_val = arr("proc_f").reshape(-1)
    proc_total_val = proc_u_val + proc_f_val

    z_u_val = arr("z_u")
    z_f_val = arr("z_f")
    L_u_val = arr("L_u").reshape(-1)
    L_f_val = arr("L_f").reshape(-1)

    G_val = arr("G").reshape(-1)
    H_val = arr("H").reshape(-1)
    q_val = arr("q").reshape(-1)

    # Calculate backlog at end of each hour from arrival-based z.
    B_u_val = np.zeros(T)
    B_f_val = np.zeros(T)
    for t in range(T):
        B_u_val[t] = np.sum(D_u[:t + 1]) - np.sum(z_u_val[:t + 1, :t + 1])
        B_f_val[t] = np.sum(D_f[:t + 1]) - np.sum(z_f_val[:t + 1, :t + 1])

    out = day_df.copy()
    out["SolveMode"] = solve_mode
    out["Price_$_per_MWh"] = c
    out["OnRaw"] = y_val
    out["OnBinary"] = (y_val >= 0.5).astype(int)
    out["EnergyCompute_MWh"] = E_comp_val
    out["EnergyCooling_MWh"] = E_cool_val
    out["EnergyFacility_MWh"] = E_fac_val
    out["EnergyFacility_kWh"] = E_fac_val * 1000.0
    out["UrgentTotalDone"] = proc_u_val
    out["FlexibleTotalDone"] = proc_f_val
    out["TotalDone"] = proc_total_val
    out["UrgentBacklog"] = B_u_val
    out["FlexibleBacklog"] = B_f_val
    out["TotalBacklog"] = B_u_val + B_f_val
    out["UrgentLostEndOfDay"] = L_u_val
    out["FlexibleLostEndOfDay"] = L_f_val
    out["HeatGenerated"] = G_val
    out["HeatState"] = H_val
    out["HeatAboveSafe"] = q_val
    out["UrgentDelayCoeffByHour"] = delay_u_hour
    out["FlexibleDelayCoeffByHour"] = delay_f_hour

    summary = {
        "Day": int(day_df["Day"].iloc[0]),
        "SolveMode": solve_mode,
        "Status": problem.status,
        "ObjectiveValue": float(problem.value),
        "Revenue": float(v["revenue"].value),
        "ElectricityCost": float(v["electricity_cost"].value),
        "DelayPenalty": float(v["delay_penalty"].value),
        "LostPenalty": float(v["lost_penalty"].value),
        "Demand_Mtokens": float(np.sum(D_u + D_f)),
        "Processed_Mtokens": float(np.sum(proc_total_val)),
        "UrgentDemand_Mtokens": float(np.sum(D_u)),
        "FlexibleDemand_Mtokens": float(np.sum(D_f)),
        "UrgentProcessed_Mtokens": float(np.sum(proc_u_val)),
        "FlexibleProcessed_Mtokens": float(np.sum(proc_f_val)),
        "FacilityEnergy_MWh": float(np.sum(E_fac_val)),
        "ComputeEnergy_MWh": float(np.sum(E_comp_val)),
        "CoolingEnergy_MWh": float(np.sum(E_cool_val)),
        "OperatingHoursRaw": float(np.sum(y_val)),
        "OperatingHoursBinary": int(np.sum((y_val >= 0.5).astype(int))),
        "EndUrgentBacklog": float(B_u_val[-1]),
        "EndFlexibleBacklog": float(B_f_val[-1]),
        "LostUrgentEndOfDay": float(np.sum(L_u_val)),
        "LostFlexibleEndOfDay": float(np.sum(L_f_val)),
        "MaxHeatState": float(np.max(H_val)),
    }

    return out, summary, float(H_val[-1])


# -----------------------------
# Read demand data and solve all days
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

all_hourly = []
daily_summaries = []
current_initial_heat = H0_default

for day in unique_days:
    print(f"Solving day {day}...")
    day_df = demand_df[demand_df["Day"] == day].copy()
    day_result, day_summary, end_heat = solve_day(day_df, current_initial_heat)
    all_hourly.append(day_result)
    daily_summaries.append(day_summary)

    # Carry heat state forward mildly between days.
    current_initial_heat = max(H0_default, 0.50 * end_heat + 0.50 * H0_default)

hourly_df = pd.concat(all_hourly, ignore_index=True)
daily_df = pd.DataFrame(daily_summaries)

hourly_path = os.path.join(output_dir, "hourly_optimization_extended_monthly_results.csv")
daily_path = os.path.join(output_dir, "daily_optimization_extended_monthly_summary.csv")
summary_path = os.path.join(output_dir, "optimization_extended_monthly_summary.csv")

hourly_df.to_csv(hourly_path, index=False)
daily_df.to_csv(daily_path, index=False)

summary_df = pd.DataFrame([{
    "TotalObjectiveValue": float(daily_df["ObjectiveValue"].sum()),
    "TotalRevenue": float(daily_df["Revenue"].sum()),
    "TotalElectricityCost": float(daily_df["ElectricityCost"].sum()),
    "TotalDelayPenalty": float(daily_df["DelayPenalty"].sum()),
    "TotalLostPenalty": float(daily_df["LostPenalty"].sum()),
    "TotalDemand_Mtokens": float(daily_df["Demand_Mtokens"].sum()),
    "TotalProcessed_Mtokens": float(daily_df["Processed_Mtokens"].sum()),
    "TotalFacilityEnergy_MWh": float(daily_df["FacilityEnergy_MWh"].sum()),
    "TotalCoolingEnergy_MWh": float(daily_df["CoolingEnergy_MWh"].sum()),
    "AverageBinaryOperatingHoursPerDay": float(daily_df["OperatingHoursBinary"].mean()),
    "MaxHeatState": float(daily_df["MaxHeatState"].max()),
}])
summary_df.to_csv(summary_path, index=False)


# -----------------------------
# Plot helpers
# -----------------------------
def save_monthly_daily_energy():
    plt.figure(figsize=(11, 5))
    plt.bar(daily_df["Day"], daily_df["FacilityEnergy_MWh"])
    plt.xlabel("Day")
    plt.ylabel("Facility energy (MWh)")
    plt.title("Monthly daily facility energy use")
    plt.grid(True, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "monthly_daily_facility_energy.png"), dpi=200)
    plt.close()


def save_monthly_binary_onoff():
    x = np.arange(len(hourly_df))
    tick_positions = list(range(0, len(hourly_df), 24))
    tick_labels = [f"D{int(hourly_df.loc[i, 'Day'])}" for i in tick_positions]

    plt.figure(figsize=(14, 4))
    plt.step(x, hourly_df["OnBinary"].to_numpy(), where="mid")
    plt.yticks([0, 1])
    plt.xticks(tick_positions, tick_labels)
    plt.xlabel("Day")
    plt.ylabel("On/off")
    plt.title("Monthly binary on/off schedule")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "monthly_binary_onoff_schedule.png"), dpi=200)
    plt.close()


def plot_range(df_range, prefix, title_prefix):
    local_x = np.arange(len(df_range))

    if df_range["Day"].nunique() > 1:
        tick_positions = []
        tick_labels = []
        for day in sorted(df_range["Day"].unique()):
            idx = df_range.index[df_range["Day"] == day][0]
            pos = list(df_range.index).index(idx)
            tick_positions.append(pos)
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
    plt.plot(local_x, df_range["TotalDemand_Mtokens"].to_numpy(), label="Total demand")
    plt.plot(local_x, df_range["TotalDone"].to_numpy(), label="Processed")
    plt.plot(local_x, df_range["TotalBacklog"].to_numpy(), label="Backlog")
    plt.xticks(tick_positions, tick_labels)
    plt.xlabel(xlabel)
    plt.ylabel("Mtokens")
    plt.title(f"{title_prefix}: demand, processed tokens, and backlog")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{prefix}_demand_processed_backlog.png"), dpi=200)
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


save_monthly_daily_energy()
save_monthly_binary_onoff()

# Representative week: days 8-14 contain multiple designed extreme cases.
rep_week = hourly_df[(hourly_df["Day"] >= 8) & (hourly_df["Day"] <= 14)].copy()
plot_range(rep_week, "representative_week", "Representative week D8-D14")

# Representative days:
# D9 afternoon extreme, D10 low night, D11/D12 overnight elevated, D13 Friday lower, D14 weekend low.
representative_days = [9, 10, 11, 12, 13, 14]
for day in representative_days:
    day_df = hourly_df[hourly_df["Day"] == day].copy()
    scenario_names = sorted(set(day_df["Scenario"].astype(str)))
    title = f"Representative day D{day} ({', '.join(scenario_names[:2])})"
    plot_range(day_df, f"representative_day_{day}", title)

print("Saved files:")
print(os.path.abspath(hourly_path))
print(os.path.abspath(daily_path))
print(os.path.abspath(summary_path))
print(os.path.abspath(os.path.join(output_dir, "monthly_daily_facility_energy.png")))
print(os.path.abspath(os.path.join(output_dir, "monthly_binary_onoff_schedule.png")))
print(os.path.abspath(os.path.join(output_dir, "representative_week_energy_allocation.png")))
print(os.path.abspath(os.path.join(output_dir, "representative_week_binary_onoff_schedule.png")))
print(os.path.abspath(os.path.join(output_dir, "representative_week_demand_processed_backlog.png")))
print(os.path.abspath(os.path.join(output_dir, "representative_week_heat_state.png")))
