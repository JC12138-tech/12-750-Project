import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Parameters
# -----------------------------
T = 24

r = 3.77
c = 88.0
alpha = 89863.634

E_hour_max = 500.0
E_day_max = 9600.0

base_dir = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(base_dir, "output", "baseline")
os.makedirs(output_dir, exist_ok=True)

# -----------------------------
# Demand design
# -----------------------------
levels = np.array([
    3.0, 3.0, 3.0, 2.6, 2.0, 1.4, 1.0, 1.5, 2.2, 5.8, 7.2, 8.1,
    8.9, 11.2, 10.3, 8.8, 6.8, 5.6, 5.1, 5.0, 3.0, 2.8, 1.2, 1.0
])

hour_capacity = alpha * E_hour_max
base = hour_capacity / 10.0
D = levels * base

# -----------------------------
# Baseline: no-backlog rule
# 1. Each hour only serves newly arrived demand.
# 2. Unserved demand is not carried to future hours.
# 3. No optimization solver and no inter-hour coupling.
# -----------------------------
E = np.zeros(T)
x_new = np.zeros(T)
x_back = np.zeros(T)
B = np.zeros(T)
lost_demand = np.zeros(T)

remaining_day_energy = E_day_max

for t in range(T):
    available_energy = min(E_hour_max, remaining_day_energy)
    available_tokens = alpha * available_energy

    x_new[t] = min(D[t], available_tokens)
    x_back[t] = 0.0
    E[t] = x_new[t] / alpha
    remaining_day_energy -= E[t]

    B[t] = 0.0
    lost_demand[t] = D[t] - x_new[t]

x_total = x_new + x_back

true_revenue = float(np.sum(r * x_total))
true_cost = float(np.sum(c * E))
true_profit = true_revenue - true_cost
objective_value = true_profit

rows = []
for t in range(T):
    rows.append({
        "Hour": f"{t:02d}",
        "Demand": float(D[t]),
        "Energy_MWh": float(E[t]),
        "Energy_kWh": float(E[t] * 1000.0),
        "NewDone": float(x_new[t]),
        "BacklogDone": float(x_back[t]),
        "TotalDone": float(x_total[t]),
        "Backlog": float(B[t]),
        "LostDemand": float(lost_demand[t]),
    })

df = pd.DataFrame(rows)
df.to_csv(os.path.join(output_dir, "baseline_hourly_results.csv"), index=False)

summary = pd.DataFrame([{
    "Status": "baseline_rule",
    "ObjectiveValue_with_penalty": objective_value,
    "TrueRevenue": true_revenue,
    "ElectricityCost": true_cost,
    "TrueProfit_without_penalty": true_profit,
    "TotalEnergy_MWh": float(np.sum(E)),
    "TotalLostDemand": float(np.sum(lost_demand)),
}])
summary.to_csv(os.path.join(output_dir, "baseline_summary.csv"), index=False)

hours = np.arange(T)

plt.figure(figsize=(10, 5))
plt.plot(hours, df["Energy_kWh"].to_numpy(), marker="o")
plt.xticks(hours)
plt.xlabel("Hour")
plt.ylabel("Allocated energy (kWh)")
plt.title("Baseline: Hourly allocated energy")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "baseline_allocated_energy.png"), dpi=200)
plt.close()

plt.figure(figsize=(10, 5))
plt.plot(hours, df["Demand"].to_numpy(), marker="o", label="Demand")
plt.plot(hours, df["TotalDone"].to_numpy(), marker="o", label="Processed")
plt.plot(hours, df["LostDemand"].to_numpy(), marker="o", label="Lost demand")
plt.xticks(hours)
plt.xlabel("Hour")
plt.ylabel("Tokens")
plt.title("Baseline: Hourly demand, processed tokens, and lost demand")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "baseline_demand_processed_lost.png"), dpi=200)
plt.close()

print("Saved files:")
print(os.path.abspath(__file__))
print(os.path.abspath(os.path.join(output_dir, "baseline_hourly_results.csv")))
print(os.path.abspath(os.path.join(output_dir, "baseline_summary.csv")))
print(os.path.abspath(os.path.join(output_dir, "baseline_allocated_energy.png")))
print(os.path.abspath(os.path.join(output_dir, "baseline_demand_processed_lost.png")))
