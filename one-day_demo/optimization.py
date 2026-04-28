import cvxpy as cp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Parameters
# -----------------------------
T = 24

r = 3.77
c = 88.0
lam = 0.2
alpha = 89863.634

E_hour_max = 500.0
E_day_max = 9600.0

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
# Decision variables
# -----------------------------
E = cp.Variable(T, nonneg=True)
x_new = cp.Variable(T, nonneg=True)
x_back = cp.Variable(T, nonneg=True)
B = cp.Variable(T, nonneg=True)

# -----------------------------
# Constraints
# -----------------------------
constraints = []

constraints += [E <= E_hour_max]
constraints += [cp.sum(E) <= E_day_max]

# Enforce exact linear relation between energy and processed tokens
constraints += [x_new + x_back == alpha * E]
constraints += [x_new <= D]

constraints += [x_back[0] == 0]
constraints += [B[0] == D[0] - x_new[0]]

for t in range(1, T):
    constraints += [x_back[t] <= B[t - 1]]
    constraints += [B[t] == B[t - 1] + D[t] - x_new[t] - x_back[t]]

# -----------------------------
# Objective
# -----------------------------
objective = cp.Maximize(
    cp.sum(r * (x_new + x_back) - c * E - lam * B)
)

problem = cp.Problem(objective, constraints)
problem.solve()

# -----------------------------
# Results
# -----------------------------
x_total = x_new.value + x_back.value

true_revenue = float(np.sum(r * x_total))
true_cost = float(np.sum(c * E.value))
true_profit = true_revenue - true_cost
objective_value = float(problem.value)

rows = []
for t in range(T):
    rows.append({
        "Hour": f"{t:02d}",
        "Demand": float(D[t]),
        "Energy_MWh": float(E.value[t]),
        "Energy_kWh": float(E.value[t] * 1000.0),
        "NewDone": float(x_new.value[t]),
        "BacklogDone": float(x_back.value[t]),
        "TotalDone": float(x_total[t]),
        "Backlog": float(B.value[t]),
    })

df = pd.DataFrame(rows)
df.to_csv("hourly_optimization_results_equal.csv", index=False)

summary = pd.DataFrame([{
    "Status": problem.status,
    "ObjectiveValue_with_penalty": objective_value,
    "TrueRevenue": true_revenue,
    "ElectricityCost": true_cost,
    "TrueProfit_without_penalty": true_profit
}])
summary.to_csv("hourly_optimization_summary_equal.csv", index=False)

# -----------------------------
# Plots
# -----------------------------
hours = np.arange(T)

plt.figure(figsize=(10, 5))
plt.plot(hours, df["Energy_kWh"].to_numpy(), marker="o")
plt.xticks(hours)
plt.xlabel("Hour")
plt.ylabel("Allocated energy (kWh)")
plt.title("Hourly allocated energy")
plt.grid(True)
plt.tight_layout()
plt.savefig("hourly_allocated_energy_equal.png", dpi=200)
plt.close()

plt.figure(figsize=(10, 5))
plt.plot(hours, df["Demand"].to_numpy(), marker="o", label="Demand")
plt.plot(hours, df["TotalDone"].to_numpy(), marker="o", label="Processed")
plt.plot(hours, df["Backlog"].to_numpy(), marker="o", label="Backlog")
plt.xticks(hours)
plt.xlabel("Hour")
plt.ylabel("Mtokens")
plt.title("Hourly demand, processed tokens, and backlog")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("hourly_demand_processed_backlog_equal.png", dpi=200)
plt.close()

print("Saved files:")
print("/mnt/data/optimization.py")
print("/mnt/data/optimization_results.csv")
print("/mnt/data/optimization_summary.csv")
print("/mnt/data/allocated_energy.png")
print("/mnt/data/demand_processed_backlog.png")
