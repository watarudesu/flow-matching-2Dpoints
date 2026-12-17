
import os
import glob
import re
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# Settings
# ==========================================

INPUT_DIR = "ising_temperature_results"
OUTPUT_DIR = "ising_temperature_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# Find NPZ files
# ==========================================

npz_files = glob.glob(
    os.path.join(INPUT_DIR, "spins_T_*.npz")
)

def extract_temperature(path):
    match = re.search(r"spins_T_([\d.]+)\.npz", path)
    return float(match.group(1))

npz_files = sorted(
    npz_files,
    key=extract_temperature
)

temperatures = []
mean_magnetizations = []
susceptibilities = []

# ==========================================
# Load data and calculate observables
# ==========================================

for file_path in npz_files:

    data = np.load(file_path)

    T = float(data["temperature"])
    magnetization = data["magnetization"]

# Burn-in has already been completed during data generation.
# Use all saved magnetization data.
    # Mean magnetization (absolute value)
    mean_m = np.mean(np.abs(magnetization))

    # Magnetic susceptibility
    N = int(data["number_of_spins"])

    chi = (
        N / T
        * (
            np.mean(magnetization**2)
            - np.mean(magnetization)**2
        )
    )

    temperatures.append(T)
    mean_magnetizations.append(mean_m)
    susceptibilities.append(chi)

    data.close()

    print(f"T={T:.2f}  Mean M={mean_m:.5f}  Chi={chi:.5f}")

# Convert to NumPy arrays
temperatures = np.array(temperatures)
mean_magnetizations = np.array(mean_magnetizations)
susceptibilities = np.array(susceptibilities)

# ==========================================
# Mean Magnetization vs Temperature
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    temperatures,
    mean_magnetizations,
    marker="o",
    markersize=3,
    linewidth=1.5
)
plt.axvline(x=2.269, color="red", linestyle="--", linewidth=1.5, label="Theoretical Tc_2.269")
plt.xlabel("Temperature", fontsize=12)
plt.ylabel("Mean Absolute Magnetization", fontsize=12)
plt.title("Mean Magnetization vs Temperature", fontsize=14)

plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.legend()
plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "mean_magnetization_vs_temperature.png"
    ),
    dpi=300
)

plt.close()

# ==========================================
# Susceptibility vs Temperature
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    temperatures,
    susceptibilities,
    marker="o",
    markersize=3,
    linewidth=1.5
)

plt.axvline(x=2.269, color="red", linestyle="--", linewidth=1.5, label="Theoretical Tc_2.269")

plt.xlabel("Temperature", fontsize=12)
plt.ylabel("Susceptibility", fontsize=12)
plt.title("Susceptibility vs Temperature", fontsize=14)

plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.legend()
plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "susceptibility_vs_temperature.png"
    ),
    dpi=300
)

plt.close()

# ==========================================
# Save calculated results
# ==========================================

np.savez(
    os.path.join(OUTPUT_DIR, "calculated_results.npz"),
    temperatures=temperatures,
    mean_magnetizations=mean_magnetizations,
    susceptibilities=susceptibilities
)

print("\nAll plots completed.")
print("Number of temperature points:", len(temperatures))
print("Output directory:", OUTPUT_DIR)
