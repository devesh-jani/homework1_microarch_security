import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind

# Load the data
first = np.loadtxt("avx2_first.txt")
second = np.loadtxt("avx2_second.txt")

# Function to remove noise using IQR filter
def remove_outliers(data):
    q1 = np.percentile(data, 25)
    q3 = np.percentile(data, 75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return data[(data >= lower) & (data <= upper)]

first_clean = remove_outliers(first)
second_clean = remove_outliers(second)

# --- Statistical comparison ---
t_stat, p_val = ttest_ind(first_clean, second_clean, equal_var=False)

print("=== Statistical Test (Welch's t-test) ===")
print(f"T-statistic: {t_stat:.3f}")
print(f"P-value: {p_val:.3e}")
if p_val < 0.05:
    print("Result: Significant difference between first and second timings ✅")
else:
    print("Result: No statistically significant difference ❌")

# --- Plot 1: Histogram distributions ---
plt.figure(figsize=(10,6))
plt.hist(first_clean, bins=100, alpha=0.6, color="blue", label="First AVX2", density=True)
plt.hist(second_clean, bins=100, alpha=0.6, color="red", label="Second AVX2 (after delay)", density=True)

# Mean markers
plt.axvline(np.mean(first_clean), color="blue", linestyle="--", label=f"First mean = {np.mean(first_clean):.1f}")
plt.axvline(np.mean(second_clean), color="red", linestyle="--", label=f"Second mean = {np.mean(second_clean):.1f}")

plt.xlabel("Cycles")
plt.ylabel("Probability Density")
plt.title("Distribution of AVX2 Multiplication Timings\nFirst vs. Second (after 100ms delay)")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# --- Plot 2: Boxplots ---
plt.figure(figsize=(8,6))
plt.boxplot([first_clean, second_clean], labels=["First AVX2", "Second AVX2"], showmeans=True)
plt.ylabel("Cycles")
plt.title("Boxplot of AVX2 Multiplication Timings")
plt.grid(axis="y", alpha=0.3)
plt.show()
