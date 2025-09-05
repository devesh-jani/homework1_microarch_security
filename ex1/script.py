import pandas as pd
import matplotlib.pyplot as plt

# Load CSV file
df = pd.read_csv("aligned_cache_timing.csv")

# Extract hit and miss cycle values
hit_cycles = df["hit_cycles"]
miss_cycles = df["miss_cycles"]

# Plot histograms with counts
plt.figure(figsize=(10, 6))
plt.hist(hit_cycles, bins=500, alpha=0.7, label="Cache Hits", color="blue")
plt.hist(miss_cycles, bins=500, alpha=0.7, label="Cache Misses", color="red")

# Formatting
plt.title("Cache Hit vs Miss Cycle Counts")
plt.xlabel("Cycles")
plt.ylabel("Measurement Count")  # raw frequency
plt.xlim(0, 500)  # as you asked earlier
plt.legend()
plt.grid(True, linestyle="--", alpha=0.7)

plt.show()
