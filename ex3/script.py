import matplotlib.pyplot as plt
import numpy as np

# Load timing data
with open("avx512_timing.txt", "r") as f:
    times = np.array([int(line.strip()) for line in f if line.strip().isdigit()])

# Basic stats
print(f"Total samples: {len(times)}")
print(f"Min: {np.min(times)} cycles")
print(f"Max: {np.max(times)} cycles")
print(f"Average: {np.mean(times):.2f} cycles")

# Plot as filled curve ("mountain" style)
plt.figure(figsize=(10, 6))

counts, bins = np.histogram(times, bins=70, range=(0, 500))
plt.fill_between(bins[:-1], counts, step="mid", color="skyblue", alpha=0.7)

plt.title("AVX512 Multiplication Timing Distribution")
plt.xlabel("Cycles")
plt.ylabel("Frequency (Iterations)")
plt.xlim(0, 500)
plt.grid(True, linestyle='--', alpha=0.6)

plt.show()
    