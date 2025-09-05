#!/usr/bin/env python3

import numpy as np
import matplotlib.pyplot as plt

# Read the data (two columns: before_sleep, after_sleep)
data = np.loadtxt('avx512_sleep_compare.txt')
times_before = data[:, 0]
times_after = data[:, 1]

# Create side-by-side histograms for better comparison
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# Left plot: Before Sleep
ax1.hist(times_before, bins=50, color='blue', alpha=0.7, edgecolor='black')
ax1.set_xlabel('Cycles')
ax1.set_ylabel('Frequency')
ax1.set_title('Before Sleep')
ax1.grid(True, alpha=0.3)

# Right plot: After Sleep
ax2.hist(times_after, bins=50, color='orange', alpha=0.7, edgecolor='black')
ax2.set_xlabel('Cycles')
ax2.set_ylabel('Frequency')
ax2.set_title('After Sleep')
ax2.grid(True, alpha=0.3)

# Make sure both plots have the same scale
min_val = min(times_before.min(), times_after.min())
max_val = max(times_before.max(), times_after.max())
ax1.set_xlim(min_val, max_val)
ax2.set_xlim(min_val, max_val)

plt.tight_layout()
plt.savefig('avx512_sleep_histogram.png', dpi=150)
plt.show()

# Also create a difference plot
plt.figure(figsize=(10, 6))
difference = times_after - times_before
plt.hist(difference, bins=50, color='red', alpha=0.7, edgecolor='black')
plt.axvline(0, color='black', linestyle='--', label='No Difference')
plt.xlabel('Cycle Difference (After - Before)')
plt.ylabel('Frequency')
plt.title('Timing Difference Distribution')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('avx512_difference_histogram.png', dpi=150)
plt.show()

print(f"Before sleep average: {times_before.mean():.1f} cycles")
print(f"After sleep average: {times_after.mean():.1f} cycles")
print(f"Difference: {times_after.mean() - times_before.mean():.1f} cycles")
print(f"Std deviation difference: {difference.std():.1f} cycles")