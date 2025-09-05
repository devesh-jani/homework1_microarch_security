#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <immintrin.h>
#include <errno.h>

#define CACHE_LINE_SIZE 64
#define KB 1024UL
#define MB (1024UL * KB)

// More aggressive cache flushing
static inline void flush_and_wait(void* addr) {
    _mm_clflush(addr);
    _mm_mfence();
    _mm_clflush(addr);  // double flush
    _mm_mfence();
}

// Precise timing with serialization
static inline uint64_t time_memory_access(volatile void* addr) {
    _mm_mfence();
    _mm_lfence();
    unsigned int aux;
    uint64_t start = __rdtscp(&aux);
    _mm_lfence();
    volatile char dummy = *(volatile char*)addr;
    _mm_lfence();
    uint64_t end = __rdtscp(&aux);
    _mm_mfence();
    (void)dummy;
    return end - start;
}

// Try to read LLC size from sysfs; fallback to cpuinfo; then to default
size_t get_llc_size_bytes() {
    // sysfs first
    const char *candidates[] = {
        "/sys/devices/system/cpu/cpu0/cache/index3/size",
        "/sys/devices/system/cpu/cpu0/cache/index2/size",
    };
    char buf[64];
    for (size_t i = 0; i < sizeof(candidates)/sizeof(candidates[0]); i++) {
        FILE *f = fopen(candidates[i], "r");
        if (!f) continue;
        if (fgets(buf, sizeof(buf), f)) {
            unsigned long val = 0;
            char unit = 'K';
            if (sscanf(buf, "%lu%c", &val, &unit) >= 1) {
                fclose(f);
                if (unit == 'M') return val * MB;
                if (unit == 'K') return val * KB;
                return val; // bytes
            }
        }
        fclose(f);
    }

    // fallback to /proc/cpuinfo (often L2, but better than nothing)
    FILE *fp = fopen("/proc/cpuinfo", "r");
    if (fp) {
        while (fgets(buf, sizeof(buf), fp)) {
            if (strstr(buf, "cache size")) {
                int size_kb;
                if (sscanf(buf, "cache size : %d KB", &size_kb) == 1) {
                    fclose(fp);
                    // Assume LLC >= this; scale up to be safe
                    return (size_t)size_kb * KB * 2;
                }
            }
        }
        fclose(fp);
    }

    // conservative default
    return 16UL * MB;
}

int main() {
    printf("Aligned Cache Timing Experiment\n");
    printf("===============================\n");

    long PAGE = sysconf(_SC_PAGESIZE);
    if (PAGE <= 0) PAGE = 4096;

    printf("Cache line size: %d bytes\n", CACHE_LINE_SIZE);
    printf("Page size: %ld bytes\n", PAGE);

    size_t llc_size = get_llc_size_bytes();
    printf("LLC (estimated): %zu MB\n", llc_size / MB);

    // hit buffer well within LLC; miss buffer well beyond LLC
    size_t hit_buffer_size  = llc_size / 8;    // 12.5% of LLC
    size_t miss_buffer_size = llc_size * 8;    // 8x LLC

    char *hit_buffer = NULL, *miss_buffer = NULL;
    if (posix_memalign((void**)&hit_buffer, (size_t)PAGE, hit_buffer_size)) {
        fprintf(stderr, "Hit buffer alignment failed: %s\n", strerror(errno));
        return 1;
    }
    if (posix_memalign((void**)&miss_buffer, (size_t)PAGE, miss_buffer_size)) {
        fprintf(stderr, "Miss buffer alignment failed: %s\n", strerror(errno));
        return 1;
    }

    memset(hit_buffer,  0xAA, hit_buffer_size);
    memset(miss_buffer, 0x55, miss_buffer_size);

    const int num_iterations = 500000;
    uint64_t *hit_times  = (uint64_t*)malloc(num_iterations * sizeof(uint64_t));
    uint64_t *miss_times = (uint64_t*)malloc(num_iterations * sizeof(uint64_t));
    if (!hit_times || !miss_times) {  // <-- FIXED
        fprintf(stderr, "Timing array allocation failed\n");
        return 1;
    }

    // Warm up hit buffer (load all lines)
    for (size_t i = 0; i < hit_buffer_size; i += CACHE_LINE_SIZE) {
        volatile char d = hit_buffer[i];
        (void)d;
    }

    // --- measure hits ---
    for (int i = 0; i < num_iterations; i++) {
        size_t offset = (size_t)i * CACHE_LINE_SIZE % hit_buffer_size;
        offset &= ~(CACHE_LINE_SIZE - 1);
        volatile char *addr = &hit_buffer[offset];

        // keep it hot
        volatile char warmup = *addr;
        (void)warmup;

        hit_times[i] = time_memory_access(addr);

        // periodic re-warm
        if ((i & 0x3FFF) == 0) { // every ~16k iters
            for (size_t j = 0; j < hit_buffer_size; j += CACHE_LINE_SIZE) {
                volatile char d = hit_buffer[j];
                (void)d;
            }
        }
    }

    // --- measure misses ---
    // large stride (PAGE) to avoid reusing set; flush target and neighbors
    for (int i = 0; i < num_iterations; i++) {
        size_t offset = ((size_t)i * (size_t)PAGE) % miss_buffer_size;
        offset &= ~(CACHE_LINE_SIZE - 1);
        volatile char *addr = &miss_buffer[offset];

        flush_and_wait((void*)addr);
        if (offset >= CACHE_LINE_SIZE)
            flush_and_wait((void*)(addr - CACHE_LINE_SIZE));
        if (offset + CACHE_LINE_SIZE < miss_buffer_size)
            flush_and_wait((void*)(addr + CACHE_LINE_SIZE));

        // short spin to let CLFLUSH drain
        for (volatile int spin = 0; spin < 16; ++spin) {}

        miss_times[i] = time_memory_access(addr);
    }

    // stats
    uint64_t hit_sum=0, hit_min=~0ULL, hit_max=0;
    uint64_t miss_sum=0, miss_min=~0ULL, miss_max=0;
    for (int i = 0; i < num_iterations; i++) {
        uint64_t h = hit_times[i], m = miss_times[i];
        hit_sum += h; if (h < hit_min) hit_min = h; if (h > hit_max) hit_max = h;
        miss_sum += m; if (m < miss_min) miss_min = m; if (m > miss_max) miss_max = m;
    }
    uint64_t hit_avg  = hit_sum  / num_iterations;
    uint64_t miss_avg = miss_sum / num_iterations;

    printf("\n=== ALIGNED CACHE TIMING RESULTS ===\n");
    printf("Cache Hits   - Avg: %4lu cycles, Min: %3lu, Max: %4lu\n", hit_avg,  hit_min,  hit_max);
    printf("Cache Misses - Avg: %4lu cycles, Min: %3lu, Max: %4lu\n", miss_avg, miss_min, miss_max);
    printf("\nMiss penalty (avg): %ld cycles (%.1fx)\n",
           (long)(miss_avg - hit_avg), miss_avg / (double)hit_avg);

    // Save CSV
    FILE *csv = fopen("aligned_cache_timing.csv", "w");
    if (csv) {
        fprintf(csv, "measurement,hit_cycles,miss_cycles\n");
        for (int i = 0; i < num_iterations; i++)
            fprintf(csv, "%d,%lu,%lu\n", i, hit_times[i], miss_times[i]);
        fclose(csv);
        printf("Saved: aligned_cache_timing.csv\n");
    } else {
        perror("fopen(aligned_cache_timing.csv)");
    }

    printf("\nAlignment info:\n");
    printf("Hit  buffer: %p (mod %ld = %lu)\n",
           (void*)hit_buffer, PAGE, (unsigned long)((uintptr_t)hit_buffer % (size_t)PAGE));
    printf("Miss buffer: %p (mod %ld = %lu)\n",
           (void*)miss_buffer, PAGE, (unsigned long)((uintptr_t)miss_buffer % (size_t)PAGE));

    free(hit_times);
    free(miss_times);
    free(hit_buffer);
    free(miss_buffer);
    return 0;
}
