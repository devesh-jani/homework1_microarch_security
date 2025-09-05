#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <immintrin.h>
#include <unistd.h>     // for usleep

int main() {
    printf("Exercise: AVX512 Timing With Sleep AFTER\n");
    printf("========================================\n");

    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx512f")) {
        printf("AVX512 not supported on this processor\n");
        return 1;
    }

    __m512 a = _mm512_set1_ps(2.5f);
    __m512 b = _mm512_set1_ps(3.7f);
    volatile __m512 result;

    const int num_iterations = 1000000;
    uint64_t *times_before = malloc(num_iterations * sizeof(uint64_t));
    uint64_t *times_after  = malloc(num_iterations * sizeof(uint64_t));
    if (!times_before || !times_after) {
        printf("Memory allocation failed\n");
        return 1;
    }

    printf("Measuring AVX512 multiplications, with 100ms sleep AFTER each...\n");

    for (int i = 0; i < num_iterations; i++) {
        unsigned int aux;

        // First multiplication (before sleep)
        uint64_t start1 = __rdtscp(&aux);
        result = _mm512_mul_ps(a, b);
        uint64_t end1 = __rdtscp(&aux);
        times_before[i] = end1 - start1;

        // Sleep
        usleep(100000);  // 100 ms

        // Second multiplication (after sleep)
        uint64_t start2 = __rdtscp(&aux);
        result = _mm512_mul_ps(a, b);
        uint64_t end2 = __rdtscp(&aux);
        times_after[i] = end2 - start2;
    }

    // Save raw timing data
    FILE *f = fopen("avx512_sleep_compare.txt", "w");
    if (f) {
        for (int i = 0; i < num_iterations; i++) {
            fprintf(f, "%lu %lu\n", times_before[i], times_after[i]);
        }
        fclose(f);
        printf("Data saved to avx512_sleep_compare.txt\n");
    }

    free(times_before);
    free(times_after);
    return 0;
}
