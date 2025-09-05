#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <immintrin.h>

int main() {
    printf("Exercise 2: AVX2 Operation Timing\n");
    printf("=================================\n");
    
    // Check if AVX2 is supported
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2")) {
        printf("AVX2 not supported on this processor\n");
        return 1;
    }
    
    // Create AVX2 vectors
    __m256 evens = _mm256_set_ps(2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0);
    __m256 odds = _mm256_set_ps(1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0);
    volatile __m256 result;
    _mm_mfence();  
    const int num_iterations = 1000000;
    uint64_t *times = malloc(num_iterations * sizeof(uint64_t));
    
    if (!times) {
        printf("Memory allocation failed\n");
        return 1;
    }
    
    printf("Measuring AVX2 multiplication operations...\n");
    
    // Time AVX2 multiplications
    for (int i = 0; i < num_iterations; i++) {
        unsigned int aux;
        uint64_t start = __rdtscp(&aux);
        result = _mm256_mul_ps(evens, odds);
        uint64_t end = __rdtscp(&aux);
        
        times[i] = end - start;
    }
    
    // Calculate statistics
    uint64_t sum = 0;
    uint64_t min_time = UINT64_MAX, max_time = 0;
    
    for (int i = 0; i < num_iterations; i++) {
        sum += times[i];
        if (times[i] < min_time) min_time = times[i];
        if (times[i] > max_time) max_time = times[i];
    }
    
    uint64_t avg = sum / num_iterations;
    
    printf("\nResults:\n");
    printf("AVX2 Multiplication - Avg: %lu cycles, Min: %lu, Max: %lu\n", avg, min_time, max_time);
    
    // Save data to file for plotting
    FILE *data_file = fopen("avx2_timing.txt", "w");
    if (data_file) {
        for (int i = 0; i < num_iterations; i++) {
            fprintf(data_file, "%lu\n", times[i]);
        }
        fclose(data_file);
        printf("Data saved to avx2_timing.txt\n");
    } else {
        printf("Error: Could not save data file\n");
    }
    
    free(times);
    
    return 0;
}