#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <immintrin.h>

int main() {
    printf("Exercise 3: AVX512 Operation Timing\n");
    printf("===================================\n");
    
    // Check if AVX512 is supported
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx512f")) {
        printf("AVX512 not supported on this processor\n");
        printf("This is expected on many systems - AVX512 is only available on newer Intel processors\n");
        return 1;
    }
    
    printf("AVX512 is supported! Proceeding with timing measurements...\n");
    
    // Create AVX512 vectors (16 single-precision floats each)
    __m512 a = _mm512_set1_ps(2.5f);  // Set all 16 elements to 2.5
    __m512 b = _mm512_set1_ps(3.7f);  // Set all 16 elements to 3.7
    volatile __m512 result;
    
    const int num_iterations = 1000000;
    uint64_t *times = malloc(num_iterations * sizeof(uint64_t));
    
    if (!times) {
        printf("Memory allocation failed\n");
        return 1;
    }
    
    printf("Measuring AVX512 multiplication operations...\n");
    
    
    // Time AVX512 multiplications
    for (int i = 0; i < num_iterations; i++) {
        unsigned int aux;
        uint64_t start = __rdtscp(&aux);
        result = _mm512_mul_ps(a, b);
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
    printf("AVX512 Multiplication - Avg: %lu cycles, Min: %lu, Max: %lu\n", avg, min_time, max_time);
    
    // Save data to file for plotting
    FILE *data_file = fopen("avx512_timing.txt", "w");
    if (data_file) {
        for (int i = 0; i < num_iterations; i++) {
            fprintf(data_file, "%lu\n", times[i]);
        }
        fclose(data_file);
        printf("Data saved to avx512_timing.txt\n");
    } else {
        printf("Error: Could not save data file\n");
    }
    
    free(times);
    
    return 0;
}