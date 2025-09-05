#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <immintrin.h>
#include <unistd.h>

int main() {
    printf("Exercise 5: AVX2 with 100ms Delay\n");
    printf("=================================\n");
    
    // Check if AVX2 is supported 
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2")) {
        printf("AVX2 not supported on this processor\n");
        return 1;
    }
    
    printf("AVX2 is supported! Testing timing with delays...\n");
    
    __m256 a = _mm256_set1_ps(2.5f);
    __m256 b = _mm256_set1_ps(3.7f);
    volatile __m256 result;
    
    const int num_iterations = 1000000;
    uint64_t *first_times = malloc(num_iterations * sizeof(uint64_t));
    uint64_t *second_times = malloc(num_iterations * sizeof(uint64_t));
    
    if (!first_times || !second_times) {
        printf("Memory allocation failed\n");
        return 1;
    }
    
    printf("Measuring %d iterations (this will take a while due to 100ms delays)...\n", num_iterations);
    printf("Progress: ");
    fflush(stdout);
    
    for (int i = 0; i < num_iterations; i++) {
        // Show progress every 10000 iterations
        if (i % 10000 == 0) {
            printf(".");
            fflush(stdout);
        }
        
        // First AVX2 multiplication
        unsigned int aux;
        uint64_t start1 = __rdtscp(&aux);
        result = _mm256_mul_ps(a, b);
        uint64_t end1 = __rdtscp(&aux);
        first_times[i] = end1 - start1;
        
        // Wait 100ms (100,000 microseconds)
        usleep(100000);
        
        // Second AVX2 multiplication after delay
        uint64_t start2 = __rdtscp(&aux);
        result = _mm256_mul_ps(a, b);
        uint64_t end2 = __rdtscp(&aux);
        second_times[i] = end2 - start2;
    }
    printf("\n");
    
    // Calculate statistics
    uint64_t first_sum = 0, second_sum = 0;
    uint64_t first_min = UINT64_MAX, first_max = 0;
    uint64_t second_min = UINT64_MAX, second_max = 0;
    
    for (int i = 0; i < num_iterations; i++) {
        first_sum += first_times[i];
        second_sum += second_times[i];
        
        if (first_times[i] < first_min) first_min = first_times[i];
        if (first_times[i] > first_max) first_max = first_times[i];
        if (second_times[i] < second_min) second_min = second_times[i];
        if (second_times[i] > second_max) second_max = second_times[i];
    }
    
    uint64_t first_avg = first_sum / num_iterations;
    uint64_t second_avg = second_sum / num_iterations;
    
    printf("\nResults:\n");
    printf("First AVX2  - Avg: %lu cycles, Min: %lu, Max: %lu\n", first_avg, first_min, first_max);
    printf("Second AVX2 - Avg: %lu cycles, Min: %lu, Max: %lu\n", second_avg, second_min, second_max);
    printf("Difference: %ld cycles\n", (long)(second_avg - first_avg));
    
    if (second_avg > first_avg) {
        printf("Second operation is SLOWER by %lu cycles (%.2f%%)\n", 
               second_avg - first_avg, 
               100.0 * (second_avg - first_avg) / first_avg);
    } else {
        printf("Second operation is FASTER by %lu cycles (%.2f%%)\n", 
               first_avg - second_avg, 
               100.0 * (first_avg - second_avg) / first_avg);
    }
    
    // Save data for plotting distributions
    FILE *first_file = fopen("avx2_first.txt", "w");
    FILE *second_file = fopen("avx2_second.txt", "w");
    
    if (first_file && second_file) {
        for (int i = 0; i < num_iterations; i++) {
            fprintf(first_file, "%lu\n", first_times[i]);
            fprintf(second_file, "%lu\n", second_times[i]);
        }
        fclose(first_file);
        fclose(second_file);
        printf("Data saved to avx2_first.txt and avx2_second.txt\n");
    } else {
        printf("Error: Could not save data files\n");
    }
    
    free(first_times);
    free(second_times);
    
    return 0;
}