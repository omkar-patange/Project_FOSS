#include <iostream>
#include <chrono>

// Match the GPU version size
#define N (1024 * 1024 * 64) // 64M elements

void addVectors(int *a, int *b, int *c)
{
    for (int i = 0; i < N; i++)
    {
        c[i] = a[i] + b[i];
    }
}

int main()
{
    // Allocate vectors
    int *a = new int[N];
    int *b = new int[N];
    int *c = new int[N];

    printf("Vector size: %d elements (%zu MB)\n", N, (N * sizeof(int)) / (1024 * 1024));

    // Initialize data
    printf("Initializing vectors...\n");
    for (int i = 0; i < N; i++)
    {
        a[i] = i;
        b[i] = 2;
    }

    // Time the computation
    auto start = std::chrono::high_resolution_clock::now();

    addVectors(a, b, c);

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> cpu_time = end - start;

    // Print timing information
    printf("\nTiming Results:\n");
    printf("CPU Computation Time: %.2f ms\n", cpu_time.count());

    // Verify first few results
    printf("\nFirst 5 elements of the result: ");
    for (int i = 0; i < 5; i++)
    {
        printf("%d ", c[i]);
    }
    printf("\n");

    // Verify last few results
    printf("Last 5 elements of the result: ");
    for (int i = N - 5; i < N; i++)
    {
        printf("%d ", c[i]);
    }
    printf("\n");

    // Free memory
    delete[] a;
    delete[] b;
    delete[] c;

    return 0;
}
