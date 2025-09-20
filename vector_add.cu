/*
Summary Points:
-------------
1. Program Purpose:
   - Performs vector addition on GPU
   - Demonstrates basic CUDA parallelization
   - Compares GPU vs CPU performance

2. Program Flow:
   a) Allocate memory on CPU (host)
   b) Initialize input vectors
   c) Allocate GPU memory
   d) Copy data to GPU
   e) Run parallel addition
   f) Copy results back
   g) Show timing results

3. Key Components:
   - CUDA Kernel: Parallel addition code
   - Memory Management: cudaMalloc/cudaMemcpy
   - Thread Organization: blockIdx/threadIdx
   - Performance Timing: Using CUDA events

4. Technical Details:
   - Vector Size: 64M elements
   - Thread Block Size: 256
   - Memory Transfers: Host to Device (H2D)
   - Timing: Individual operation timing
*/

#include <iostream>
#include <cuda_runtime.h>
#include <chrono>

// Size of vectors - increasing size to better demonstrate GPU advantage
#define N (1024*1024*64)  // 64M elements

// CUDA Kernel
__global__ void addVectors(int *a, int *b, int *c) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N) {
        c[tid] = a[tid] + b[tid];
    }
}

// Function to print GPU properties
void printGPUProperties() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("\nGPU Device Properties:\n");
    printf("Device name: %s\n", prop.name);
    printf("Number of SMs: %d\n", prop.multiProcessorCount);
    printf("Max threads per block: %d\n", prop.maxThreadsPerBlock);
    printf("Max threads per SM: %d\n", prop.maxThreadsPerMultiProcessor);
}

int main() {
    // Print GPU properties
    printGPUProperties();

    // Host vectors
    int *h_a, *h_b, *h_c;
    // Device vectors
    int *d_a, *d_b, *d_c;
    
    printf("\nVector size: %d elements (%zu MB)\n", N, (N * sizeof(int)) / (1024*1024));
    
    // Allocate memory on host
    h_a = new int[N];
    h_b = new int[N];
    h_c = new int[N];

    // Initialize vectors on host
    printf("Initializing vectors...\n");
    for(int i = 0; i < N; i++) {
        h_a[i] = i;
        h_b[i] = 2;
    }

    // Start timing entire GPU operation
    auto start_total = std::chrono::high_resolution_clock::now();

    // Time memory allocation
    auto start_alloc = std::chrono::high_resolution_clock::now();
    
    // Allocate memory on GPU
    cudaMalloc(&d_a, N * sizeof(int));
    cudaMalloc(&d_b, N * sizeof(int));
    cudaMalloc(&d_c, N * sizeof(int));
    
    auto end_alloc = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> alloc_time = end_alloc - start_alloc;
    
    // Time memory transfer to GPU
    auto start_h2d = std::chrono::high_resolution_clock::now();
    
    cudaMemcpy(d_a, h_a, N * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, N * sizeof(int), cudaMemcpyHostToDevice);
    
    auto end_h2d = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> h2d_time = end_h2d - start_h2d;

    // Set up grid and block dimensions
    int blockSize = 256;
    int numBlocks = (N + blockSize - 1) / blockSize;
    
    printf("Grid configuration: %d blocks, %d threads per block\n", numBlocks, blockSize);

    // Time kernel execution
    auto start_kernel = std::chrono::high_resolution_clock::now();
    
    addVectors<<<numBlocks, blockSize>>>(d_a, d_b, d_c);
    cudaDeviceSynchronize();
    
    auto end_kernel = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> kernel_time = end_kernel - start_kernel;

    // Time memory transfer back to host
    auto start_d2h = std::chrono::high_resolution_clock::now();
    
    cudaMemcpy(h_c, d_c, N * sizeof(int), cudaMemcpyDeviceToHost);
    
    auto end_d2h = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> d2h_time = end_d2h - start_d2h;

    auto end_total = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> total_time = end_total - start_total;

    // Print timing information
    printf("\nTiming Results:\n");
    printf("GPU Memory Allocation: %.2f ms\n", alloc_time.count());
    printf("Transfer to GPU: %.2f ms\n", h2d_time.count());
    printf("Kernel Execution: %.2f ms\n", kernel_time.count());
    printf("Transfer from GPU: %.2f ms\n", d2h_time.count());
    printf("Total GPU Time: %.2f ms\n", total_time.count());

    // Verify first few results
    printf("\nFirst 5 elements of the result: ");
    for(int i = 0; i < 5; i++) {
        printf("%d ", h_c[i]);
    }
    printf("\n");

    // Verify last few results
    printf("Last 5 elements of the result: ");
    for(int i = N-5; i < N; i++) {
        printf("%d ", h_c[i]);
    }
    printf("\n");

    // Free GPU memory
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    // Free CPU memory
    delete[] h_a;
    delete[] h_b;
    delete[] h_c;

    // Check for any CUDA errors
    cudaError_t error = cudaGetLastError();
    if(error != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(error));
    }

    return 0;
}

/*
Compilation and Execution:
------------------------
Compilation:
nvcc vector_add.cu -o vector_add_gpu

Execution:
./vector_add_gpu
*/
