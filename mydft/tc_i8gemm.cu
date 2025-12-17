#include <cublas_v2.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <numeric>
#include <algorithm>
#include <cmath>

#ifdef USE_INT8
using mt = char; // matrix type
using rt = int;  // result type
using st = int;  // scalar type
cudaDataType   Atype = CUDA_R_8I;
cudaDataType   Ctype = CUDA_R_32I;
cublasComputeType_t   computeType = CUBLAS_COMPUTE_32I;
const char* dtype_name = "INT8";
#else
// using FP16
#include <cuda_fp16.h>
using mt = half;
using rt = half;
using st = half;
cudaDataType   Atype = CUDA_R_16F;
cudaDataType   Ctype = CUDA_R_16F;
cublasComputeType_t   computeType = CUBLAS_COMPUTE_16F;
const char* dtype_name = "FP16";
#endif

struct PerfResult {
    double avg_time_ms;
    double min_time_ms;
    double max_time_ms;
    double std_dev_ms;
    double tops;
    double bandwidth_gb_s;
};

PerfResult run_gemm_benchmark(int m, int n, int k, int warmup_runs, int test_runs);
PerfResult run_gemm_benchmark_with_algo(int m, int n, int k, int warmup_runs, int test_runs, cublasGemmAlgo_t algo);

// Calculate FLOPS for GEMM: 2*M*N*K
double calculate_operations(int m, int n, int k) {
    return 2.0 * m * n * k;
}

// Calculate memory bandwidth
double calculate_bandwidth(int m, int n, int k, double time_ms) {
    size_t bytes_read = (size_t)(m * k + k * n) * sizeof(mt);
    size_t bytes_write = (size_t)(m * n) * sizeof(rt);
    size_t total_bytes = bytes_read + bytes_write;
    return (total_bytes / 1e9) / (time_ms / 1000.0); // GB/s
}

PerfResult run_gemm_benchmark(int m, int n, int k, int warmup_runs, int test_runs) {
    mt *A, *B;
    rt *C;
    
    // Allocate device memory
    cudaMalloc(&A, sizeof(A[0]) * m * k);
    cudaMalloc(&B, sizeof(B[0]) * n * k);
    cudaMalloc(&C, sizeof(C[0]) * m * n);
    
    // Initialize with random data (optional but recommended)
    cudaMemset(A, 1, sizeof(mt) * m * k);
    cudaMemset(B, 1, sizeof(mt) * n * k);
    cudaMemset(C, 0, sizeof(rt) * m * n);
    
    st alpha = 1;
    st beta = 0;
    
    cublasHandle_t h;
    cublasCreate(&h);
    
    // Warmup runs
    for (int i = 0; i < warmup_runs; i++) {
        cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
                     m, n, k,
                     &alpha, A, Atype, k, 
                     B, Atype, k,
                     &beta, C, Ctype, m,
                     computeType, CUBLAS_GEMM_DEFAULT);
    }
    cudaDeviceSynchronize();
    
    // Timing runs
    std::vector<double> times;
    times.reserve(test_runs);
    
    for (int i = 0; i < test_runs; i++) {
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        
        cudaEventRecord(start);
        cublasStatus_t stat = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
                                           m, n, k,
                                           &alpha, A, Atype, k, 
                                           B, Atype, k,
                                           &beta, C, Ctype, m,
                                           computeType, CUBLAS_GEMM_DEFAULT);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        
        if (stat != CUBLAS_STATUS_SUCCESS) {
            std::cerr << "cuBLAS error: " << stat << std::endl;
        }
        
        float milliseconds = 0;
        cudaEventElapsedTime(&milliseconds, start, stop);
        times.push_back(milliseconds);
        
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }
    
    // Calculate statistics
    double avg = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
    double min = *std::min_element(times.begin(), times.end());
    double max = *std::max_element(times.begin(), times.end());
    
    double sq_sum = 0;
    for (double t : times) {
        sq_sum += (t - avg) * (t - avg);
    }
    double std_dev = std::sqrt(sq_sum / times.size());
    
    // Calculate TOPS (using minimum time for peak performance)
    double ops = calculate_operations(m, n, k);
    double tops = (ops / 1e12) / (min / 1000.0);
    double bandwidth = calculate_bandwidth(m, n, k, min);
    
    // Cleanup
    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
    cublasDestroy(h);
    
    return {avg, min, max, std_dev, tops, bandwidth};
}

// Specialized benchmark for testing different cuBLAS algorithms
PerfResult run_gemm_benchmark_with_algo(int m, int n, int k, int warmup_runs, int test_runs, cublasGemmAlgo_t algo) {
    mt *A, *B;
    rt *C;
    
    // Allocate device memory
    cudaMalloc(&A, sizeof(A[0]) * m * k);
    cudaMalloc(&B, sizeof(B[0]) * n * k);
    cudaMalloc(&C, sizeof(C[0]) * m * n);
    
    // Initialize with random data
    cudaMemset(A, 1, sizeof(mt) * m * k);
    cudaMemset(B, 1, sizeof(mt) * n * k);
    cudaMemset(C, 0, sizeof(rt) * m * n);
    
    st alpha = 1;
    st beta = 0;
    
    cublasHandle_t h;
    cublasCreate(&h);
    
    // Try to use the algorithm, fallback to default if not supported
    cublasStatus_t stat;
    
    // Warmup runs
    for (int i = 0; i < warmup_runs; i++) {
        stat = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
                           m, n, k,
                           &alpha, A, Atype, k, 
                           B, Atype, k,
                           &beta, C, Ctype, m,
                           computeType, algo);
        if (stat != CUBLAS_STATUS_SUCCESS) {
            // Fallback to default algorithm
            algo = CUBLAS_GEMM_DEFAULT;
            break;
        }
    }
    cudaDeviceSynchronize();
    
    // Timing runs
    std::vector<double> times;
    times.reserve(test_runs);
    
    for (int i = 0; i < test_runs; i++) {
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        
        cudaEventRecord(start);
        stat = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
                           m, n, k,
                           &alpha, A, Atype, k, 
                           B, Atype, k,
                           &beta, C, Ctype, m,
                           computeType, algo);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        
        if (stat != CUBLAS_STATUS_SUCCESS) {
            times.push_back(1000.0); // Large penalty for failed algorithms
        } else {
            float milliseconds = 0;
            cudaEventElapsedTime(&milliseconds, start, stop);
            times.push_back(milliseconds);
        }
        
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }
    
    // Calculate statistics
    double avg = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
    double min = *std::min_element(times.begin(), times.end());
    double max = *std::max_element(times.begin(), times.end());
    
    double sq_sum = 0;
    for (double t : times) {
        sq_sum += (t - avg) * (t - avg);
    }
    double std_dev = std::sqrt(sq_sum / times.size());
    
    // Calculate TOPS (using minimum time for peak performance)
    double ops = calculate_operations(m, n, k);
    double tops = (ops / 1e12) / (min / 1000.0);
    double bandwidth = calculate_bandwidth(m, n, k, min);
    
    // Cleanup
    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
    cublasDestroy(h);
    
    return {avg, min, max, std_dev, tops, bandwidth};
}

void print_results(int m, int n, int k, const PerfResult& result) {
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "\n========================================\n";
    std::cout << "Matrix Dimensions: M=" << m << ", N=" << n << ", K=" << k << "\n";
    std::cout << "Data Type: " << dtype_name << "\n";
    std::cout << "========================================\n";
    std::cout << "Timing Results:\n";
    std::cout << "  Average Time: " << result.avg_time_ms << " ms\n";
    std::cout << "  Min Time:     " << result.min_time_ms << " ms\n";
    std::cout << "  Max Time:     " << result.max_time_ms << " ms\n";
    std::cout << "  Std Dev:      " << result.std_dev_ms << " ms\n";
    std::cout << "----------------------------------------\n";
    std::cout << "Performance Metrics:\n";
    std::cout << "  TOPS (peak):  " << result.tops << " TOPS\n";
    std::cout << "  Bandwidth:    " << result.bandwidth_gb_s << " GB/s\n";
    std::cout << "========================================\n\n";
}

int main() {
    // Get GPU properties
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::cout << "GPU: " << prop.name << "\n";
    std::cout << "Compute Capability: " << prop.major << "." << prop.minor << "\n";
    
    // Check for Tensor Core support
    if (prop.major >= 7) {
        std::cout << "Tensor Cores: SUPPORTED (sm_" << prop.major << prop.minor << ")\n";
    } else {
        std::cout << "Tensor Cores: NOT SUPPORTED\n";
    }
    std::cout << "\n";

    // Test configuration
    int warmup_runs = 10;
    int test_runs = 100;
    
    // Test different matrix sizes
    // std::vector<int> dims = {1024, 2048, 4096, 8192};
    
    // std::cout << "Running Performance Tests...\n";
    // std::cout << "Warmup runs: " << warmup_runs << "\n";
    // std::cout << "Test runs: " << test_runs << "\n\n";
    
    // for (int dim : dims) {
    //     PerfResult result = run_gemm_benchmark(dim, dim, dim, warmup_runs, test_runs);
    //     print_results(dim, dim, dim, result);
    // }
    
    // Test non-square matrices with small K
    std::cout << "\nSmall-K Matrix Tests (32x16xN):\n";
    const int small_k = 16;
    std::vector<std::tuple<int, int, int>> small_k_tests = {
        {small_k * 4, 131072, small_k},     // Padded with larger N
    };
    
    for (auto& test : small_k_tests) {
        int m = std::get<0>(test);
        int n = std::get<1>(test);
        int k = std::get<2>(test);
        
        std::cout << "\nTesting specialized algorithms for M=" << m << ", N=" << n << ", K=" << k << ":\n";
        
        // Test different cuBLAS algorithms
        std::vector<std::pair<cublasGemmAlgo_t, std::string>> algos = {
            {CUBLAS_GEMM_DEFAULT, "DEFAULT"},
            {CUBLAS_GEMM_DEFAULT_TENSOR_OP, "TENSOR_OP"},
            {CUBLAS_GEMM_ALGO0_TENSOR_OP, "ALGO0_TENSOR_OP"},
            {CUBLAS_GEMM_ALGO1_TENSOR_OP, "ALGO1_TENSOR_OP"},
            {CUBLAS_GEMM_ALGO2_TENSOR_OP, "ALGO2_TENSOR_OP"},
            {CUBLAS_GEMM_ALGO3_TENSOR_OP, "ALGO3_TENSOR_OP"}
        };
        
        PerfResult best_result;
        std::string best_algo_name;
        double best_time = std::numeric_limits<double>::max();
        
        for (auto& algo_pair : algos) {
            PerfResult result = run_gemm_benchmark_with_algo(m, n, k, warmup_runs, test_runs/10, algo_pair.first);
            std::cout << "  " << algo_pair.second << ": " << result.min_time_ms << " ms, " 
                      << result.tops << " TOPS\n";
            
            if (result.min_time_ms < best_time) {
                best_time = result.min_time_ms;
                best_result = result;
                best_algo_name = algo_pair.second;
            }
        }
        
        std::cout << "  BEST: " << best_algo_name << " - " << best_result.min_time_ms 
                  << " ms, " << best_result.tops << " TOPS\n";
    }
    
    
    return 0;
}