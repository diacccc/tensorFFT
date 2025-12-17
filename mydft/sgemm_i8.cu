#include <cuda_runtime.h>
#include <mma.h>
#include <iostream>
#include <vector>
#include <random>
#include <cassert>
#include <bitset>
#include <fstream>
using namespace nvcuda::wmma;
using namespace nvcuda::wmma::experimental;

// IEEE 754 single precision format:
// Sign: 1 bit, Exponent: 8 bits, Mantissa: 23 bits
#define MANTISSA_BITS 23
#define EXPONENT_BITS 8
#define SIGN_BITS 1


// Find max exponent for each row (for matrix A in col-major)
__global__ void row_max_exp_kernel(
    const float* input,     // Input col-major matrix [M x N]
    uint8_t* max_exp,         // Output array [M] - max value for each row
    int M,                  // Number of rows
    int N                   // Number of columns
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= M) return;

    // Iterate through all columns for this row
    for (int col = 0; col < N; col++) {
        uint32_t bits = __float_as_uint(input[col * M + row]);
        max_exp[row] = max(max_exp[row], (uint8_t) ((bits >> 23) & 0xFF));
    }
}

// Find max exponent for each col (for matrix B in row-major)
__global__ void col_max_exp_kernel(
    const float* input,     // Input row-major matrix [M x N]
    uint8_t* max_exp,       // Output array [M] - max value for each row
    int M,                  // Number of rows
    int N                   // Number of columns
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (col >= N) return;

    // Iterate through all columns for this row
    for (int row = 0; row < M; row++) {
        uint32_t bits = __float_as_uint(input[row * N + col]);
        max_exp[col] = max(max_exp[col], (uint8_t) ((bits >> 23) & 0xFF));
    }
}




// CUDA kernel to split FP32 mantissa into 4 parts
__global__ void split_A_col_major_kernel(
    const float* input,     // Input col-major matrix [M x N]
    const uint8_t *max_exp,
    int8_t* mant,           // Output matrix [4*M x N] 
    int M,                  // Number of rows
    int N                   // Number of columns
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;  // Column index
    int row = blockIdx.y * blockDim.y + threadIdx.y;  // Row index
    
    if (col >= N || row >= M) return;
    
    // Get input element (col-major indexing)
    int input_idx = col * M + row;
    float val = input[input_idx];
    
    // Extract mantissa bits using bit manipulation
    uint32_t bits = __float_as_uint(val);
    int8_t sign = (bits & 0x80000000) >> 24; // Extract sign bit
    uint8_t exp_bits = (bits >> 23) & 0xFF;
    uint8_t exp_diff = max_exp[row] - exp_bits;
    uint32_t mantissa = ((bits & 0x7FFFFF) | 0x800000) >> exp_diff; // Extract mantissa (23 bits)
    
    // Store in output matrix with new layout:
    // First M rows: part0 values
    // Next M rows: part1 values, etc.
    int base_output_idx = col * 4 * M + 4 * row;

    mant[base_output_idx + 0] = val > 0 ? ((mantissa >> 17) & 0x7F) : ((mantissa >> 17) & 0x7F) * -1;  // Top 7 bits + sign bit
    mant[base_output_idx + 1] = val > 0 ? ((mantissa >> 10) & 0x7F) : ((mantissa >> 10) & 0x7F) * -1;  // Next 7 bits + sign bit
    mant[base_output_idx + 2] = val > 0 ? ((mantissa >> 3) & 0x7F) : ((mantissa >> 3) & 0x7F) * -1;  // Next 7 bits + sign bit
    mant[base_output_idx + 3] = val > 0 ? ((mantissa << 4) & 0x7F) : (((mantissa << 4) & 0x7F) * -1);  // Next 3 bits + sign bit
}



// CUDA kernel to split FP32 mantissa into 4 parts
__global__ void split_B_row_major_kernel(
    const float* input,     // Input row-major matrix [M x N]
    const uint8_t *max_exp,
    int8_t* mant,           // Output matrix [4*M x N] 
    int M,                  // Number of rows
    int N                   // Number of columns
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;  // Column index
    int row = blockIdx.y * blockDim.y + threadIdx.y;  // Row index
    
    if (col >= N || row >= M) return;
    
    // Get input element (col-major indexing)
    int input_idx = row * N + col;
    float val = input[input_idx];
    
    // Extract mantissa bits using bit manipulation
    uint32_t bits = __float_as_uint(val);
    int8_t sign = (bits & 0x80000000) >> 24; // Extract sign bit
    uint8_t exp_bits = (bits >> 23) & 0xFF;
    uint8_t exp_diff = max_exp[col] - exp_bits;
    uint32_t mantissa = ((bits & 0x7FFFFF) | 0x800000) >> exp_diff; // Extract mantissa (23 bits)
    
    int base_output_idx = row * 4 * N + 4 * col;

    mant[base_output_idx + 0] = val > 0 ? ((mantissa >> 17) & 0x7F) : ((mantissa >> 17) & 0x7F) * -1;  // Top 7 bits + sign bit
    mant[base_output_idx + 1] = val > 0 ? ((mantissa >> 10) & 0x7F) : ((mantissa >> 10) & 0x7F) * -1;  // Next 7 bits + sign bit
    mant[base_output_idx + 2] = val > 0 ? ((mantissa >> 3) & 0x7F) : ((mantissa >> 3) & 0x7F) * -1;  // Next 7 bits + sign bit
    mant[base_output_idx + 3] = val > 0 ? ((mantissa << 4) & 0x7F) : (((mantissa << 4) & 0x7F) * -1);  // Next 3 bits + sign bit
}

void test_split_A()
{
    const int M = 4;
    const int N = 4;

    // Allocate and initialize host input matrix
    std::vector<float> h_input(M * N);
    std::mt19937 gen(0);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
    for (auto& val : h_input) val = dist(gen);
    

    // Allocate device matrices
    float* d_input;
    uint8_t* d_exp;
    int8_t* d_mant;
    cudaMalloc(&d_input, h_input.size() * sizeof(float));
    cudaMalloc(&d_exp, M * sizeof(uint8_t));
    cudaMalloc(&d_mant, h_input.size() * 4 * sizeof(int8_t));

    // Copy host input to device
    cudaMemcpy(d_input, h_input.data(), h_input.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_exp, 0, M * sizeof(uint8_t));
    cudaMemset(d_mant, 0, h_input.size() * 4 * sizeof(int8_t));

    // Launch the kernel
    dim3 threads(16, 16);
    dim3 blocks((N + threads.x - 1) / threads.x, (M + threads.y - 1) / threads.y);

    row_max_exp_kernel<<<blocks, threads>>>(d_input, d_exp, M, N);
    split_A_col_major_kernel<<<blocks, threads>>>(d_input, d_exp, d_mant, M, N);
    cudaDeviceSynchronize();

    // Copy results back to host
    std::vector<uint8_t> h_exp(h_input.size());
    std::vector<int8_t> h_mant(h_input.size() * 4);
    cudaMemcpy(h_exp.data(), d_exp, N * sizeof(uint8_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_mant.data(), d_mant, h_mant.size() * sizeof(int8_t), cudaMemcpyDeviceToHost);

    // Print results
    std::cout << "Input Matrix (col-major):" << std::endl;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            uint32_t bits = *reinterpret_cast<uint32_t*>(&h_input[j * M + i]);
            std::cout << std::bitset<32>(bits) << " ";
        }
        std::cout << std::endl;
    }

    for (int i = 0; i < M; ++i) {
        std::cout << "Max Exponent Row " << i << ": " << std::bitset<8>(h_exp[i]) << std::endl;
    }

    for (int i = 0; i < 4 * M; ++i) {
        std::cout << "Mantissa Part " << i % 4 << ", Row " << i / 4 << ": ";
        for (int j = 0; j < N; ++j) {
            std::cout << std::bitset<8>(static_cast<uint8_t>(h_mant[j * 4 * M + i])) << " ";
        }
        std::cout << std::endl;
    }
}

void test_split_B()
{
    const int M = 4;
    const int N = 4;

    // Allocate and initialize host input matrix
    std::vector<float> h_input(M * N);
    std::mt19937 gen(0);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
    for (auto& val : h_input) val = dist(gen);
    

    // Allocate device matrices
    float* d_input;
    uint8_t* d_exp;
    int8_t* d_mant;
    cudaMalloc(&d_input, h_input.size() * sizeof(float));
    cudaMalloc(&d_exp, N * sizeof(uint8_t));
    cudaMalloc(&d_mant, h_input.size() * 4 * sizeof(int8_t));

    // Copy host input to device
    cudaMemcpy(d_input, h_input.data(), h_input.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_exp, 0, N * sizeof(uint8_t));
    cudaMemset(d_mant, 0, h_input.size() * 4 * sizeof(int8_t));

    // Launch the kernel
    dim3 threads(16, 16);
    dim3 blocks((N + threads.x - 1) / threads.x, (M + threads.y - 1) / threads.y);

    col_max_exp_kernel<<<blocks, threads>>>(d_input, d_exp, M, N);
    split_B_row_major_kernel<<<blocks, threads>>>(d_input, d_exp, d_mant, M, N);
    cudaDeviceSynchronize();

    // Copy results back to host
    std::vector<uint8_t> h_exp(h_input.size());
    std::vector<int8_t> h_mant(h_input.size() * 4);
    cudaMemcpy(h_exp.data(), d_exp, N * sizeof(uint8_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_mant.data(), d_mant, h_mant.size() * sizeof(int8_t), cudaMemcpyDeviceToHost);

    // Print results
    std::cout << "Input Matrix (row-major):" << std::endl;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            uint32_t bits = *reinterpret_cast<uint32_t*>(&h_input[i * N + j]);
            std::cout << std::bitset<32>(bits) << " ";
        }
        std::cout << std::endl;
    }

    for (int i = 0; i < N; ++i) {
        std::cout << "Max Exponent Col " << i << ": " << std::bitset<8>(h_exp[i]) << std::endl;
    }

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < 4 * N; ++j) {
            std::cout << std::bitset<8>(static_cast<uint8_t>(h_mant[i * 4 * N + j])) << " ";
        }
        std::cout << std::endl;
    }
}

// __global__ void wmma_int8_kernel(int8_t* a, int8_t* b, int* c, int lda, int ldb, int ldc) {
//     // Declare the fragments
//     fragment<matrix_a, 16, 16, 16, int8_t, col_major> a_frag;
//     fragment<matrix_b, 16, 16, 16, int8_t, row_major> b_frag;
//     fragment<accumulator, 16, 16, 16, int> acc_frag;

//     // Initialize the output to zero
//     fill_fragment(acc_frag, 0);

//     // Load the inputs
//     load_matrix_sync(a_frag, a, lda);
//     load_matrix_sync(b_frag, b, ldb);

//     // Perform the matrix multiplication
//     mma_sync(acc_frag, a_frag, b_frag, acc_frag);

//     // Store the output
//     store_matrix_sync(c, acc_frag, ldc, mem_row_major);
// }

__global__ void wmma_int8_kernel(int8_t* a, int8_t* b, int* c, 
                                  int M, int N, int K,
                                  int lda, int ldb, int ldc) {
    // Tile size
    const int WMMA_M = 16;
    const int WMMA_N = 16;
    const int WMMA_K = 16;
    
    // Compute which output tile this thread block handles
    int warpM = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
    int warpN = (blockIdx.y * blockDim.y + threadIdx.y);
    
    // Declare the fragments
    fragment<matrix_a, WMMA_M, WMMA_N, WMMA_K, int8_t, col_major> a_frag;
    fragment<matrix_b, WMMA_M, WMMA_N, WMMA_K, int8_t, row_major> b_frag;
    fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, int> acc_frag;

    // Initialize the output to zero
    fill_fragment(acc_frag, 0);

    // Loop over K dimension in WMMA_K sized tiles
    for (int k = 0; k < K; k += WMMA_K) {
        // Compute pointers to the current tiles
        int aRow = warpM * WMMA_M;
        int aCol = k;
        int bRow = k;
        int bCol = warpN * WMMA_N;
        
        // Bounds check
        if (aRow < M && bCol < N && aCol < K) {
            // Load the inputs
            load_matrix_sync(a_frag, a + aRow + aCol * lda, lda);
            load_matrix_sync(b_frag, b + bRow * ldb + bCol, ldb);

            // Perform the matrix multiplication
            mma_sync(acc_frag, a_frag, b_frag, acc_frag);
        }
    }

    // Store the output
    int cRow = warpM * WMMA_M;
    int cCol = warpN * WMMA_N;
    
    if (cRow < M && cCol < N) {
        store_matrix_sync(c + cRow * ldc + cCol, acc_frag, ldc, mem_row_major);
    }
}

// Host function to launch the kernel
void matmul_int8(int8_t* d_a, int8_t* d_b, int* d_c, 
                 int M, int N, int K) {
    // One warp per output tile
    dim3 blockDim(128, 4);  // 4 warps per block
    dim3 gridDim((M + 15) / 16 / 4, (N + 15) / 16);
    
    int lda = M;  // Column-major: leading dimension is M
    int ldb = N;  // Row-major: leading dimension is N
    int ldc = N;  // Row-major output: leading dimension is N
    
    wmma_int8_kernel<<<gridDim, blockDim>>>(d_a, d_b, d_c, M, N, K, lda, ldb, ldc);
}

void ref_matrix_multiply_int8(const int8_t* a, const int8_t* b, int* c, int M, int N, int K) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            int sum = 0;
            for (int k = 0; k < K; k++) {
                sum += static_cast<int>(a[i + k * M]) * static_cast<int>(b[k * N + j]);
            }
            c[i * N + j] = sum;
        }
    }
}

void test_mm_int8()
{
    const int M = 16;
    const int N = 16;
    const int K = 16;

    // Allocate and initialize host matrices
    std::vector<int8_t> h_a(M * K);
    std::vector<int8_t> h_b(K * N);
    std::vector<int> h_c(M * N, 0);
    std::vector<int> h_c_ref(M * N, 0);

    std::mt19937 gen(0);
    std::uniform_int_distribution<int8_t> dist(-128, 127);

    for (auto& val : h_a) val = dist(gen);
    for (auto& val : h_b) val = dist(gen);

    // Allocate device matrices
    int8_t *d_a, *d_b;
    int *d_c;
    cudaMalloc(&d_a, h_a.size() * sizeof(int8_t));
    cudaMalloc(&d_b, h_b.size() * sizeof(int8_t));
    cudaMalloc(&d_c, h_c.size() * sizeof(int));

    // Copy host matrices to device
    cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(int8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(int8_t), cudaMemcpyHostToDevice);
    cudaMemset(d_c, 0, h_c.size() * sizeof(int));

    for (int i = 0; i < M; ++i)
    {
        for (int j = 0; j < K; ++j) 
        {
            printf("%d ", h_a[i * K + j]);
        }
        printf("\n");
    }
    printf("\n");
    for (int i = 0; i < K; ++i)
    {
        for (int j = 0; j < N; ++j) 
        {
            printf("%d ", h_b[i * N + j]);
        }
        printf("\n");
    }


    printf("%zu %zu\n", h_c.size(), h_c_ref.size());

    // Launch the kernel
    dim3 threads(32);
    dim3 blocks(1);
    matmul_int8(d_a, d_b, d_c, M, N, K);
    cudaDeviceSynchronize();

    // Copy result back to host
    cudaMemcpy(h_c.data(), d_c, h_c.size() * sizeof(int), cudaMemcpyDeviceToHost);

    // Compute reference result on CPU
    ref_matrix_multiply_int8(h_a.data(), h_b.data(), h_c_ref.data(), M, N, K);

    // Verify the result
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            int idx = i * N + j;
            std::cout << i << "," << j << ": " << h_c[idx] << " (GPU) vs " << h_c_ref[idx] << " (CPU)" << std::endl;
            assert(h_c[idx] == h_c_ref[idx]);
        }

    std::cout << "WMMA int8 test passed!" << std::endl;

    // Free device memory
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
}


void test_split_and_mm_int8()
{
    const int M = 4, K = 16, N = 4; 

    std::vector<float> h_A(M * K);
    std::vector<float> h_B(K * N);
    std::mt19937 gen(0);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
    for (auto& val : h_A) val = dist(gen);
    for (auto& val : h_B) val = dist(gen);

    std::vector<int8_t> h_mant_A(4 * M * K);
    std::vector<int8_t> h_mant_B(K * N * 4);

    std::vector<int> h_C(4 * M * 4 * N, 0);
    std::vector<int> h_C_ref(4 * M * 4 * N, 0);
    // Step 1: Split A and B into int8 parts
    // Allocate device matrices
    float* d_A, *d_B;
    uint8_t* d_exp_A, *d_exp_B;  
    int8_t* d_mant_A, *d_mant_B;
    int32_t* d_c;

    cudaMalloc(&d_A, h_A.size() * sizeof(float));
    cudaMalloc(&d_B, h_B.size() * sizeof(float));
    cudaMalloc(&d_exp_A, M * sizeof(uint8_t));
    cudaMalloc(&d_exp_B, N * sizeof(uint8_t));
    cudaMalloc(&d_mant_A, h_A.size() * 4 * sizeof(int8_t));
    cudaMalloc(&d_mant_B, h_B.size() * 4 * sizeof(int8_t));
    cudaMalloc(&d_c, 4 * M * 4 * N * sizeof(int32_t));

    // Copy host input to device
    cudaMemcpy(d_A, h_A.data(), h_A.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), h_B.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_exp_A, 0, M * sizeof(uint8_t));
    cudaMemset(d_exp_B, 0, N * sizeof(uint8_t));
    cudaMemset(d_mant_A, 0, h_A.size() * 4 * sizeof(int8_t));
    cudaMemset(d_mant_B, 0, h_B.size() * 4 * sizeof(int8_t));
    cudaMemset(d_c, 0, 4 * M * 4 * N * sizeof(int32_t));

    // Launch the kernel
    dim3 threads(16, 16);
    dim3 blocks_A((K + threads.x - 1) / threads.x, (M + threads.y - 1) / threads.y);
    dim3 blocks_B((N + threads.x - 1) / threads.x, (K + threads.y - 1) / threads.y);
    row_max_exp_kernel<<<blocks_A, threads>>>(d_A, d_exp_A, M, K);
    split_A_col_major_kernel<<<blocks_A, threads>>>(d_A, d_exp_A, d_mant_A, M, K);
    col_max_exp_kernel<<<blocks_B, threads>>>(d_B, d_exp_B, K, N);
    split_B_row_major_kernel<<<blocks_B, threads>>>(d_B, d_exp_B, d_mant_B, K, N);
    matmul_int8(d_mant_A, d_mant_B, d_c, 4 * M, 4 * N, K);
    
    cudaDeviceSynchronize();

    // Copy result back to host
    cudaMemcpy(h_mant_A.data(), d_mant_A, h_mant_A.size() * sizeof(int8_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_mant_B.data(), d_mant_B, h_mant_B.size() * sizeof(int8_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_C.data(), d_c, h_C.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);

    ref_matrix_multiply_int8(h_mant_A.data(), h_mant_B.data(), h_C_ref.data(), 4 * M, 4 * N, K);

    // Verify the result
    for (int i = 0; i < 4 * M; i++) {
        for (int j = 0; j < 4 * N; j++) {
            int idx = i * 4 * N + j;
            std::cout << i << "," << j << ": " << h_C[idx] << " (GPU) vs " << h_C_ref[idx] << " (CPU)" << std::endl;
        }
        std::cout << std::endl;
    }
    // Free device memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_exp_A);
    cudaFree(d_exp_B);
    cudaFree(d_mant_A);
    cudaFree(d_mant_B);
    cudaFree(d_c);
}

#define input(i, j) input[(i) * ldc + (j)]

__global__ void reduce_4x4_kernel(int32_t* input, uint32_t* output, uint8_t* exp_a, uint8_t* exp_b, int M, int N) {
    // Calculate which output element this thread is responsible for
    int out_row = blockIdx.y * blockDim.y + threadIdx.y;
    int out_col = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Check bounds for output matrix
    if (out_row >= M || out_col >= N) return;
    
    // Calculate the starting position of the 4x4 block in input matrix
    int r = out_row * 4;
    int c = out_col * 4;
    
    // Input matrix dimensions
    int ldc = N * 4; // row-major leading dimension

    int64_t v0 = input(r + 0, c + 0), 
            v1 = input(r + 0, c + 1) + input(r + 1, c + 0),
            v2 = input(r + 0, c + 2) + input(r + 1, c + 1) + input(r + 2, c + 0),
            v3 = input(r + 0, c + 3) + input(r + 1, c + 2) + input(r + 2, c + 1) + input(r + 3, c + 0),
            v4 = input(r + 1, c + 3) + input(r + 2, c + 2) + input(r + 3, c + 1),
            v5 = input(r + 2, c + 3) + input(r + 3, c + 2),
            v6 = input(r + 3, c + 3);


    uint8_t exp_sum = exp_a[r / 4] + exp_b[c / 4] - 127; // Adjust for bias

    int64_t sum = v6 + (v5 << 7) + (v4 << 14) + (v3 << 21)
                  + (v2 << 28) + (v1 << 35) + (v0 << 42);
    
    // Convert sum and exp_sum back to IEEE 754 float format (normal numbers only)
    uint32_t sign = (sum < 0) ? 0x80000000U : 0;

    uint64_t abs_sum = (sum < 0) ? -sum : sum;
    
    // Find the position of the most significant bit
    int msb_pos = 63 - __clzll(abs_sum);
    
    // Calculate the actual exponent
    // We want to normalize so that the MSB becomes the implicit leading 1 (bit position 23)
    int actual_exp = exp_sum + (msb_pos - 23) - 31; // 31 = 55 - 24
    
    // Extract 23-bit mantissa (without implicit leading 1)
    uint32_t mantissa = (abs_sum >> (msb_pos - 23)) & 0x7FFFFF;
    
    // Combine sign, exponent, and mantissa
    uint32_t result = sign | ((uint32_t)actual_exp << 23) | mantissa;
    
    // Store the result
    int out_idx = out_row * N + out_col;
    output[out_idx] = result;
}

void ref_matrix_multiply_fp(const float* a, const float* b, float* c, int M, int N, int K) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0;
            for (int k = 0; k < K; k++) {
                sum += a[i + k * M] * b[k * N + j];
            }
            c[i * N + j] = sum;
        }
    }
}



void test_whole_process()
{
    const int M = 256, K = 1024, N = 256; 
    // const int M = 256, K = 1024, N = 256;

    std::vector<float> h_A(M * K);
    std::vector<float> h_B(K * N);
    std::vector<float> h_ref(M * N);
    std::mt19937 gen(0);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& val : h_A) val = dist(gen);
    for (auto& val : h_B) val = dist(gen);

    std::vector<int8_t> h_mant_A(4 * M * K);
    std::vector<int8_t> h_mant_B(K * N * 4);

    std::vector<int> h_C(4 * M * 4 * N, 0);
    std::vector<int> h_C_ref(4 * M * 4 * N, 0);

    std::vector<uint32_t> h_output(M * N, 0);
    // Step 1: Split A and B into int8 parts
    // Allocate device matrices
    float* d_A, *d_B;
    uint8_t* d_exp_A, *d_exp_B;  
    int8_t* d_mant_A, *d_mant_B;
    int32_t* d_c;
    uint32_t* d_output;
    

    cudaMalloc(&d_A, h_A.size() * sizeof(float));
    cudaMalloc(&d_B, h_B.size() * sizeof(float));
    cudaMalloc(&d_exp_A, M * sizeof(uint8_t));
    cudaMalloc(&d_exp_B, N * sizeof(uint8_t));
    cudaMalloc(&d_mant_A, h_A.size() * 4 * sizeof(int8_t));
    cudaMalloc(&d_mant_B, h_B.size() * 4 * sizeof(int8_t));
    cudaMalloc(&d_c, 4 * M * 4 * N * sizeof(int32_t));
    cudaMalloc(&d_output, M * N * sizeof(uint32_t));

    // Copy host input to device
    cudaMemcpy(d_A, h_A.data(), h_A.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), h_B.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_exp_A, 0, M * sizeof(uint8_t));
    cudaMemset(d_exp_B, 0, N * sizeof(uint8_t));
    cudaMemset(d_mant_A, 0, h_A.size() * 4 * sizeof(int8_t));
    cudaMemset(d_mant_B, 0, h_B.size() * 4 * sizeof(int8_t));
    cudaMemset(d_c, 0, 4 * M * 4 * N * sizeof(int32_t));
    cudaMemset(d_output, 0, M * N * sizeof(uint32_t));

    // Launch the kernel
    dim3 threads(16, 16);
    dim3 blocks_A((K + threads.x - 1) / threads.x, (M + threads.y - 1) / threads.y);
    dim3 blocks_B((N + threads.x - 1) / threads.x, (K + threads.y - 1) / threads.y);
    row_max_exp_kernel<<<blocks_A, threads>>>(d_A, d_exp_A, M, K);
    split_A_col_major_kernel<<<blocks_A, threads>>>(d_A, d_exp_A, d_mant_A, M, K);
    col_max_exp_kernel<<<blocks_B, threads>>>(d_B, d_exp_B, K, N);
    split_B_row_major_kernel<<<blocks_B, threads>>>(d_B, d_exp_B, d_mant_B, K, N);
    
    matmul_int8(d_mant_A, d_mant_B, d_c, 4 * M, 4 * N, K);

    // Reduce 4x4 blocks back to M x N and convert to float
    dim3 reduce_threads(16, 16);
    dim3 reduce_blocks((N + reduce_threads.x - 1) / reduce_threads.x, 
                    (M + reduce_threads.y - 1) / reduce_threads.y);
    reduce_4x4_kernel<<<reduce_blocks, reduce_threads>>>(
        d_c,           // Input: 4M x 4N int32 matrix
        d_output,      // Output: M x N uint32 matrix (float bits)
        d_exp_A,       // Device array of row exponents from A [M]
        d_exp_B,       // Device array of column exponents from B [N]
        M, N           // Output dimensions
    );
    cudaDeviceSynchronize();

    // Copy result back to host
    cudaMemcpy(h_mant_A.data(), d_mant_A, h_mant_A.size() * sizeof(int8_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_mant_B.data(), d_mant_B, h_mant_B.size() * sizeof(int8_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_C.data(), d_c, h_C.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_output.data(), d_output, h_output.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost);

    // ref_matrix_multiply_fp(h_A.data(), h_B.data(), h_ref.data(), M, N, K);
    // std::ofstream ofs("results.txt");
    // ofs << "i,j,ref_db_bits,output_bits\n";
    // for (int i = 0; i < M; ++i) {
    //     for (int j = 0; j < N; ++j) {
    //         uint32_t bits = *reinterpret_cast<uint32_t*>(&h_ref[i * N + j]);
    //         float abs_err = fabsf(h_ref[i * N + j] - *reinterpret_cast<float*>(&h_output[i * N + j]));
    //         ofs << i << "," << j << ": " << std::bitset<32>(bits) << " vs " << std::bitset<32>(h_output[i * N + j]) << " " << abs_err << std::endl;
    //     }
    //     ofs << std::endl;
    // }
    // ofs.close();
    
    

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_exp_A);
    cudaFree(d_exp_B);
    cudaFree(d_mant_A);
    cudaFree(d_mant_B);
    cudaFree(d_c);
}

int main() {
    // test_split_A();
    // test_split_B();
    // test_split_and_mm_int8();
    test_whole_process();
    // test_mm_int8();
    return 0;
}