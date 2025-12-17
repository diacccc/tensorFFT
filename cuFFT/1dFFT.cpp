/*
 * SPDX-FileCopyrightText: Copyright (c) 2020 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */


#include <complex>
#include <iostream>
#include <vector>
#include <chrono>

#include <unistd.h>
#include <cstring>
#include <iomanip>


#include <cufft.h>
#include <cufftXt.h>
#include "cufft_utils.h"

using scalar_type = float; 
using data_type = std::complex<scalar_type>;

double calculate_gflops(int fft_size, int batch_size, double time_ms) {
    // Number of floating point operations for a 1D FFT is approximately 6*N*log2(N)
    double n_operations = 6.0 * fft_size * std::log2(fft_size) * batch_size;
    double gflops = (n_operations / (time_ms / 1000.0)) / 1e9; // Convert to GFLOPS
    return gflops;
}

void benchmark_cufft_exec(cufftHandle plan, cufftComplex* d_data, 
                        int fft_size, int batch_size, int iterations,
                        int warmup, cudaStream_t stream) {
    for (int i = 0; i < warmup; ++i) {
        CUFFT_CALL(cufftExecC2C(plan, d_data, d_data, CUFFT_FORWARD));
    }

    CUDA_RT_CALL(cudaStreamSynchronize(stream));

    double min_time = std::numeric_limits<double>::max();
    double max_time = 0.0;
    double total_time = 0.0;
    for (int i = 0; i < iterations; ++i) {
        auto start = std::chrono::high_resolution_clock::now();

        CUFFT_CALL(cufftXtExec(plan, d_data, d_data, CUFFT_FORWARD));
        // CUFFT_CALL(cufftExecC2C(plan, d_data, d_data, CUFFT_FORWARD));
        CUDA_RT_CALL(cudaStreamSynchronize(stream));

        auto end = std::chrono::high_resolution_clock::now();
        double time_ms = std::chrono::duration<double, std::milli>(end - start).count();
        min_time = std::min(min_time, time_ms);
        max_time = std::max(max_time, time_ms);
        total_time += time_ms;
    }

    double avg_time = total_time / iterations;
    double gflops = calculate_gflops(fft_size, batch_size, avg_time);
    std::cout << "FFT Size: " << fft_size 
              << ", Batch Size: " << batch_size 
              << ", Iterations: " << iterations << std::endl;
    std::cout << std::fixed << std::setprecision(3)
              << "Min Time: " << min_time << " ms, "
              << "Max Time: " << max_time << " ms, "
              << "Avg Time: " << avg_time << " ms, "
              << "GFLOPS: " << gflops << std::endl;
                
}



int main(int argc, char *argv[]) {
    int fft_size = 65536; 
    int batch_size = 1024;
    int iterations = 1000;
    int warmup = 10;
    int opt_c = 0; 

    while (-1 != (opt_c = getopt(argc, argv, "n:b:i:w:h"))) {
        switch (opt_c) {
            case 'n':
                fft_size = atoi(optarg);
                break;
            case 'b':
                batch_size = atoi(optarg);
                break;
            case 'i':
                iterations = atoi(optarg);
                break;
            case 'w':
                warmup = atoi(optarg);
                break;
            case 'h':
                std::cout << "Usage: " << argv[0] << " [-n fft_size] [-b batch_size] [-i iterations] [-w warmup]" << std::endl;
                return EXIT_SUCCESS;
            case '?':
                std::cerr << "Unknown option " << static_cast<char>(optopt) << std::endl;
                return EXIT_FAILURE;
            default:
                break;  
        }
    }
    cufftHandle plan_regular, plan_xt; 
    cudaStream_t stream = NULL; 

    int element_count = fft_size * batch_size;
    size_t data_size = sizeof(data_type) * element_count;

    std::vector<data_type> h_data(element_count);
    for (int i = 0; i < element_count; ++i) {
        h_data[i] = data_type(static_cast<scalar_type>(i % 256), static_cast<scalar_type>((i * 2) % 256));
    }

    cufftComplex *d_data = nullptr; 
    CUDA_RT_CALL(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_RT_CALL(cudaMalloc((void**)&d_data, data_size));
    CUDA_RT_CALL(cudaMemcpyAsync(d_data, h_data.data(), data_size, cudaMemcpyHostToDevice, stream));
    CUFFT_CALL(cufftPlan1d(&plan_regular, fft_size, CUFFT_C2C, batch_size));
    CUFFT_CALL(cufftSetStream(plan_regular, stream));
    

    CUDA_RT_CALL(cudaStreamSynchronize(stream));

    benchmark_cufft_exec(plan_regular, d_data, fft_size, batch_size, iterations, warmup, stream);


    CUFFT_CALL(cufftDestroy(plan_regular));

    CUDA_RT_CALL(cudaFree(d_data));
    CUDA_RT_CALL(cudaStreamDestroy(stream));

    return EXIT_SUCCESS;
}