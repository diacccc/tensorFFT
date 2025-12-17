# SPDX-FileCopyrightText: Copyright (c) 1993-2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

CUDA_TOOLKIT := $(shell dirname $$(command -v nvcc))/..
INC          := -I$(CUDA_TOOLKIT)/include -I./
LIBS         := -L$(CUDA_TOOLKIT)/lib64 -lcufft -lcublas -lcusparse -lcublasLt
FLAGS        := -O3 -std=c++17 -arch=sm_87

all: dft8 tc_benchmark cublaslt_benchmark

dft8: dft8_32x16.cu
	nvcc -x cu $(FLAGS) $(INC) dft8_32x16.cu -o dft8 $(LIBS)

tc_benchmark: tc_i8gemm.cu
	nvcc -x cu $(FLAGS) $(INC) -DUSE_INT8 tc_i8gemm.cu -o tc_benchmark $(LIBS)

run: dft8
	./dft8

run_tc: tc_benchmark
	./tc_benchmark

run_cublaslt: cublaslt_benchmark
	./cublaslt_benchmark

clean:
	rm -f dft8 tc_benchmark cublaslt_benchmark