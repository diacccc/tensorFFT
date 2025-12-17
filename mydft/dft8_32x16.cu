#include <iostream>
#include <vector>
#include <random>
#include <cassert>
#include <bitset>
#include <fstream>
#include <cstring>
#include <complex>
#include <cstdlib>
#include <iomanip>


#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cufft.h>
#include <cufftXt.h>


using namespace nvcuda::wmma;
using namespace nvcuda::wmma::experimental;

// complex dimension: 8x8x2
// float dimension: 16x16x2
// int8 dimension: 64x16x8 (4 splits)

/*

W0r -W0i  | W0r -W0i  | W0r -W0i   | W0r -W0i   | W0r -W0i   | W0r -W0i   | W0r -W0i   | W0r -W0i              x0r x8r
W0i  W0r  | W0i  W0r  | W0i  W0r   | W0i  W0r   | W0i  W0r   | W0i  W0r   | W0i  W0r   | W0i  W0r              x0i x8i
W0r -W0i  | W1r -W1i  | W2r -W2i   | W3r -W3i   | W4r -W4i   | W5r -W5i   | W6r -W6i   | W7r -W7i              x1r x9r
W0i  W0r  | W1i  W1r  | W2i  W2r   | W3i  W3r   | W4i  W4r   | W5i  W5r   | W6i  W6r   | W7i  W7r              x1i x9i
W0r -W0i  | W2r -W2i  | W4r -W4i   | W6r -W6i   | W8r -W8i   | W9r -W9i   | W10r -W10i | W11r -W11i            x2r x10r
W0i  W0r  | W2i  W2r  | W4i  W4r   | W6i  W6r   | W8i  W8r   | W9i  W9r   | W10i  W10r | W11i  W11r            x2i x10i
W0r -W0i  | W3r -W3i  | W6r -W6i   | W9r -W9i   | W12r -W12i | W15r -W15i | W18r -W18i | W21r -W21i            x3r x11r
W0i  W0r  | W3i  W3r  | W6i  W6r   | W9i  W9r   | W12i  W12r | W15i  W15r | W18i  W18r | W21i  W21r            x3i x11i
W0r -W0i  | W4r -W4i  | W8r -W8i   | W12r -W12i | W16r -W16i | W20r -W20i | W24r -W24i | W28r -W28i            x4r x12r
W0i  W0r  | W4i  W4r  | W8i  W8r   | W12i  W12r | W16i  W16r | W20i  W20r | W24i  W24r | W28i  W28r            x4i x12i
W0r -W0i  | W5r -W5i  | W10r -W10i | W15r -W15i | W20r -W20i | W25r -W25i | W30r -W30i | W35r -W35i            x5r x13r
W0i  W0r  | W5i  W5r  | W10i  W10r | W15i  W15r | W20i  W20r | W25i  W25r | W30i  W30r | W35i  W35r            x5i x13i
W0r -W0i  | W6r -W6i  | W12r -W12i | W18r -W18i | W24r -W24i | W30r -W30i | W36r -W36i | W42r -W42i            x6r x14r
W0i  W0r  | W6i  W6r  | W12i  W12r | W18i  W18r | W24i  W24r | W30i  W30r | W36i  W36r | W42i  W42r            x6i x14i
W0r -W0i  | W7r -W7i  | W14r -W14i | W21r -W21i | W28r -W28i | W35r -W35i | W42r -W42i | W49r -W49i            x7r x15r
W0i  W0r  | W7i  W7r  | W14i  W14r | W21i  W21r | W28i  W28r | W35i  W35r | W42i  W42r | W49i  W49r            x7i x15i

*/

const float SQRT2_INV = 0.7071067811865475f; // 1/sqrt(2)
std::complex<float> twiddle8[8] = {
    std::complex<float>(1.0f, 0.0f),
    std::complex<float>(SQRT2_INV, -SQRT2_INV),
    std::complex<float>(0.0f, -1.0f),
    std::complex<float>(-SQRT2_INV, -SQRT2_INV),
    std::complex<float>(-1.0f, 0.0f),
    std::complex<float>(-SQRT2_INV, SQRT2_INV),
    std::complex<float>(0.0f, 1.0f),
    std::complex<float>(SQRT2_INV, SQRT2_INV)
};


// const int8_t W[32 * 16] = {
//    64,   0,  64,   0,  64,   0,  64,   0,  64,   0,  64,   0,  64,   0,  64,   0,
//     0,  64,   0,  64,   0,  64,   0,  64,   0,  64,   0,  64,   0,  64,   0,  64,
//    64,   0,   0,   0,   0,  64,   0,   0, -64,   0,   0,   0,   0, -64,   0,   0,
//     0,   0,  45,  45,   0,   0, -45,  45,   0,   0, -45, -45,   0,   0,  45, -45,
//     0,   0,  32,  32,   0,   0, -32,  32,   0,   0, -32, -32,   0,   0,  32, -32,
//     0,   0,  79,  79,   0,   0, -79,  79,   0,   0, -79, -79,   0,   0,  79, -79,
//     0,   0,  24,  24,   0,   0, -24,  24,   0,   0, -24, -24,   0,   0,  24, -24,
//     0,  64,   0,   0, -64,   0,   0,   0,   0, -64,   0,   0,  64,   0,   0,   0,
//     0,   0, -45,  45,   0,   0, -45, -45,   0,   0,  45, -45,   0,   0,  45,  45,
//     0,   0, -32,  32,   0,   0, -32, -32,   0,   0,  32, -32,   0,   0,  32,  32,
//     0,   0, -79,  79,   0,   0, -79, -79,   0,   0,  79, -79,   0,   0,  79,  79,
//     0,   0, -24,  24,   0,   0, -24, -24,   0,   0,  24, -24,   0,   0,  24,  24,
//    64,   0,   0,  64, -64,   0,   0, -64,  64,   0,   0,  64, -64,   0,   0, -64,
//     0,  64, -64,   0,   0, -64,  64,   0,   0,  64, -64,   0,   0, -64,  64,   0,
//    64,   0,   0,   0,   0, -64,   0,   0, -64,   0,   0,   0,   0,  64,   0,   0,
//     0,   0, -45,  45,   0,   0,  45,  45,   0,   0,  45, -45,   0,   0, -45, -45,
//     0,   0, -32,  32,   0,   0,  32,  32,   0,   0,  32, -32,   0,   0, -32, -32,
//     0,   0, -79,  79,   0,   0,  79,  79,   0,   0,  79, -79,   0,   0, -79, -79,
//     0,   0, -24,  24,   0,   0,  24,  24,   0,   0,  24, -24,   0,   0, -24, -24,
//     0,  64,   0,   0,  64,   0,   0,   0,   0, -64,   0,   0, -64,   0,   0,   0,
//     0,   0, -45, -45,   0,   0, -45,  45,   0,   0,  45,  45,   0,   0,  45, -45,
//     0,   0, -32, -32,   0,   0, -32,  32,   0,   0,  32,  32,   0,   0,  32, -32,
//     0,   0, -79, -79,   0,   0, -79,  79,   0,   0,  79,  79,   0,   0,  79, -79,
//     0,   0, -24, -24,   0,   0, -24,  24,   0,   0,  24,  24,   0,   0,  24, -24,

//    64,   0, -64,   0,  64,   0, -64,   0,  64,   0, -64,   0,  64,   0, -64,   0,
//     0,  64,   0, -64,   0,  64,   0, -64,   0,  64,   0, -64,   0,  64,   0, -64,
//    64,   0,   0, -64, -64,   0,   0,  64,  64,   0,   0, -64, -64,   0,   0,  64,
//     0,  64,  64,   0,   0, -64, -64,   0,   0,  64,  64,   0,   0, -64, -64,   0,
    
//     0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
//     0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
//     0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
//     0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
// };

const int8_t W[64 * 16] = {
   64,   0,  64,   0,  64,   0,  64,   0,  64,   0,  64,   0,  64,   0,  64,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,  64,   0,  64,   0,  64,   0,  64,   0,  64,   0,  64,   0,  64,   0,  64,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    64,   0,  45,  45,   0,  64, -45,  45, -64,   0, -45, -45,   0, -64,  45, -45,
    0,   0,  32,  32,   0,   0, -32,  32,   0,   0, -32, -32,   0,   0,  32, -32,
    0,   0,  79,  79,   0,   0, -79,  79,   0,   0, -79, -79,   0,   0,  79, -79,
    0,   0,  24,  24,   0,   0, -24,  24,   0,   0, -24, -24,   0,   0,  24, -24,
    0,  64, -45,  45, -64,   0, -45, -45,   0, -64,  45, -45,  64,   0,  45,  45,
    0,   0, -32,  32,   0,   0, -32, -32,   0,   0,  32, -32,   0,   0,  32,  32,
    0,   0, -79,  79,   0,   0, -79, -79,   0,   0,  79, -79,   0,   0,  79,  79,
    0,   0, -24,  24,   0,   0, -24, -24,   0,   0,  24, -24,   0,   0,  24,  24,
    64,   0,   0,  64, -64,   0,   0, -64,  64,   0,   0,  64, -64,   0,   0, -64,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,  64, -64,   0,   0, -64,  64,   0,   0,  64, -64,   0,   0, -64,  64,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    64,   0, -45,  45,   0, -64,  45,  45, -64,   0,  45, -45,   0,  64, -45, -45,
    0,   0, -32,  32,   0,   0,  32,  32,   0,   0,  32, -32,   0,   0, -32, -32,
    0,   0, -79,  79,   0,   0,  79,  79,   0,   0,  79, -79,   0,   0, -79, -79,
    0,   0, -24,  24,   0,   0,  24,  24,   0,   0,  24, -24,   0,   0, -24, -24,
    0,  64, -45, -45,  64,   0, -45,  45,   0, -64,  45,  45, -64,   0,  45, -45,
    0,   0, -32, -32,   0,   0, -32,  32,   0,   0,  32,  32,   0,   0,  32, -32,
    0,   0, -79, -79,   0,   0, -79,  79,   0,   0,  79,  79,   0,   0,  79, -79,
    0,   0, -24, -24,   0,   0, -24,  24,   0,   0,  24,  24,   0,   0,  24, -24,
    64,   0, -64,   0,  64,   0, -64,   0,  64,   0, -64,   0,  64,   0, -64,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,  64,   0, -64,   0,  64,   0, -64,   0,  64,   0, -64,   0,  64,   0, -64,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    64,   0, -45, -45,   0,  64,  45, -45, -64,   0,  45,  45,   0, -64, -45,  45,
    0,   0, -32, -32,   0,   0,  32, -32,   0,   0,  32,  32,   0,   0, -32,  32,
    0,   0, -79, -79,   0,   0,  79, -79,   0,   0,  79,  79,   0,   0, -79,  79,
    0,   0, -24, -24,   0,   0,  24, -24,   0,   0,  24,  24,   0,   0, -24,  24,
    0,  64,  45, -45, -64,   0,  45,  45,   0, -64, -45,  45,  64,   0, -45, -45,
    0,   0,  32, -32,   0,   0,  32,  32,   0,   0, -32,  32,   0,   0, -32, -32,
    0,   0,  79, -79,   0,   0,  79,  79,   0,   0, -79,  79,   0,   0, -79, -79,
    0,   0,  24, -24,   0,   0,  24,  24,   0,   0, -24,  24,   0,   0, -24, -24,
    64,   0,   0, -64, -64,   0,   0,  64,  64,   0,   0, -64, -64,   0,   0,  64,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,  64,  64,   0,   0, -64, -64,   0,   0,  64,  64,   0,   0, -64, -64,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
    64,   0,  45, -45,   0, -64, -45, -45, -64,   0, -45,  45,   0,  64,  45,  45,
    0,   0,  32, -32,   0,   0, -32, -32,   0,   0, -32,  32,   0,   0,  32,  32,
    0,   0,  79, -79,   0,   0, -79, -79,   0,   0, -79,  79,   0,   0,  79,  79,
    0,   0,  24, -24,   0,   0, -24, -24,   0,   0, -24,  24,   0,   0,  24,  24,
    0,  64,  45,  45,  64,   0,  45, -45,   0, -64, -45, -45, -64,   0, -45,  45,
    0,   0,  32,  32,   0,   0,  32, -32,   0,   0, -32, -32,   0,   0, -32,  32,
    0,   0,  79,  79,   0,   0,  79, -79,   0,   0, -79, -79,   0,   0, -79,  79,
    0,   0,  24,  24,   0,   0,  24, -24,   0,   0, -24, -24,   0,   0, -24,  24,
};


/*
x0r x8r                 x0r0 x0r1 x0r2 x0r3 x8r0  x8r1  x8r2  x8r3
x0i x8i                 x0i0 x0i1 x0i2 x0i3 x8i0  x8i1  x8i2  x8i3
x1r x9r                 x1r0 x1r1 x1r2 x1r3 x9r0  x9r1  x9r2  x9r3
x1i x9i                 x1i0 x1i1 x1i2 x1i3 x9i0  x9i1  x9i2  x9i3
x2r x10r                x2r0 x2r1 x2r2 x2r3 x10r0 x10r1 x10r2 x10r3
x2i x10i                x2i0 x2i1 x2i2 x2i3 x10i0 x10i1 x10i2 x10i3
x3r x11r                x3r0 x3r1 x3r2 x3r3 x11r0 x11r1 x11r2 x11r3
x3i x11i                x3i0 x3i1 x3i2 x3i3 x11i0 x11i1 x11i2 x11i3
x4r x12r                x4r0 x4r1 x4r2 x4r3 x12r0 x12r1 x12r2 x12r3
x4i x12i                x4i0 x4i1 x4i2 x4i3 x12i0 x12i1 x12i2 x12i3
x5r x13r                x5r0 x5r1 x5r2 x5r3 x13r0 x13r1 x13r2 x13r3
x5i x13i                x5i0 x5i1 x5i2 x5i3 x13i0 x13i1 x13i2 x13i3
x6r x14r                x6r0 x6r1 x6r2 x6r3 x14r0 x14r1 x14r2 x14r3
x6i x14i                x6i0 x6i1 x6i2 x6i3 x14i0 x14i1 x14i2 x14i3
x7r x15r                x7r0 x7r1 x7r2 x7r3 x15r0 x15r1 x15r2 x15r3
x7i x15i                x7i0 x7i1 x7i2 x7i3 x15i0 x15i1 x15i2 x15i3
*/

__global__ void split_X_col_major_kernel(
    const int16_t* __restrict__ input,
    int8_t* __restrict__ output,
    int M, int N, int s
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;
    int16_t val = input[col * M + row];
    uint16_t uval = val > 0 ? static_cast<uint16_t>(val) : static_cast<uint16_t>(-val);

    size_t base_output_idx = col * s * M + row;
    for (int i = 0; i < s; ++i) {
        int shift_bits = 8 - i * 7;
        if (shift_bits >= 0)
            output[base_output_idx + i * M] = val > 0 ? (uval >> shift_bits) & 0x7F : ((uval >> shift_bits) & 0x7F) * -1;
        else
            output[base_output_idx + i * M] = val > 0 ? (uval << (-shift_bits)) & 0x7F : ((uval << (-shift_bits)) & 0x7F) * -1;
    }
}

std::vector<std::complex<float>> naive_DFT8(const std::vector<std::complex<float>>& x, int k) {
    std::vector<std::complex<float>> X(k);
    for (int n = 0; n < k; ++n) {
        std::complex<float> sum(0.0f, 0.0f);
        for (int m = 0; m < k; ++m) {
            std::complex<float> W = twiddle8[(n * m) % 8];
            sum += x[m] * W;
        }
        X[n] = sum;
    }
    return X;
}

#define input(i, j) input[(i) + (j) * ldc]
__global__ void reduce_4x4_kernel(int32_t* input, uint32_t* output, int M, int N) {
    // Calculate which output element this thread is responsible for
    int out_row = blockIdx.y * blockDim.y + threadIdx.y;
    int out_col = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Check bounds for output matrix
    if (out_row >= M || out_col >= N) return;
    
    // Calculate the starting position of the 4x4 block in input matrix
    int r = out_row * 4;
    int c = out_col * 4;
    
    // Input matrix dimensions
    int ldc = M * 4; // col-major leading dimension

    int64_t v0 = input(r + 0, c + 0), 
            v1 = input(r + 0, c + 1) + input(r + 1, c + 0),
            v2 = input(r + 0, c + 2) + input(r + 1, c + 1) + input(r + 2, c + 0),
            v3 = input(r + 0, c + 3) + input(r + 1, c + 2) + input(r + 2, c + 1) + input(r + 3, c + 0),
            v4 = input(r + 1, c + 3) + input(r + 2, c + 2) + input(r + 3, c + 1),
            v5 = input(r + 2, c + 3) + input(r + 3, c + 2),
            v6 = input(r + 3, c + 3);


    uint8_t exp_sum = 127+14;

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
    int out_idx = out_col * M + out_row;
    output[out_idx] = result;
}

// Converts float to an ordered integer representation
inline int32_t floatToOrderedInt(float f) {
    int32_t i;
    std::memcpy(&i, &f, sizeof(float));

    // Handle negative floats: flip all bits to preserve ordering
    if (i < 0)
        i = 0x80000000 - i;

    return i;
}

// Compute ULP distance between two floats
inline int ulpError(float a, float b) {
    int32_t ia = floatToOrderedInt(a);
    int32_t ib = floatToOrderedInt(b);
    return std::abs(ia - ib);
}

void check_log(
    std::vector<uint32_t>& output,
    std::vector<std::complex<float>>& reference, int N,
    std::ofstream& ofs
) {
    ofs << "Output_bits,Reference_bits,Output_float,Reference_float,Abs_Error,ULP_Error" << std::endl;
    for (int i = 0; i < N; ++i) {
        if (i % 8 == 0) {
            ofs << "---- DFT Index " << i / 8 << " ----" << std::endl;
        }
        float real_val = *reinterpret_cast<float*>(&output[2 * i]);
        float imag_val = *reinterpret_cast<float*>(&output[2 * i + 1]);
        float real_ref = reference[i].real();
        float imag_ref = reference[i].imag();
        ofs << std::bitset<32>(output[2 * i]) << "," 
            << std::bitset<32>(*reinterpret_cast<int32_t*>(&real_ref)) << ","
            << real_val << "," 
            << real_ref << ","
            << fabs(real_val - real_ref) << ","
            << ulpError(real_val, real_ref) << std::endl;
        ofs << std::bitset<32>(output[2 * i + 1]) << ","
            << std::bitset<32>(*reinterpret_cast<int32_t*>(&imag_ref)) << ","
            << imag_val << ","
            << imag_ref << ","
            << fabs(imag_val - imag_ref) << ","
            << ulpError(imag_val, imag_ref) << std::endl;
        
    }
    ofs.close();
}

void run_test() {
    using mt = int8_t; 
    using rt = int32_t;
    using st = int32_t; 
    
    // int dimension
    const int K = 16; 
    const int N = 131072; 
    const int s = 4; 

    std::vector<int16_t> h_X(K * N);
    std::mt19937 rng(13);
    std::uniform_int_distribution<int16_t> dist(-32767, 32767);
    for (auto& val : h_X) {
        val = dist(rng);
    }

    int16_t* d_X;
    int8_t* d_X_splitted;
    int8_t* d_W;

    cudaMalloc(&d_X, h_X.size() * sizeof(int16_t));
    cudaMalloc(&d_X_splitted, K * N * s * sizeof(int8_t));
    cudaMalloc(&d_W, 64 * 16 * sizeof(int8_t));
    cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(int16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_W, W, 64 * 16 * sizeof(int8_t), cudaMemcpyHostToDevice);
    cudaMemset(d_X_splitted, 0, K * N * s * sizeof(int8_t));

    dim3 threads(32, 32);
    dim3 blocks((N + threads.x - 1) / threads.x, (K + threads.y - 1) / threads.y);
    split_X_col_major_kernel<<<blocks, threads>>>(d_X, d_X_splitted, K, N, s);
    cublasHandle_t h; 
    cublasCreate(&h);

    

    st alpha = 1;
    st beta = 0; 
    int m = 64, n = N * s, k = 16;
    int32_t* O;
    cudaMalloc(&O, m * n * sizeof(int32_t));
    cudaMemset(O, 0, m * n * sizeof(int32_t));
    cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N,
                 m, n, k,
                 &alpha, d_W, CUDA_R_8I, k,
                 d_X_splitted, CUDA_R_8I, k,
                 &beta, O, CUDA_R_32I, m,
                 CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
    
    uint32_t* O_reduced;
    cudaMalloc(&O_reduced, (m / 4) * (n / 4) * sizeof(uint32_t));
    cudaMemset(O_reduced, 0, (m / 4) * (n / 4) * sizeof(uint32_t));
    threads = dim3(32, 32);
    blocks = dim3((n / 4 + threads.x - 1) / threads.x, (m / 4 + threads.y - 1) / threads.y);
    reduce_4x4_kernel<<<blocks, threads>>>(O, O_reduced, m / 4, n / 4);

    cudaDeviceSynchronize();

    std::vector<uint32_t> h_O_reduced((m / 4) * (n / 4));
    cudaMemcpy(h_O_reduced.data(), O_reduced, (m / 4) * (n / 4) * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaFree(d_X);
    cudaFree(d_X_splitted);
    cudaFree(d_W);
    cudaFree(O);
    cudaFree(O_reduced);
    cublasDestroy(h);

    
    std::vector<std::complex<float>> h_X_complex(N * 8);

    for (int i = 0; i < N * 8; ++i) {
        h_X_complex[i] = std::complex<float>(static_cast<float>(h_X[i * 2]), static_cast<float>(h_X[i * 2 + 1]));
    }

    // std::vector<std::complex<float>> h_X_dft = naive_DFT8(
    //     std::vector<std::complex<float>>(h_X_complex.begin(), h_X_complex.begin() + 8), 8);
    
    // std::ofstream ofs_naive("dft8_32x16_naive_log.csv");
    // check_log(h_O_reduced, h_X_dft, 8, ofs_naive);


    cufftComplex *d_data;
    cufftHandle plan;
    cudaMalloc((void**)&d_data, sizeof(cufftComplex) * N * 8);
    cudaMemcpy(d_data, h_X_complex.data(), sizeof(cufftComplex) * N * 8, cudaMemcpyHostToDevice);
    cufftPlan1d(&plan, 8, CUFFT_C2C, N);
    cufftExecC2C(plan, d_data, d_data, CUFFT_FORWARD);
    std::vector<std::complex<float>> h_X_cufft(N * 8);
    cudaMemcpy(h_X_cufft.data(), d_data, sizeof(cufftComplex) * N * 8, cudaMemcpyDeviceToHost);
    cudaFree(d_data);
    cufftDestroy(plan);

    // std::ofstream ofs_cufft("dft8_32x16_cufft_log.csv");
    // check_log(h_O_reduced, h_X_cufft, N * 8, ofs_cufft);


}



int main() {
    // print_matrix_int8(twiddle_generator(8), 64, 16);
    run_test();
    return 0;
}
