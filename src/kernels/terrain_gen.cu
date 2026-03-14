#include "mc_math.cuh"
#include "common/types.h"
#include <cstdio>

// Axis Constants for readability
constexpr int AXIS_X = 0;
constexpr int AXIS_Y = 1;
constexpr int AXIS_Z = 2;

// The Expansion Kernel
__global__ void k_expand_axis(
    const float* d_input,
    float* d_output,
    int inNx, int inNy, int inNz,    // Input Dimensions
    int outNx, int outNy, int outNz, // Output Dimensions
    int axis,                        // 0=X, 1=Y, 2=Z
    int step,
    int seedOffset
) {
    // 1. Calculate Output Thread ID
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    int oz = blockIdx.z * blockDim.z + threadIdx.z;

    if (ox >= outNx || oy >= outNy || oz >= outNz) return;

    // 2. Identify Input Coordinates based on Axis

    int ix, iy, iz;
    int prev_idx, curr_idx, next_idx;
    bool is_odd_index = false;
    int primary_coord = 0;

    if (axis == AXIS_X) {
        primary_coord = ox;
        ix = ox / 2 + 1;
        iy = oy;
        iz = oz;
        is_odd_index = (ox % 2 != 0);
    } else if (axis == AXIS_Y) {
        primary_coord = oy;
        ix = ox;
        iy = oy / 2 + 1;
        iz = oz;
        is_odd_index = (oy % 2 != 0);
    } else { // AXIS_Z
        primary_coord = oz;
        ix = ox;
        iy = oy;
        iz = oz / 2 + 1;
        is_odd_index = (oz % 2 != 0);
    }

    // 3. Fetch Input Neighbors

    auto getInIdx = [&](int x, int y, int z) { return x + y * inNx + z * inNx * inNy; };

    float val_curr = d_input[getInIdx(ix, iy, iz)];

    // Calculate offsets for neighbors along the active axis
    int offX = (axis == AXIS_X) ? 1 : 0;
    int offY = (axis == AXIS_Y) ? 1 : 0;
    int offZ = (axis == AXIS_Z) ? 1 : 0;

    float val_prev = d_input[getInIdx(ix - offX, iy - offY, iz - offZ)];
    float val_next = d_input[getInIdx(ix + offX, iy + offY, iz + offZ)];

    // 4. Compute Noise
    unsigned int unique_seed = seedOffset + primary_coord + ox + oy * outNx + oz * outNx * outNy;

    float noise = gpu_random_normal(unique_seed);
    float term_noise = 0.02f * noise / (float)(1 + step);

    float odd_val = -0.25f * (val_prev - val_next) + term_noise;
    float even_val = val_curr;

    even_val -= 0.5f * odd_val;
    odd_val += even_val;

    // 5. Write Output
    int outIdx = ox + oy * outNx + oz * outNx * outNy;
    d_output[outIdx] = is_odd_index ? odd_val : even_val;
}

// Host Wrapper
void launch_expand_axis(float* d_in, float* d_out,
                        int inNx, int inNy, int inNz,
                        int outNx, int outNy, int outNz,
                        int axis, int step, int seed)
{
    dim3 block(8, 8, 8);
    dim3 grid((outNx + 7) / 8, (outNy + 7) / 8, (outNz + 7) / 8);

    k_expand_axis<<<grid, block>>>(d_in, d_out, inNx, inNy, inNz, outNx, outNy, outNz, axis, step, seed);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "Kernel Launch Error (Axis %d): %s\n", axis, cudaGetErrorString(err));
        exit(1);
    }
}