#include "grid_host.h"
#include <cmath>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include <iostream>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

Grid3D<float> generate_terrain_cpu(int extra_expansions) {
    srand(static_cast<unsigned int>(time(nullptr)));

    // Start with a coarse grid
    Grid3D<float> terrain(16, 6, 16);

    // Fill initial values
    for (int z = 0; z < terrain.sizeZ(); ++z)
        for (int y = 0; y < terrain.sizeY(); ++y)
            for (int x = 0; x < terrain.sizeX(); ++x) {
                // Simple ground plane at y=3 with noise
                terrain(x, y, z) = 0.2f + static_cast<float>(y - 3) + 0.08f * random_normal(x + y * 500 + z * 10000);
            }

    // Default procedural noise steps
    std::vector<int> steps = {0, 1, 5, 10, 20};

    // Add extra expansion steps if requested
    // 0 extra = 388^3 (~39 MB)
    // 1 extra = 772^3 (~300 MB)
    for(int i=0; i<extra_expansions; ++i) {
        steps.push_back(30 + i*10);
    }

    for(int s : steps) expand_and_noise_3D(terrain, s);

    return terrain;
}

float random_normal(int seed) {
    srand(seed);
    float u1 = static_cast<float>(rand()) / static_cast<float>(RAND_MAX);
    float u2 = static_cast<float>(rand()) / static_cast<float>(RAND_MAX);
    return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * static_cast<float>(M_PI) * u2);
}

static std::vector<float> expand_and_noise_1D(const std::vector<float>& input, int step, int seed) {
    int N = static_cast<int>(input.size());
    std::vector<float> even(N), odd(N);
    for (int i = 1; i < N - 1; ++i) {
        even[i] = input[i];
        odd[i] = -0.25f * (input[i - 1] - input[i + 1]) + 0.02f * random_normal(i + step*N + seed) / static_cast<float>(1+step);
    }
    for (int i = 1; i < N - 1; ++i) {
        even[i] -= 0.5f * odd[i];
        odd[i] += even[i];
    }
    std::vector<float> result((N - 2) * 2);
    for (int i = 1; i < N - 1; ++i) {
        result[(i - 1) * 2 + 0] = even[i];
        result[(i - 1) * 2 + 1] = odd[i];
    }
    return result;
}

static void extract_line(const Grid3D<float>& grid, std::vector<float>& line, Axis axis, int i, int j) {
    int N = (axis == X) ? grid.sizeX() : (axis == Y) ? grid.sizeY() : grid.sizeZ();
    line.resize(N);
    for (int k = 0; k < N; ++k) {
        int x = (axis == X) ? k : (axis == Y) ? i : i;
        int y = (axis == Y) ? k : (axis == X) ? i : j;
        int z = (axis == Z) ? k : (axis == Y) ? j : j;
        line[k] = grid(x, y, z);
    }
}

static void write_line(Grid3D<float>& grid, const std::vector<float>& line, Axis axis, int i, int j) {
    int N = static_cast<int>(line.size());
    for (int k = 0; k < N; ++k) {
        int x = (axis == X) ? k : (axis == Y) ? i : i;
        int y = (axis == Y) ? k : (axis == X) ? i : j;
        int z = (axis == Z) ? k : (axis == Y) ? j : j;
        grid(x, y, z) = line[k];
    }
}

// Main Expansion Function
void expand_and_noise_3D(Grid3D<float>& grid, int step) {
    for (Axis axis : {X, Y, Z}) {
        int oldLength = (axis == X) ? grid.sizeX() : (axis == Y) ? grid.sizeY() : grid.sizeZ();
        if (oldLength < 3) continue;

        int newLength = (oldLength - 2) * 2;
        int newX = (axis == X) ? newLength : grid.sizeX();
        int newY = (axis == Y) ? newLength : grid.sizeY();
        int newZ = (axis == Z) ? newLength : grid.sizeZ();

        Grid3D<float> newGrid(newX, newY, newZ);
        std::vector<float> line, expanded;

        int I = (axis == X) ? grid.sizeY() : (axis == Y) ? grid.sizeX() : grid.sizeX();
        int J = (axis == X) ? grid.sizeZ() : (axis == Y) ? grid.sizeZ() : grid.sizeY();
        int stride = ((axis == X)? grid.sizeY() * grid.sizeZ() :
                      (axis == Y) ? grid.sizeX() * grid.sizeZ() : grid.sizeX() * grid.sizeY());
        int seed = step * stride * stride;

        for (int i = 0; i < I; ++i) {
            for (int j = 0; j < J; ++j) {
                extract_line(grid, line, axis, i, j);
                expanded = expand_and_noise_1D(line, step, seed + i + j * stride);
                write_line(newGrid, expanded, axis, i, j);
            }
        }
        grid = std::move(newGrid);
    }
}

void launch_expand_axis(float* d_in, float* d_out,
                        int inNx, int inNy, int inNz,
                        int outNx, int outNy, int outNz,
                        int axis, int step, int seed);

#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA Error: %s at line %d\n", cudaGetErrorString(err), __LINE__); \
        exit(1); \
    } \
}

Grid3D<float> generate_terrain_gpu(int extra_expansions) {
    // 1. Initial CPU Setup (Small Grid)
    Grid3D<float> terrain(16, 6, 16);
    srand(1234);
    // Fill initial values
    for (int z = 0; z < terrain.sizeZ(); ++z)
    for (int y = 0; y < terrain.sizeY(); ++y)
    for (int x = 0; x < terrain.sizeX(); ++x) {
        int yGroundInt = 3;
        terrain(x, y, z) = 0.2f + static_cast<float>(y - yGroundInt)
                         + 0.08f * ((float)rand()/RAND_MAX - 0.5f); // Simplified noise for base
    }

    // 2. Prepare Steps
    std::vector<int> steps = {0, 1, 5, 10, 20};
    for(int i=0; i<extra_expansions; ++i) steps.push_back(30 + i*10);

    // 3. Calculate Final Size to Allocate Buffers Once
    int currX = 16, currY = 6, currZ = 16;
    for(size_t i=0; i<steps.size(); ++i) {
        currX = (currX - 2) * 2;
        currY = (currY - 2) * 2;
        currZ = (currZ - 2) * 2;
    }

    size_t finalElements = (size_t)currX * currY * currZ;
    float *d_ping = nullptr, *d_pong = nullptr;

    CHECK_CUDA(cudaMalloc(&d_ping, finalElements * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pong, finalElements * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_ping, terrain.getData().data(), terrain.getData().size() * sizeof(float), cudaMemcpyHostToDevice));

    // 4. Execution Loop
    int nx = 16, ny = 6, nz = 16;

    for(int step : steps) {
        int next_nx = (nx - 2) * 2;
        int stride = ny * nz;
        int seed = step * stride * stride;

        launch_expand_axis(d_ping, d_pong, nx, ny, nz, next_nx, ny, nz, 0, step, seed);
        nx = next_nx; // Update dimension
        std::swap(d_ping, d_pong);

        int next_ny = (ny - 2) * 2;
        stride = nx * nz;
        seed += next_ny;

        launch_expand_axis(d_ping, d_pong, nx, ny, nz, nx, next_ny, nz, 1, step, seed);
        ny = next_ny;
        std::swap(d_ping, d_pong);

        int next_nz = (nz - 2) * 2;
        stride = nx * ny;
        seed += next_nz;

        launch_expand_axis(d_ping, d_pong, nx, ny, nz, nx, ny, next_nz, 2, step, seed);
        nz = next_nz;
        std::swap(d_ping, d_pong);
    }

    // 5. Download Result
    Grid3D<float> finalGrid(nx, ny, nz);
    CHECK_CUDA(cudaMemcpy(finalGrid.getData().data(), d_ping, finalGrid.getData().size() * sizeof(float), cudaMemcpyDeviceToHost));

    CHECK_CUDA(cudaFree(d_ping));
    CHECK_CUDA(cudaFree(d_pong));

    return finalGrid;
}