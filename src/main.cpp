#include <iostream>
#include <vector>
#include <algorithm>
#include <ctime>
#include <functional>

#include "components/grid_host.h"
#include "kernels/mc_kernels.h"
#include "utils/io_utils.h"
#include "components/mc_tables.h"
#include "common/types.h"

#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) << " at line " << __LINE__ << std::endl; \
        exit(1); \
    } \
}

void launch_multipass(MarchingCubesParams& params, dim3 grid, dim3 block);

// -----------------------------------------------------------------------------
// 1. Data Info Printer
// -----------------------------------------------------------------------------
void printResultInfo(const std::vector<float4>& verts, const std::vector<unsigned int>& inds) {
    std::cout << "Vertices: " << verts.size() << " | Indices: " << inds.size() << std::endl;
    int n = std::min<int>(5, static_cast<int>(verts.size()));
    if(n > 0) {
        std::cout << "First " << n << " vertices:" << std::endl;
        for(int i=0; i<n; ++i) printf("  V[%d]: (%.2f, %.2f, %.2f)\n", i, verts[i].x, verts[i].y, verts[i].z);
    }
}

// -----------------------------------------------------------------------------
// 2. Standard Benchmark Engine (Static Allocation for Baseline/Tiled)
// -----------------------------------------------------------------------------
float benchmarkKernel(std::function<void(const MarchingCubesParams&, dim3, dim3)> kernel,
                      const Grid3D<float>& grid, float minX, float minY, float minZ, float maxX, float maxY, float maxZ,
                      std::vector<float4>& outVerts, std::vector<unsigned int>& outInds) {

    const auto& data = grid.getData();
    size_t fieldSize = data.size();

    // Heuristic Sizing: Cap at 128M triangles or Total Voxels
    size_t totalVoxels = (size_t)grid.sizeX() * grid.sizeY() * grid.sizeZ();
    unsigned int maxTris = static_cast<unsigned int>(std::min((size_t)128 * 1024 * 1024, totalVoxels));

    std::cout << "  [Static Alloc] Field: " << (fieldSize * 4) / (1024*1024) << " MB | MaxTris Cap: " << maxTris << std::endl;

    // Allocation
    float *d_field = nullptr;
    float4 *d_verts = nullptr;
    unsigned int *d_inds = nullptr, *d_vCnt = nullptr, *d_iCnt = nullptr;

    CHECK_CUDA(cudaMalloc(&d_field, fieldSize * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_field, data.data(), fieldSize * sizeof(float), cudaMemcpyHostToDevice));

    CHECK_CUDA(cudaMalloc(&d_verts, maxTris * 3u * sizeof(float4)));
    CHECK_CUDA(cudaMalloc(&d_inds, maxTris * 3u * sizeof(unsigned int)));
    CHECK_CUDA(cudaMalloc(&d_vCnt, sizeof(unsigned int)));
    CHECK_CUDA(cudaMalloc(&d_iCnt, sizeof(unsigned int)));

    MarchingCubesParams params(d_field, d_verts, d_inds, d_vCnt, d_iCnt,
                               grid.sizeX(), grid.sizeY(), grid.sizeZ(),
                               minX, minY, minZ, maxX, maxY, maxZ, maxTris);

    dim3 block(8, 8, 8);
    dim3 gridDims((params.Nx + 7) / 8, (params.Ny + 7) / 8, (params.Nz + 7) / 8);

    // Warmup
    for(int i=0; i<3; ++i) {
        CHECK_CUDA(cudaMemset(d_vCnt, 0, sizeof(uint)));
        CHECK_CUDA(cudaMemset(d_iCnt, 0, sizeof(uint)));
        kernel(params, gridDims, block);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    // Measurement
    float totalTime = 0.0f;
    int iterations = 10;
    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);

    for(int i=0; i<iterations; ++i) {
        CHECK_CUDA(cudaMemset(d_vCnt, 0, sizeof(uint)));
        CHECK_CUDA(cudaMemset(d_iCnt, 0, sizeof(uint)));

        cudaEventRecord(start);
        kernel(params, gridDims, block);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float ms = 0;
        cudaEventElapsedTime(&ms, start, stop);
        totalTime += ms;
    }

    // Retrieve Data
    unsigned int vCount = 0, iCount = 0;
    CHECK_CUDA(cudaMemcpy(&vCount, d_vCnt, sizeof(uint), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&iCount, d_iCnt, sizeof(uint), cudaMemcpyDeviceToHost));

    outVerts.resize(vCount);
    outInds.resize(iCount);
    if(vCount > 0) CHECK_CUDA(cudaMemcpy(outVerts.data(), d_verts, vCount * sizeof(float4), cudaMemcpyDeviceToHost));
    if(iCount > 0) CHECK_CUDA(cudaMemcpy(outInds.data(), d_inds, iCount * sizeof(unsigned int), cudaMemcpyDeviceToHost));

    // Cleanup
    cudaFree(d_field); cudaFree(d_verts); cudaFree(d_inds); cudaFree(d_vCnt); cudaFree(d_iCnt);
    cudaEventDestroy(start); cudaEventDestroy(stop);

    return totalTime / iterations;
}

// -----------------------------------------------------------------------------
// 3. Multi-Pass Benchmark (Dynamic Allocation & Memory Analysis)
// -----------------------------------------------------------------------------
void benchmarkMultipass(const Grid3D<float>& grid, float minX, float minY, float minZ, float maxX, float maxY, float maxZ) {
    const auto& data = grid.getData();
    float *d_field = nullptr;
    CHECK_CUDA(cudaMalloc(&d_field, data.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_field, data.data(), data.size() * sizeof(float), cudaMemcpyHostToDevice));

    unsigned int *d_vCnt = nullptr, *d_iCnt = nullptr;
    CHECK_CUDA(cudaMalloc(&d_vCnt, sizeof(unsigned int)));
    CHECK_CUDA(cudaMalloc(&d_iCnt, sizeof(unsigned int)));

    // Initialize with NULL buffers - launch_multipass will allocate them
    MarchingCubesParams params(d_field, nullptr, nullptr, d_vCnt, d_iCnt,
                               grid.sizeX(), grid.sizeY(), grid.sizeZ(),
                               minX, minY, minZ, maxX, maxY, maxZ, 0);

    dim3 block(8, 8, 8);
    dim3 gridDims((params.Nx + 7) / 8, (params.Ny + 7) / 8, (params.Nz + 7) / 8);

    // Run Once (Count -> Alloc -> Extract)
    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);

    cudaEventRecord(start);
    launch_multipass(params, gridDims, block);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    // --- Memory Savings Analysis ---

    // 1. Calculate what Baseline used (The Heuristic)
    size_t totalVoxels = (size_t)grid.sizeX() * grid.sizeY() * grid.sizeZ();
    unsigned int heuristicTris = static_cast<unsigned int>(std::min((size_t)128 * 1024 * 1024, totalVoxels));
    double memHeuristic = (double)heuristicTris * 3.0 * (sizeof(float4) + sizeof(unsigned int));

    // 2. Calculate what Multipass used (Exact)
    unsigned int exactTris = params.maxTriangles;
    double memExact = (double)exactTris * 3.0 * (sizeof(float4) + sizeof(unsigned int));

    // Convert to MB
    memHeuristic /= (1024.0 * 1024.0);
    memExact /= (1024.0 * 1024.0);

    std::cout << "  Execution Time:       " << ms << " ms (Includes 2 kernels + malloc)" << std::endl;
    std::cout << "  Triangles Generated:  " << exactTris << std::endl;
    printf("  [Memory Usage] Baseline (Heuristic): %8.2f MB\n", memHeuristic);
    printf("  [Memory Usage] Multipass (Exact):    %8.2f MB\n", memExact);
    printf("  [Optimization] Memory Saved:         %8.2f MB (%.2f%% reduction)\n",
            memHeuristic - memExact, (1.0 - memExact/memHeuristic) * 100.0);

    // Cleanup
    cudaFree(d_field);
    if(params.d_vertices) cudaFree(params.d_vertices);
    if(params.d_indices)  cudaFree(params.d_indices);
    cudaFree(d_vCnt);
    cudaFree(d_iCnt);
    cudaEventDestroy(start); cudaEventDestroy(stop);
}

// -----------------------------------------------------------------------------
// Main Entry Point
// -----------------------------------------------------------------------------
int main(int argc, char** argv) {
    const float minX = -15.0f, minY = -2.1f, minZ = -15.0f;
    const float maxX = 15.0f, maxY = 2.4f, maxZ = 15.0f;

    int extra_expansions = 0;
    if(argc > 1) extra_expansions = atoi(argv[1]);

    uploadTablesToGPU();

    std::cout << "Generating Terrain (Extra Expansions: " << extra_expansions << ")..." << std::endl;
    Grid3D<float> terrain = generate_terrain_gpu(extra_expansions);
    std::cout << "Grid Dimensions: " << terrain.sizeX() << "x" << terrain.sizeY() << "x" << terrain.sizeZ() << std::endl;

    std::vector<float4> vertices;
    std::vector<unsigned int> indices;

    // 1. BASELINE
    std::cout << "\n--- Benchmarking BASELINE ---" << std::endl;
    float tBase = benchmarkKernel(launch_baseline, terrain, minX, minY, minZ, maxX, maxY, maxZ, vertices, indices);
    std::cout << "Average Time: " << tBase << " ms" << std::endl;

    // 2. TILED
    std::cout << "\n--- Benchmarking TILED ---" << std::endl;
    float tTiled = benchmarkKernel(launch_tiled, terrain, minX, minY, minZ, maxX, maxY, maxZ, vertices, indices);
    std::cout << "Average Time: " << tTiled << " ms" << std::endl;

    // 3. MULTIPASS
    std::cout << "\n--- Benchmarking MULTIPASS (Memory Compaction) ---" << std::endl;
    benchmarkMultipass(terrain, minX, minY, minZ, maxX, maxY, maxZ);

    std::cout << "\nSpeedup (Tiled vs Baseline): " << tBase / tTiled << "x" << std::endl;

    // Write output
    writeTrianglesToFile("triangles.txt", vertices, indices);

    return 0;
}