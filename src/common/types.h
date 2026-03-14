#pragma once
#include <cuda_runtime.h>
#include <vector>

// Parameters required by the Marching Cubes kernel.
struct MarchingCubesParams {
    // ------------------------------------------------------------
    // Device Pointers (GPU Memory)
    // ------------------------------------------------------------
    const float* d_scalarField;      // Input: The 3D grid of density values (flattened 1D array)
    float4* d_vertices;              // Output: Buffer to store generated vertex positions (x, y, z, w)
    unsigned int* d_indices;         // Output: Buffer to store triangle indices (3 integers per triangle)

    unsigned int* d_vertexCounter;   // Atomic Counter: Tracks the current number of unique vertices emitted
    unsigned int* d_indexCounter;    // Atomic Counter: Tracks the current number of indices written (triangle count * 3)

    // ------------------------------------------------------------
    // Grid Dimensions & World Space
    // ------------------------------------------------------------
    unsigned int Nx, Ny, Nz;         // Number of grid points (voxels) along X, Y, and Z axes
    float minX, minY, minZ;          // World-space coordinates of the grid's origin (0,0,0)
    float dx, dy, dz;                // Physical spacing (distance) between adjacent grid points along each axis

    // ------------------------------------------------------------
    // Safety Limits
    // ------------------------------------------------------------
    unsigned int maxTriangles;       // Maximum capacity of the output buffers to prevent overflow checks

    // ------------------------------------------------------------
    // Constructor
    // ------------------------------------------------------------

    MarchingCubesParams(const float* scalarField, float4* verts, unsigned int* inds,
                        unsigned int* vCounter, unsigned int* iCounter,
                        unsigned int nx, unsigned int ny, unsigned int nz,
                        float min_x, float min_y, float min_z,
                        float max_x, float max_y, float max_z,
                        unsigned int maxTris)
        : d_scalarField(scalarField), d_vertices(verts), d_indices(inds),
          d_vertexCounter(vCounter), d_indexCounter(iCounter),
          Nx(nx), Ny(ny), Nz(nz),
          minX(min_x), minY(min_y), minZ(min_z),
          maxTriangles(maxTris)
    {
        dx = (max_x - min_x) / static_cast<float>(nx - 1);
        dy = (max_y - min_y) / static_cast<float>(ny - 1);
        dz = (max_z - min_z) / static_cast<float>(nz - 1);
    }

    MarchingCubesParams() = default;
};

namespace Config {
    constexpr int BLOCK_DIM_X = 8;
    constexpr int BLOCK_DIM_Y = 8;
    constexpr int BLOCK_DIM_Z = 8;
}

enum Axis { X = 0, Y = 1, Z = 2 };
