#include "mc_kernels.h"
#include "mc_math.cuh"
#include "../components/mc_tables.h" // Import access to d_edgeTable, etc.
#include <cstdio>

__global__ void k_extract_baseline(MarchingCubesParams p)
{
    // Compute 3D thread indices
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int z = blockIdx.z * blockDim.z + threadIdx.z;

    // Boundary check
    if (x >= p.Nx - 1 || y >= p.Ny - 1 || z >= p.Nz - 1)
        return;

    float3 pos[8];
    float val[8];

    // Read 8 corners from Global Memory
    for (int i = 0; i < 8; ++i)
    {
        unsigned int cx = x + d_cornerOffsets[i][0];
        unsigned int cy = y + d_cornerOffsets[i][1];
        unsigned int cz = z + d_cornerOffsets[i][2];

        pos[i] = make_float3(p.dx * (float)cx + p.minX,
                             p.dy * (float)cy + p.minY,
                             p.dx * (float)cz + p.minZ);

        val[i] = p.d_scalarField[idx(cx, cy, cz, p.Nx, p.Ny)];
    }

    // Determine Case Index
    int cubeIndex = 0;
    for (int i = 0; i < 8; ++i)
    {
        if (val[i] < 0.0f) cubeIndex |= (1 << i);
    }

    int edges = d_edgeTable[cubeIndex];
    if (edges == 0) return;

    // Interpolate Vertices on Edges
    float3 vertList[12];
    for (int i = 0; i < 12; ++i)
    {
        if ((edges & (1 << i)) != 0)
        {
            int a = d_edgeIndexMap[i][0];
            int b = d_edgeIndexMap[i][1];
            vertList[i] = vertexInterp(0.0f, pos[a], pos[b], val[a], val[b]);
        }
    }

    unsigned int maxVertices = p.maxTriangles * 3u;

    // Emit Triangles
    const int *tableRow = d_triTable[cubeIndex];
    for (int tri = 0; tri < 5; ++tri)
    {
        int i0 = tableRow[3 * tri + 0];
        int i2 = tableRow[3 * tri + 1];
        int i1 = tableRow[3 * tri + 2];
        if (i0 < 0) break;

        unsigned int v0 = insertVertexIndex(vertList[i0], p.d_vertices, p.d_vertexCounter, maxVertices);
        unsigned int v1 = insertVertexIndex(vertList[i1], p.d_vertices, p.d_vertexCounter, maxVertices);
        unsigned int v2 = insertVertexIndex(vertList[i2], p.d_vertices, p.d_vertexCounter, maxVertices);

        unsigned int index = atomicAdd(p.d_indexCounter, 3u);
        if (index < (p.maxTriangles) * 3u)
        {
            p.d_indices[index + 0] = v0;
            p.d_indices[index + 1] = v1;
            p.d_indices[index + 2] = v2;
        }
    }
}

// Host Wrapper
void launch_baseline(const MarchingCubesParams& params, dim3 grid, dim3 block) {
    k_extract_baseline<<<grid, block>>>(params);
}

// Uses shared memory to reduce global reads
__global__ void extract_tiled(const MarchingCubesParams p)
{
    // 1. Setup Shared Memory Dimensions
    // The tile needs to be 1 bigger than the block dimensions to hold the "right/top/front" neighbors
    const int tileDimX = blockDim.x + 1;
    const int tileDimY = blockDim.y + 1;
    // const int tileDimZ = blockDim.z + 1;

    extern __shared__ float scalarFieldTile[];

    // 2. Collaborative Loading into Shared Memory
    int tid = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;
    int numThreads = blockDim.x * blockDim.y * blockDim.z;
    int numTileElements = tileDimX * tileDimY * (blockDim.z + 1);

    // Base coordinate of this block in the global grid
    int blockBaseX = blockIdx.x * blockDim.x;
    int blockBaseY = blockIdx.y * blockDim.y;
    int blockBaseZ = blockIdx.z * blockDim.z;

    // Iterate until all tile elements are loaded
    for (int i = tid; i < numTileElements; i += numThreads) {
        int lz = i / (tileDimX * tileDimY);
        int rem = i % (tileDimX * tileDimY);
        int ly = rem / tileDimX;
        int lx = rem % tileDimX;

        // Calculate global coordinate to load from
        int gx = blockBaseX + lx;
        int gy = blockBaseY + ly;
        int gz = blockBaseZ + lz;

        // Bounds check (load 0.0 or clamp if out of bounds to avoid segfaults)
        if (gx < p.Nx && gy < p.Ny && gz < p.Nz) {
            scalarFieldTile[i] = p.d_scalarField[idx(gx, gy, gz, p.Nx, p.Ny)];
        } else {
            // For out of bounds, we can assume a value.
            scalarFieldTile[i] = -1.0f;
        }
    }

    // Wait for all threads to finish loading
    __syncthreads();

    // Compute Global Thread Indices
    unsigned int x = blockBaseX + threadIdx.x;
    unsigned int y = blockBaseY + threadIdx.y;
    unsigned int z = blockBaseZ + threadIdx.z;

    // Boundary check (voxel logic)
    if (x >= p.Nx - 1 || y >= p.Ny - 1 || z >= p.Nz - 1)
        return;

    float3 pos[8];
    float val[8];

    // Read 8 corners from SHARED Memory
    for (int i = 0; i < 8; ++i)
    {
        // Local shared memory coordinates
        int lx = threadIdx.x + d_cornerOffsets[i][0];
        int ly = threadIdx.y + d_cornerOffsets[i][1];
        int lz = threadIdx.z + d_cornerOffsets[i][2];

        // Global coordinates (for position calculation)
        unsigned int cx = x + d_cornerOffsets[i][0];
        unsigned int cy = y + d_cornerOffsets[i][1];
        unsigned int cz = z + d_cornerOffsets[i][2];

        // 1. Calculate physical position
        pos[i] = make_float3(p.dx * (float)cx + p.minX,
                             p.dy * (float)cy + p.minY,
                             p.dx * (float)cz + p.minZ);

        // 2. Fetch value from Shared Memory
        int sharedIdx = lx + ly * tileDimX + lz * tileDimX * tileDimY;
        val[i] = scalarFieldTile[sharedIdx];
    }

    int cubeIndex = 0;
    for (int i = 0; i < 8; ++i)
    {
        if (val[i] < 0.0f) cubeIndex |= (1 << i);
    }

    int edges = d_edgeTable[cubeIndex];
    if (edges == 0) return;

    // Interpolate Vertices on Edges
    float3 vertList[12];
    for (int i = 0; i < 12; ++i)
    {
        if ((edges & (1 << i)) != 0)
        {
            int a = d_edgeIndexMap[i][0];
            int b = d_edgeIndexMap[i][1];
            vertList[i] = vertexInterp(0.0f, pos[a], pos[b], val[a], val[b]);
        }
    }

    // Emit Triangles
    const int *tableRow = d_triTable[cubeIndex];

    // Safety limit calculated from params
    unsigned int maxVertices = p.maxTriangles * 3u;

    for (int tri = 0; tri < 5; ++tri)
    {
        int i0 = tableRow[3 * tri + 0];
        int i2 = tableRow[3 * tri + 1];
        int i1 = tableRow[3 * tri + 2];
        if (i0 < 0) break;

        unsigned int v0 = insertVertexIndex(vertList[i0], p.d_vertices, p.d_vertexCounter, maxVertices);
        unsigned int v1 = insertVertexIndex(vertList[i1], p.d_vertices, p.d_vertexCounter, maxVertices);
        unsigned int v2 = insertVertexIndex(vertList[i2], p.d_vertices, p.d_vertexCounter, maxVertices);

        unsigned int index = atomicAdd(p.d_indexCounter, 3u);
        if (index < (p.maxTriangles) * 3u)
        {
            p.d_indices[index + 0] = v0;
            p.d_indices[index + 1] = v1;
            p.d_indices[index + 2] = v2;
        }
    }
}

void launch_tiled(const MarchingCubesParams& params, dim3 grid, dim3 block) {
    size_t sharedMemSize = (block.x + 1) * (block.y + 1) * (block.z + 1) * sizeof(float);
    extract_tiled<<<grid, block, sharedMemSize>>>(params);
}

// Multipass compaction

// A stripped-down kernel that only counts triangles for efficient memory allocation
__global__ void extract_counting(const MarchingCubesParams p)
{
    const int tileDimX = blockDim.x + 1;
    const int tileDimY = blockDim.y + 1;
    extern __shared__ float scalarFieldTile[];

    int tid = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;
    int numThreads = blockDim.x * blockDim.y * blockDim.z;
    int numTileElements = tileDimX * tileDimY * (blockDim.z + 1);

    int blockBaseX = blockIdx.x * blockDim.x;
    int blockBaseY = blockIdx.y * blockDim.y;
    int blockBaseZ = blockIdx.z * blockDim.z;

    for (int i = tid; i < numTileElements; i += numThreads) {
        int lz = i / (tileDimX * tileDimY);
        int rem = i % (tileDimX * tileDimY);
        int ly = rem / tileDimX;
        int lx = rem % tileDimX;
        int gx = blockBaseX + lx;
        int gy = blockBaseY + ly;
        int gz = blockBaseZ + lz;

        if (gx < p.Nx && gy < p.Ny && gz < p.Nz) {
            scalarFieldTile[i] = p.d_scalarField[idx(gx, gy, gz, p.Nx, p.Ny)];
        } else {
            scalarFieldTile[i] = -1.0f;
        }
    }
    __syncthreads();

    unsigned int x = blockBaseX + threadIdx.x;
    unsigned int y = blockBaseY + threadIdx.y;
    unsigned int z = blockBaseZ + threadIdx.z;

    if (x >= p.Nx - 1 || y >= p.Ny - 1 || z >= p.Nz - 1) return;

    // We only need scalar values to determine the case, not positions
    float val[8];
    for (int i = 0; i < 8; ++i) {
        int lx = threadIdx.x + d_cornerOffsets[i][0];
        int ly = threadIdx.y + d_cornerOffsets[i][1];
        int lz = threadIdx.z + d_cornerOffsets[i][2];
        val[i] = scalarFieldTile[lx + ly * tileDimX + lz * tileDimX * tileDimY];
    }

    int cubeIndex = 0;
    for (int i = 0; i < 8; ++i) {
        if (val[i] < 0.0f) cubeIndex |= (1 << i);
    }

    // Early exit if empty
    if (d_edgeTable[cubeIndex] == 0) return;

    // Count Triangles
    // We don't interpolate vertices. We just check the table.
    const int *tableRow = d_triTable[cubeIndex];
    int triangleCount = 0;
    for (int tri = 0; tri < 5; ++tri) {
        if (tableRow[3 * tri + 0] < 0) break;
        triangleCount++;
    }

    // Atomic Increment: Count indices (3 per triangle)
    // We use d_indexCounter to store the total index count needed.
    if (triangleCount > 0) {
        atomicAdd(p.d_indexCounter, triangleCount * 3u);
    }
}

void launch_multipass(MarchingCubesParams& params, dim3 grid, dim3 block) {
    size_t sharedMemSize = (block.x + 1) * (block.y + 1) * (block.z + 1) * sizeof(float);

    // ---------------------------------------------------------
    // PASS 1: COUNTING
    // ---------------------------------------------------------

    // Reset counter for the counting pass
    cudaMemset(params.d_indexCounter, 0, sizeof(unsigned int));

    // Launch Counting Kernel
    extract_counting<<<grid, block, sharedMemSize>>>(params);
    cudaDeviceSynchronize();

    // Read back the exact number of indices needed
    unsigned int totalIndices = 0;
    cudaMemcpy(&totalIndices, params.d_indexCounter, sizeof(unsigned int), cudaMemcpyDeviceToHost);

    // Calculate total vertices (Baseline: 1 vertex per index)
    unsigned int totalVertices = totalIndices;
    unsigned int exactTriangles = totalIndices / 3;

    // ---------------------------------------------------------
    // ALLOCATION (Exact Size)
    // ---------------------------------------------------------

    if (params.d_vertices) cudaFree(params.d_vertices);
    if (params.d_indices)  cudaFree(params.d_indices);

    cudaMalloc(&params.d_vertices, totalVertices * sizeof(float4));
    cudaMalloc(&params.d_indices,  totalIndices * sizeof(unsigned int));

    // Update Params with new pointers and limits
    params.maxTriangles = exactTriangles;

    // Reset counters for the actual generation pass
    cudaMemset(params.d_indexCounter, 0, sizeof(unsigned int));
    cudaMemset(params.d_vertexCounter, 0, sizeof(unsigned int));

    // ---------------------------------------------------------
    // PASS 2: EXTRACTION
    // ---------------------------------------------------------
    extract_tiled<<<grid, block, sharedMemSize>>>(params);
}
