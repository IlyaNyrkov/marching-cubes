#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <vector>
#include <algorithm>
#include <tuple>
#include <set>

#include "components/grid_host.h"
#include "kernels/mc_kernels.h"
#include "components/mc_tables.h"

// Helper to represent a physical triangle for comparison
struct Triangle {
    float3 v[3];

    // Sort vertices internally to handle winding order differences
    void canonicalize() {
        // Simple bubble sort of the 3 vertices based on x, then y, then z
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2 - i; ++j) {
                if (shouldSwap(v[j], v[j+1])) {
                    std::swap(v[j], v[j+1]);
                }
            }
        }
    }

    bool shouldSwap(const float3& a, const float3& b) const {
        if (a.x != b.x) return a.x > b.x;
        if (a.y != b.y) return a.y > b.y;
        return a.z > b.z;
    }

    // Comparison operator for std::set (using epsilon)
    bool operator<(const Triangle& other) const {
        const float EPS = 1e-4f;
        for (int i = 0; i < 3; ++i) {
            if (fabs(v[i].x - other.v[i].x) > EPS) return v[i].x < other.v[i].x;
            if (fabs(v[i].y - other.v[i].y) > EPS) return v[i].y < other.v[i].y;
            if (fabs(v[i].z - other.v[i].z) > EPS) return v[i].z < other.v[i].z;
        }
        return false; // Equal
    }
};

// Helper to run a kernel and extract triangles
std::vector<Triangle> runKernelAndGetTriangles(
    void (*kernel)(const MarchingCubesParams&, dim3, dim3),
    const Grid3D<float>& grid) 
{
    // Setup Params
    float minX = 0, minY = 0, minZ = 0;
    float maxX = 10, maxY = 10, maxZ = 10;
    unsigned int maxTris = 100000;

    const auto& data = grid.getData();
    float *d_field;
    float4 *d_verts;
    unsigned int *d_inds, *d_vCnt, *d_iCnt;

    cudaMalloc(&d_field, data.size() * sizeof(float));
    cudaMemcpy(d_field, data.data(), data.size() * sizeof(float), cudaMemcpyHostToDevice);
    
    cudaMalloc(&d_verts, maxTris * 3 * sizeof(float4)); // *3 for baseline safety
    cudaMalloc(&d_inds, maxTris * 3 * sizeof(unsigned int));
    cudaMalloc(&d_vCnt, sizeof(unsigned int));
    cudaMalloc(&d_iCnt, sizeof(unsigned int));
    cudaMemset(d_vCnt, 0, sizeof(unsigned int));
    cudaMemset(d_iCnt, 0, sizeof(unsigned int));

    MarchingCubesParams params(d_field, d_verts, d_inds, d_vCnt, d_iCnt,
                               grid.sizeX(), grid.sizeY(), grid.sizeZ(),
                               minX, minY, minZ, maxX, maxY, maxZ, maxTris);

    dim3 block(8, 8, 8);
    dim3 gridDims((params.Nx + 7) / 8, (params.Ny + 7) / 8, (params.Nz + 7) / 8);

    // Launch
    kernel(params, gridDims, block);
    cudaDeviceSynchronize();

    // Fetch Results
    unsigned int vCount = 0, iCount = 0;
    cudaMemcpy(&vCount, d_vCnt, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&iCount, d_iCnt, sizeof(unsigned int), cudaMemcpyDeviceToHost);

    std::vector<float4> rawVerts(vCount);
    std::vector<unsigned int> rawInds(iCount);
    
    if (vCount > 0) cudaMemcpy(rawVerts.data(), d_verts, vCount * sizeof(float4), cudaMemcpyDeviceToHost);
    if (iCount > 0) cudaMemcpy(rawInds.data(), d_inds, iCount * sizeof(unsigned int), cudaMemcpyDeviceToHost);

    cudaFree(d_field); cudaFree(d_verts); cudaFree(d_inds); cudaFree(d_vCnt); cudaFree(d_iCnt);

    // Convert to Physical Triangles
    std::vector<Triangle> triangles;
    for (size_t i = 0; i < rawInds.size(); i += 3) {
        Triangle t;
        // Resolve indices to vertices
        float4 v0 = rawVerts[rawInds[i+0]];
        float4 v1 = rawVerts[rawInds[i+1]];
        float4 v2 = rawVerts[rawInds[i+2]];

        t.v[0] = make_float3(v0.x, v0.y, v0.z);
        t.v[1] = make_float3(v1.x, v1.y, v1.z);
        t.v[2] = make_float3(v2.x, v2.y, v2.z);
        
        t.canonicalize(); // Sort vertices within the triangle
        triangles.push_back(t);
    }
    return triangles;
}

TEST(CorrectnessTest, BaselineVsTiled) {
    // 1. Setup Static Tables
    uploadTablesToGPU();

    // 2. Create a randomized Grid
    // Use a small grid, but complex enough to generate triangles
    int size = 16;
    Grid3D<float> grid(size, size, size);
    for(int z=0; z<size; ++z)
    for(int y=0; y<size; ++y)
    for(int x=0; x<size; ++x) {
        // Sphere function + noise
        float dx = x - size/2.0f;
        float dy = y - size/2.0f;
        float dz = z - size/2.0f;
        float dist = sqrt(dx*dx + dy*dy + dz*dz);
        // Isovalue is usually 0.0 in the kernel. 
        // We set interior to negative, exterior to positive
        grid(x,y,z) = dist - (size/3.0f); 
    }

    // 3. Run Both Kernels
    std::vector<Triangle> trisBase = runKernelAndGetTriangles(launch_baseline, grid);
    std::vector<Triangle> trisTiled = runKernelAndGetTriangles(launch_tiled, grid);

    // 4. Assert Counts
    ASSERT_EQ(trisBase.size(), trisTiled.size()) << "Kernels generated different number of triangles!";
    ASSERT_GT(trisBase.size(), 0) << "Test case generated 0 triangles, invalid test.";

    // 5. Compare Content (using Set to ignore order)
    std::set<Triangle> setBase(trisBase.begin(), trisBase.end());
    std::set<Triangle> setTiled(trisTiled.begin(), trisTiled.end());

    // Check if every triangle in Base exists in Tiled
    for (const auto& t : setBase) {
        bool found = setTiled.find(t) != setTiled.end();
        EXPECT_TRUE(found) << "Baseline generated a triangle not found in Tiled output.";
        if (!found) break; // Fail fast
    }
}
