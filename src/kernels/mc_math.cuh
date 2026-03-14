#pragma once
#include <cuda_runtime.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

__device__ __forceinline__ unsigned int idx(unsigned int xi, unsigned int yi, unsigned int zi, unsigned int Nx, unsigned int Ny)
{
    return xi + yi * Nx + zi * Nx * Ny;
}

// ------------------------------------------------------------------
// RANDOM NUMBER GENERATION
// ------------------------------------------------------------------

// A stateless, deterministic hash function (Wang Hash)
// Returns a float between 0.0 and 1.0
__device__ __forceinline__ float hash_random(unsigned int seed) {
    seed = (seed ^ 61) ^ (seed >> 16);
    seed *= 9;
    seed = seed ^ (seed >> 4);
    seed *= 0x27d4eb2d;
    seed = seed ^ (seed >> 15);
    return (float)seed / 4294967296.0f;
}

// GPU version of random_normal
__device__ __forceinline__ float gpu_random_normal(unsigned int seed) {
    // Generate two uniform randoms from distinct seeds based on input
    float u1 = hash_random(seed);
    float u2 = hash_random(seed * 7919 + 1); // Decorrelate

    // Handle the rare 0.0 case for log
    if (u1 < 1e-6f) u1 = 1e-6f;

    return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * M_PI * u2);
}

// ------------------------------------------------------------------
// INTERPOLATION HELPERS
// ------------------------------------------------------------------

__device__ __forceinline__ float3 vertexInterp(float isoLevel, const float3 &p1, const float3 &p2, float valp1, float valp2)
{
    float t = (isoLevel - valp1) / (valp2 - valp1);
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    return make_float3(p1.x + t * (p2.x - p1.x),
                       p1.y + t * (p2.y - p1.y),
                       p1.z + t * (p2.z - p1.z));
}

__device__ __forceinline__ unsigned int insertVertexIndex(const float3 &vertex, float4 *vertices, unsigned int *vertexCounter, unsigned int maxVertices)
{
    unsigned int index = atomicAdd(vertexCounter, 1);
    if (index < maxVertices) {
        vertices[index] = make_float4(vertex.x, vertex.y, vertex.z, 0.0f);
    }
    return index;
}