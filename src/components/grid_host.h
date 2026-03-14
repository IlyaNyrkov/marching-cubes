#pragma once
#include <vector>
#include <cassert>
#include "../common/types.h" // For Axis enum

// Templated Grid3D Class
template<typename T>
class Grid3D {
public:
    Grid3D(int nx, int ny, int nz) : nx(nx), ny(ny), nz(nz), data(nx * ny * nz, T()) {}

    T& operator()(int x, int y, int z) {
        return data[z * nx * ny + y * nx + x];
    }

    const T& operator()(int x, int y, int z) const {
        return data[z * nx * ny + y * nx + x];
    }

    int sizeX() const { return nx; }
    int sizeY() const { return ny; }
    int sizeZ() const { return nz; }

    const std::vector<T>& getData() const { return data; }
    std::vector<T>& getData() { return data; }

private:
    int nx, ny, nz;
    std::vector<T> data;
};

// Procedural Generation Helpers
// We expose random_normal here so main.cpp can use it
float random_normal(int seed);

void expand_and_noise_3D(Grid3D<float>& grid, int step);

Grid3D<float> generate_terrain_gpu(int extra_expansions);