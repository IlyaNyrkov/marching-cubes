#include <gtest/gtest.h>
#include "components/grid_host.h"

// Test 1: Verify Grid3D Initialization and Indexing
TEST(Grid3DTest, InitializationAndIndexing) {
    int nx = 10, ny = 10, nz = 10;
    Grid3D<float> grid(nx, ny, nz);

    EXPECT_EQ(grid.sizeX(), nx);
    EXPECT_EQ(grid.sizeY(), ny);
    EXPECT_EQ(grid.sizeZ(), nz);
    EXPECT_EQ(grid.getData().size(), nx * ny * nz);

    // Write a value
    grid(5, 5, 5) = 123.45f;
    // Read it back
    EXPECT_FLOAT_EQ(grid(5, 5, 5), 123.45f);
}

// Test 2: Verify Data Continuity
TEST(Grid3DTest, DataContinuity) {
    Grid3D<float> grid(2, 2, 2);
    // (0,0,0) -> Index 0
    grid(0, 0, 0) = 1.0f;
    // (1,0,0) -> Index 1
    grid(1, 0, 0) = 2.0f;
    
    const std::vector<float>& raw = grid.getData();
    EXPECT_FLOAT_EQ(raw[0], 1.0f);
    EXPECT_FLOAT_EQ(raw[1], 2.0f);
}
