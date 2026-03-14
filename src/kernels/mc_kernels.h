#pragma once
#include "../common/types.h"

// base implementation
void launch_baseline(const MarchingCubesParams& params, dim3 grid, dim3 block);

void launch_tiled(const MarchingCubesParams& params, dim3 grid, dim3 block);