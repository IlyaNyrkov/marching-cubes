#pragma once
#include <vector>
#include <cuda_runtime.h>

void writeTrianglesToFile(const char *filename,
                          const std::vector<float4> &vertices,
                          const std::vector<unsigned int> &indices);
