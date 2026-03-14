#pragma once

void uploadTablesToGPU();

// The edgeTable maps the 256 possible cube configurations to a 12-bit
// number, each bit corresponding to one edge (see edge indexing in the
// d_edgeIndexMap).  A bit is set if the isosurface intersects that edge.
extern __constant__ int d_edgeTable[256];

// The triTable maps the 256 possible cube configurations to up to
// 5 triangles (15 vertex indices, -1 as sentinel).
// E.g., triTable[3] = {1, 8, 3, 9, 8, 1, -1, ...} means that
// for cube configuration 3, there are two triangles:
//  - triangle 1: vertices 1, 8, 3
//  - triangle 2: vertices 9, 8, 1
extern __constant__ int d_triTable[256][16];

// Offsets of the cube corners relative to the cube origin
extern __constant__ int d_cornerOffsets[8][3];

// Maps edge indices to the two endpoints (corner indices) that define the edge.
// The corners are numbered according to d_cornerOffsets.
extern __constant__ int d_edgeIndexMap[12][2];
