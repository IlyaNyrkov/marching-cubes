# Marching cubes CUDA Project

## Get started
Build Marching Cubes Generator

Run exact commands in terminal or use commands from **makefile**.

```bash
mkdir build && cd build
```

```bash
cmake -D BUILD_VIEWER=OFF ..
```

```bash
cmake --build .
```

Run generator. Command line argument is expansion factor (make initial grid bigger).
```bash
./generator 1
```

## Build OPENGL Visualizer 

```bash
mkdir build && cd build 
```

```bash
cmake -D BUILD_GENERATOR=OFF .. 
```

```bash
cmake --build .
```

# Project Report

## Implemented tasks
* 1.Reduce global memory traffic
* 2.Multi-pass compaction & sizing
* 7.GPU-side terrain generation 
* 9.Performance study
* 11.Command-line interface (CLI)
* 12.Code quality & tests

## 1. Functional Requirements
The system is designed to procedurally generate volumetric terrain and extract 3D surfaces using the Marching Cubes algorithm. The core functional requirements are:

* **Volumetric Data Generation**: Generate a 3D scalar field (density grid) using procedural noise and recursive grid expansion.

* **Isosurface Extraction**: Process the 3D grid to identify the surface boundary at a specific isovalue threshold.

* **Mesh Generation**: Convert the isosurface data into a triangle mesh format (vertices and indices).
* **Performance Analysis**: Provide a benchmarking harness to measure execution time and memory throughput across different kernel implementations.

* **Visualization**: Render the resulting geometry in an interactive 3D environment.

## 2. System Components

### Scalar Field Generator
Responsible for creating the underlying data structure (density grid).

* CPU Implementation:
  * Reference implementation using std::vector and sequential processing.
  * Generates noise using rand() and std::log/std::cos.
  * **Limitation**: Becomes a bottleneck for large grids due to $O(N^3)$ complexity and memory allocation overhead.
* GPU Implementation:
  * Parallel Expansion: Uses the k_expand_axis CUDA kernel to process grid expansions in parallel.
  * Ping-Pong Buffering: Maintains two GPU buffers (d_ping, d_pong) to handle iterative upscaling without Host-to-Device data transfers.
  * Stateless Noise: Replaces rand() with a deterministic Wang Hash (hash_random) to generate consistent noise across thousands of threads.

### Isosurface Generator (Marching Cubes)
The core CUDA module for converting voxels into triangles.
* Data Structures:
  * Lookup Tables: Precomputed edge and triangle configuration tables stored in Constant Memory (__constant__) for low-latency access.
* Baseline Kernel (**k_extract_baseline**):
  * Maps one thread per voxel.
  * Reads 8 corner values per voxel directly from Global Memory.
  * Uses atomic operations to append vertices and indices to global output buffers.
* Tiled Kernel (extract_tiled):
  * Optimizes memory traffic by loading voxel blocks into Shared Memory.
  * Threads collaboratively load data tiles (including "halo" regions) to minimize redundant global memory reads.
* OpenGL Viewer:
  A standalone visualization tool decoupled from the generation logic.
  * **Function**: Parses the output (triangles.txt) to render the mesh using modern OpenGL.
  * **Adaptation**: The build system (CMakeLists.txt) was refactored to support macOS environments, specifically handling GLVND policies and GLFW linking requirements alongside standard Linux cluster configurations.

## Performance study

### 1. Algorithm Characteristics & Bounds
To optimize Marching Cubes (MC) effectively, we must first understand its computational characteristics.
* **Arithmetic Intensity**: Low. The math per voxel involves simple comparisons (isovalue checks) and linear interpolations (lerp).
* **Memory Access**: High. Each voxel requires reading 8 scalar values. Since voxels share corners, a naive implementation reads the same data point 8 times across different threads.
* **Conclusion***: The algorithm is Memory Bound. The performance is limited by how fast we can feed data from DRAM to the Compute Units (SMs), rather than how fast we can calculate the geometry.

### 2. Benchmarking Methodology
To ensure ensuring scientific accuracy in our measurements, we implemented a rigorous benchmarking harness:
* **Hardware**: NVIDIA H100 GPU.
* **Data Generation**: Procedural terrain generation was moved to the GPU to generate large datasets ($>500^3$ voxels) instantly, eliminating PCIe transfer bottlenecks during setup.
* **Timing**: We used cudaEventRecord (hardware-level timing) rather than CPU timers to exclude driver overhead and host-side latency.
* **Stability**:
  * **Warm-up**: We executed 3 "dry runs" before measuring to allow the GPU to reach steady-state clock frequencies and initialize caches.
  * **Averaging**: We recorded the average execution time over 10 iterations to smooth out OS jitter.
* All benchmarking is done in main.cpp

### 3. Baseline Implementation
**Design & Analysis**

The baseline kernel (k_extract_baseline) assigns one thread per voxel.
* **Workflow**: Calculate thread index $\rightarrow$ Read 8 corners from Global Memory $\rightarrow$ Compute Case Index $\rightarrow$ Atomic Append vertices.
* **Inefficiency**: It relies entirely on the L1/L2 caches to handle data reuse. In a worst-case scenario (cold cache), a grid of $N$ voxels performs $8N$ global memory reads.
* **Memory Pattern**: While reads along the X-axis are coalesced, reads for Y and Z neighbors create strided access patterns that stress the memory controller.

**Optimization: Constant Memory Lookup** A critical optimization that affects all kernels (Baseline, Tiled, and Multi-pass) was the placement of lookup tables into Constant Memory (__constant__).
* **Implementation**: The Marching Cubes algorithm relies heavily on precomputed tables: edgeTable (256 entries), triTable (256 rows), cornerOffsets (8 entries), and edgeIndexMap (12 entries).
* **Benefit**: These tables are small (< 20KB total) and read-only. By placing them in Constant Memory, we leverage the GPU's dedicated constant cache. This is significantly faster than Global Memory because the constant cache is optimized for broadcasts—when all threads in a warp read the same address (e.g., looking up offsets), the data is served to all threads simultaneously in a single cycle.

### 4. Optimized Design: Shared Memory Tiling
**Design Choice** 

To address the redundant global memory reads, we implemented Shared Memory Tiling (extract_tiled).
* **Strategy**: Threads are grouped into $8 \times 8 \times 8$ blocks. These threads collaboratively load a $9 \times 9 \times 9$ volume (the block plus a 1-voxel "halo") into fast on-chip Shared Memory.
* **Theoretical Gain**: Once the tile is loaded, all 8 corner lookups per voxel occur in Shared Memory (SRAM), which has significantly higher bandwidth and lower latency than Global Memory (DRAM).

**Expectations vs. Reality**
**Expectation**: We expected the Tiled implementation to significantly outperform the Baseline on all grid sizes due to reduced DRAM traffic.

**Observed Reality:**
1. Small Grids ($388^3$ voxels, ~39 MB):
    * Result: Performance was identical (Speedup $\approx 1.0\times$).
    * Analysis: The NVIDIA H100 has a massive 50 MB L2 Cache. The entire 39 MB scalar field fit inside the L2 cache. The "Global Memory" reads in the Baseline kernel were actually hitting the ultra-fast L2 cache, rendering the Shared Memory optimization redundant. The overhead of __syncthreads() in the tiled approach likely negated any minor gains.

### 5. Current Bottlenecks
Despite optimizations, several bottlenecks remain:
1. **Atomic Contention**: Both kernels use atomicAdd on a single global counter (d_vertexCounter) to allocate space for output. With millions of threads fighting for this lock, serialization occurs.
2. **Global Memory Writes**: The algorithm writes 3 vertices per triangle (Baseline). This is write-intensive.
3. **Occupancy**: The register usage per thread and shared memory requirements (in the Tiled version) limit the number of active warps per SM, potentially hiding memory latency less effectively.

### 6. Future Improvements
To further optimize the system, we propose:
* Vertex De-duplication: Use a hash map or sorting to merge shared vertices. This would reduce memory write bandwidth by a factor of ~4-6x.
* Prefix Sum (Scan) Compaction: Instead of atomicAdd, use a parallel scan algorithm (e.g., Thrust or CUB) to pre-calculate write offsets. This eliminates atomic contention entirely.
* Warp Shuffle Primitives: For the Tiled implementation, we could replace Shared Memory with Warp Shuffle instructions (__shfl_down_sync) to pass data between neighbors within a register, reducing Shared Memory pressure/bank conflicts.

## Multi-pass compaction & sizing
**The Problem: Allocation Guesswork**

In the Baseline and Tiled implementations, the output buffer size is determined by a heuristic (e.g., maxTriangles = TotalVoxels). This approach has problems:
1. **Over-allocation**: A sparse terrain might only occupy 5% of the volume, yet hundreds of megabytes is allocated for empty spaces, wasting VRAM.
2. **Buffer Overflow**: Complex geometry (e.g., high-frequency noise) can exceed the heuristic limit, causing the kernel to crash with Illegal Memory Access errors.

**The Solution: Two-Pass Algorithm**
To resolve this, a Multi-Pass Compaction strategy  that completely eliminates allocation guesswork was implemented.
1. Pass 1 (Counting):
  * A lightweight kernel extract_counting is executed.
  * This kernel computes the cubeIndex and looks up the number of triangles for each voxel but skips expensive operations like vertex interpolation and global memory writes.
  * It atomically increments a global counter to determine the exact number of triangles required.
2. Precise Allocation:
  * The host reads this exact count and allocates buffers (d_vertices, d_indices) sized to fit the data perfectly.
3. Pass 2 (Extraction):
  * For actual computation of triangles full extract_tiled kernel is run. Since the buffer size is guaranteed to be correct, the kernel writes data safely without the risk of overflow or wasted space.

**Results**

The memory savings were substantial. On a standard $388^3$ test grid, the heuristic approach allocated nearly 600 MB of VRAM to ensure safety. The Multi-Pass approach determined that only 20.71 MB was actually required, achieving a 96.46% reduction in memory footprint.
```shell
--- Benchmarking MULTIPASS (Memory Compaction) ---
  Execution Time:       0.857504 ms (Includes 2 kernels + malloc)
  Triangles Generated:  361914
  [Memory Usage] Baseline (Heuristic):   585.77 MB
  [Memory Usage] Multipass (Exact):       20.71 MB
  [Optimization] Memory Saved:           565.06 MB (96.46% reduction)
```

**The tradeoff:** This approach introduces slight latency overhead due to the second kernel launch and the intermediate cudaMalloc. However, the execution time remained extremely low (~0.85 ms), making this a highly effective optimization for memory-constrained environments (e.g., rendering large-scale worlds).


## Code Quality & Tests

### 1. Modular Architecture & Refactoring
The initial implementation provided the entire system (data generation, kernel logic, file I/O, and main driver) in a single "God file" (generator.cu). To ensure scalability, maintainability,  codebase was refactored into a modular "separation of concerns" architecture.
* **Kernels** (src/kernels/): Contains the GPU logic. We separated the math helpers (mc_math.cuh) from the actual kernel implementations (mc_kernels.cu and terrain_gen.cu). This allows us to reuse core math functions across different optimization versions (Baseline vs. Tiled).
* **Components** (src/components/): Encapsulates host-side logic such as the Grid3D class for CPU-side generation and the lookup table management (mc_tables.cu).
* **Common** (src/common/): Defines shared data structures like MarchingCubesParams to ensure a strict contract between Host and Device code.
* **Driver** (src/main.cpp): A lightweight orchestrator that parses arguments, manages the benchmarking loop, and handles high-level execution flow. This is main file for demonstration and should be the smallest.

### 2. Universal Benchmarking Harness
To perform a fair and comprehensive performance study, a generic benchmarking function benchmarkKernel in main.cpp was developed.
* **Polymorphism**: It utilizes std::function to accept any kernel wrapper as an argument. This allowed us to benchmark the "Baseline" and "Tiled" kernels side-by-side using the exact same input data and memory allocation logic.
* **Automated Metrics**: The harness automatically handles Warm-up, timing and validation.

### 3. Robust Error Handling
Raw CUDA calls with a strict CHECK_CUDA macro wrapper.
* **Problem**: Standard CUDA calls fail silently (returning an error code that is often ignored), leading to confusing segmentation faults later in execution.
* **Solution**: The macro checks every allocation, copy, and kernel launch. If an error occurs (e.g., cudaErrorMemoryAllocation), it immediately prints the specific error string and line number, and terminates the program safely. This was critical in diagnosing buffer overflows during large-scale grid generation.

### 4. Testing & Validation
To ensure the correctness of the implementation and facilitate safe refactoring,  a comprehensive testing suite using GoogleTest was integrated. The testing infrastructure was designed to verify both individual components and the end-to-end correctness of the isosurface extraction.
* **Unit Tests (tests/test_helpers.cpp)**:
  * Unit tests for CPU-side helper classes, specifically Grid3D.
  * These tests verify memory management, correct 3D-to-1D index mapping, and data continuity, ensuring that the scalar field generation logic is robust before it reaches the GPU.
* **Kernel Comparison Tests (tests/test_comparison.cu)**:
  * A critical validation step involves comparing the output of the Baseline kernel against the Tiled kernel.
  * Since parallel execution order is non-deterministic, the resulting triangle arrays may list the same triangles in different orders. To solve this, we implemented a custom comparison harness that:
    1. Canonicalizes triangles (sorts vertices internally to handle winding order).
    2. Inserts all triangles into a std::set to abstract away array order.
    3. Asserts that both kernels produce mathematically identical geometry (within floating-point tolerance).
* **Integration with Build System**:
  * **CMakeLists.txt** was modified to fetch GoogleTest automatically via FetchContent, allowing the tests to be built and run on any machine without manual dependency installation.
  * A dedicated **make test target** was added to the Makefile, enabling one-command execution of the entire test suite.
  * **Refactoring Safety**: This test suite provided the confidence to optimize memory access patterns (e.g., Tiled Shared Memory) by proving that optimizations did not alter the visual output or geometric accuracy of the mesh.

## 6. Command-Line Interface (CLI) & Configuration
To facilitate performance testing across different scales without recompiling, a simple parameter system was added.

### Main Entry Point
The src/main.cpp file serves as the central orchestrator for the application. Its primary responsibilities are:
* **Initialization**: setting up the CUDA context and uploading static lookup tables to the GPU.
* **Workflow Orchestration**: running the terrain generation, executing benchmarks for different kernel versions (Baseline, Tiled, Multipass), and exporting the final mesh.

### Scalable Grid Generation
We implemented a CLI argument to control the problem size dynamically. The program accepts an integer argument <extra_expansions> which determines the resolution of the generated scalar field.
* Usage: ./generator [expansions]
* Mechanism: The generate_terrain_gpu function takes this argument and iteratively expands the grid.
* ./generator 0 creates a 388³ grid (~39 MB), fitting entirely within the L2 cache of modern GPUs.
* ./generator 1 creates a 772³ grid (~300 MB), forcing main memory access and allowing us to stress-test the Tiled implementation.

### Extensible Parameter Struct
To maintain clean kernel signatures and allow for easy future extensions, we introduced the MarchingCubesParams structure.
* **Encapsulation**: Instead of passing 15+ individual arguments (pointers, dimensions, counters) to every kernel, we pack them into a single struct.
* **Future-Proofing**: This design allows us to add new parameters (e.g., isovalue thresholds, color buffers) by modifying the struct definition without breaking the function signatures of existing kernels or the benchmarking harness.