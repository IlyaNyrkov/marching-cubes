build_generator:
	cd build && cmake .. -DBUILD_VIEWER=OFF && make -j

BUILD_DIR = build

run_generator_gpu:
	srun --gres=gpu:nvidia:1 --time=00:30:00 --chdir=$(BUILD_DIR) ./generator

run_generator_gpu_exclusive:
	srun --gres=gpu:nvidia:1 --exclusive --time=00:30:00 --chdir=$(BUILD_DIR) ./generator $(N)

run_generator_gpu:
	srun --gres=gpu:nvidia:1 --time=00:30:00 --chdir=$(BUILD_DIR) ./generator $(N)

# For local testing
run_generator_local:
	cd $(BUILD_DIR) && ./generator

run_tests:
	@mkdir -p build
	@cd build && cmake .. -DBUILD_TESTS=ON -DBUILD_VIEWER=OFF && make -j run_tests
	@./build/run_tests