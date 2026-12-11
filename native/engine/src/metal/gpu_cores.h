// The GPU's core count and generational profile, for sizing grids and selecting
// tile / matrix kernels across Apple Silicon generations (M1 through M6+).
#pragma once

#include <algorithm>

namespace lokahi {

// AGXAccelerator's "gpu-core-count" from the IO registry (8 on an M1, 12 on
// base M6, up to 80+ on Ultra), or 8 when the registry does not say.
int gpu_core_count();

struct MetalDeviceProfile {
  int gpu_cores = 8;
  // Apple GPU family generation:
  //   7 = M1, 8 = M2, 9 = M3/M4 (Dynamic Caching + bfloat16 MMA),
  //   10 = M5 (Metal 4 TensorOps + 1st-gen GPU Neural Accelerators),
  //   11 = M6 (2nm N2 + 2nd-gen per-core GPU Neural Accelerators).
  int apple_family = 7;
  bool has_dynamic_caching = false;
  bool supports_bfloat_mma = false;
  bool has_gpu_neural_accelerators = false;

  // Target resident threadgroups needed to saturate memory controllers across
  // 8-core laptops through 80-core workstation Ultra chips.
  int min_resident_tgs() const { return std::max(32, gpu_cores * 4); }
};

}  // namespace lokahi
