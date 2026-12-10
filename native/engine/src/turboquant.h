#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "governor.h"

namespace lokahi {

// CPU reference for a signed Walsh–Hadamard rotation and a one-bit residual sketch.
// Packed rows are little-endian: float32 norm, b-bit codes, and for keys
// float32 residual norm followed by one sign bit per coordinate.
class TurboQuant {
 public:
  struct Query {
    InferenceVector<double> rotated;
    InferenceVector<double> projected;
  };

  TurboQuant(size_t width, int bits, uint64_t seed, bool orthogonal_sketch = false);
  size_t value_bytes() const { return 4 + width_ * bits_ / 8; }
  size_t key_bytes() const { return value_bytes() + 4 + width_ / 8; }
  std::span<const double> centroids() const { return centers_; }
  std::span<const double> rotation_signs() const { return signs_; }
  std::span<const double> residual_projection() const;
  // Centroids, rotation signs, then the transposed float32 residual matrix.
  size_t metal_table_floats() const { return centers_.size() + width_ + width_ * width_; }
  void write_metal_table(std::span<float> output) const;

  void pack(std::span<const uint16_t> input, bool key, std::span<std::byte> output,
            std::span<const uint16_t> center = {}) const;
  Query prepare_query(std::span<const float> query) const;
  double key_dot(const Query& query, std::span<const std::byte> key) const;
  // A key row's leading bytes are also a valid MSE value row.
  void decode_value(std::span<const std::byte> row, std::span<float> output) const;
  void decode_value(std::span<const std::byte> row, std::span<float> output, std::span<double> scratch) const;

 private:
  void rotate(std::span<double> row, bool inverse) const;
  InferenceVector<double> project(std::span<const double> row) const;

  size_t width_;
  int bits_;
  InferenceVector<double> centers_;
  InferenceVector<double> cuts_;
  InferenceVector<double> signs_;
  struct Sketch;
  std::shared_ptr<Sketch> sketch_;
};

}  // namespace lokahi
