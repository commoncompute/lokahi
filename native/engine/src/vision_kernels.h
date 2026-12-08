// CPU helpers shared by the vision encoders (internal).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "common.h"
#include "quant.h"
#include "safetensors.h"
#include "vision.h"

namespace lokahi::vision {

// LayerNorm with mean and variance in double, as the oracles compute them.
inline void layer_norm(const float* x, const std::vector<float>& weight, const std::vector<float>& bias, int64_t size,
                       float eps, float* out) {
  double mean = 0.0;
  for (int64_t i = 0; i < size; ++i) mean += x[i];
  mean /= static_cast<double>(size);
  double var = 0.0;
  for (int64_t i = 0; i < size; ++i) var += (x[i] - mean) * (x[i] - mean);
  const double inv = 1.0 / std::sqrt(var / static_cast<double>(size) + eps);
  for (int64_t i = 0; i < size; ++i) {
    out[i] = static_cast<float>((x[i] - mean) * inv) * weight[static_cast<size_t>(i)] + bias[static_cast<size_t>(i)];
  }
}

// RMSNorm times `weight` (nullptr: no scale), the mean square in double.
inline void rms_norm(const float* x, const float* weight, int64_t size, float eps, float* out) {
  double squares = 0.0;
  for (int64_t i = 0; i < size; ++i) squares += static_cast<double>(x[i]) * x[i];
  const float inv = static_cast<float>(1.0 / std::sqrt(squares / static_cast<double>(size) + eps));
  for (int64_t i = 0; i < size; ++i) out[i] = x[i] * inv * (weight != nullptr ? weight[i] : 1.0f);
}

inline float gelu_tanh(float x) {
  const float k = 0.7978845608028654f;  // sqrt(2 / pi)
  return 0.5f * x * (1.0f + std::tanh(k * (x + 0.044715f * x * x * x)));
}

inline void add_rows(float* x, const std::vector<float>& bias, int64_t n) {
  const size_t width = bias.size();
  for (int64_t t = 0; t < n; ++t) {
    for (size_t i = 0; i < width; ++i) x[static_cast<size_t>(t) * width + i] += bias[i];
  }
}

// A float32 [rows, cols] Linear over `data`.
inline Linear dense_view(const std::string& name, const std::vector<float>& data, int64_t rows, int64_t cols) {
  Linear linear;
  linear.name = name;
  linear.rows = rows;
  linear.cols = cols;
  linear.dense = data.data();
  linear.dense_dtype = DType::F32;
  return linear;
}

inline std::vector<float> vector_of(const Checkpoint& checkpoint, const std::string& name, int64_t size) {
  std::vector<float> out(static_cast<size_t>(size));
  load_vector(checkpoint, name, size, out.data());
  return out;
}

inline const Json* processor_setting(const Json& settings, const Json* overrides, const char* key) {
  if (overrides != nullptr) {
    if (const Json* value = overrides->find(key); value != nullptr) return value;
  }
  return settings.find(key);
}

inline void read_clip_normalization(const Json& settings, const std::string& name, float& scale,
                                     float (&mean)[3], float (&stddev)[3], const Json* overrides = nullptr) {
  const Json* rescale = processor_setting(settings, overrides, "do_rescale");
  const Json* factor = processor_setting(settings, overrides, "rescale_factor");
  scale = rescale != nullptr && rescale->is_bool() && !rescale->as_bool()
              ? 1.0f : static_cast<float>(factor != nullptr && factor->is_number() ? factor->as_number() : 1.0 / 255.0);
  const Json* normalize = processor_setting(settings, overrides, "do_normalize");
  if (normalize != nullptr && normalize->is_bool() && !normalize->as_bool()) {
    std::fill_n(mean, 3, 0.0f);
    std::fill_n(stddev, 3, 1.0f);
    return;
  }
  const float clip_mean[] = {0.48145466f, 0.4578275f, 0.40821073f};
  const float clip_std[] = {0.26862954f, 0.26130258f, 0.27577711f};
  std::copy_n(clip_mean, 3, mean);
  std::copy_n(clip_std, 3, stddev);
  for (const auto& [key, dest] : {std::pair{"image_mean", mean}, std::pair{"image_std", stddev}}) {
    const Json* values = processor_setting(settings, overrides, key);
    if (values == nullptr || values->is_null()) continue;
    LK_CHECK(values->is_array() && values->as_array().size() == 3, name + ": " + key + " must have 3 values");
    for (int ch = 0; ch < 3; ++ch) dest[ch] = static_cast<float>(values->as_array()[static_cast<size_t>(ch)].as_number());
  }
}

// A still image fills each temporal slot with the same patch. Fold the
// Conv3d time axis into a single [out, C * patch * patch] projection.
inline std::vector<float> still_patch_weights(const Checkpoint& ck, const std::string& name, int64_t hidden,
                                              int64_t patch, int64_t frames) {
  const TensorView& tensor = ck.get(name);
  const std::vector<int64_t> torch = {hidden, 3, frames, patch, patch};
  const std::vector<int64_t> mlx = {hidden, frames, patch, patch, 3};
  LK_CHECK(tensor.shape == torch || tensor.shape == mlx, name + ": unexpected shape");
  LK_CHECK(torch != mlx, name + ": the kernel's layout is ambiguous");
  const bool channels_last = tensor.shape == mlx;
  const auto raw = vector_of(ck, name, hidden * 3 * frames * patch * patch);
  std::vector<float> weights(static_cast<size_t>(hidden * 3 * patch * patch));
  for (int64_t o = 0; o < hidden; ++o) {
    for (int64_t ch = 0; ch < 3; ++ch) {
      for (int64_t y = 0; y < patch; ++y) {
        for (int64_t x = 0; x < patch; ++x) {
          double sum = 0.0;
          for (int64_t f = 0; f < frames; ++f) {
            const int64_t index = channels_last ? (((o * frames + f) * patch + y) * patch + x) * 3 + ch
                                                : (((o * 3 + ch) * frames + f) * patch + y) * patch + x;
            sum += raw[static_cast<size_t>(index)];
          }
          weights[static_cast<size_t>(((o * 3 + ch) * patch + y) * patch + x)] = static_cast<float>(sum);
        }
      }
    }
  }
  return weights;
}

// Patches within each spatial merge cell are consecutive in row-major order.
inline std::pair<int, int> merged_patch_position(int index, int cols, int merge) {
  const int square = merge * merge, block = index / square, within = index % square;
  const int blocks_per_row = cols / merge;
  return {block / blocks_per_row * merge + within / merge, block % blocks_per_row * merge + within % merge};
}

inline std::vector<float> rgb_patch_rows(const Image& image, int patch, int merge, float rescale,
                                         const float (&mean)[3], const float (&stddev)[3]) {
  const int rows = image.height / patch, cols = image.width / patch, width = 3 * patch * patch;
  std::vector<float> out(static_cast<size_t>(rows) * cols * width);
  for (int index = 0; index < rows * cols; ++index) {
    const auto [gy, gx] = merged_patch_position(index, cols, merge);
    float* row = out.data() + static_cast<size_t>(index) * width;
    for (int ch = 0; ch < 3; ++ch) {
      for (int ky = 0; ky < patch; ++ky) {
        for (int kx = 0; kx < patch; ++kx) {
          const uint8_t value = image.rgb[(static_cast<size_t>(gy * patch + ky) * image.width + gx * patch + kx) * 3 + ch];
          row[(ch * patch + ky) * patch + kx] = (static_cast<float>(value) * rescale - mean[ch]) / stddev[ch];
        }
      }
    }
  }
  return out;
}

inline void axial_rope_tables(int rows, int cols, int merge, int head_dim, float* cosine, float* sine) {
  const int quarter = head_dim / 4, half = head_dim / 2;
  std::vector<double> inv_freq(static_cast<size_t>(quarter));
  for (int i = 0; i < quarter; ++i) inv_freq[static_cast<size_t>(i)] = 1.0 / std::pow(10000.0, 2.0 * i / half);
  for (int t = 0; t < rows * cols; ++t) {
    const auto [row, col] = merged_patch_position(t, cols, merge);
    for (int i = 0; i < half; ++i) {
      const double angle = (i < quarter ? row : col) * inv_freq[static_cast<size_t>(i % quarter)];
      const size_t index = static_cast<size_t>(t) * half + i;
      cosine[index] = static_cast<float>(std::cos(angle));
      sine[index] = static_cast<float>(std::sin(angle));
    }
  }
}

inline void rotate_halves(float* head, const float* cosine, const float* sine, int64_t half) {
  for (int64_t i = 0; i < half; ++i) {
    const float a = head[i], b = head[i + half];
    head[i] = a * cosine[i] - b * sine[i];
    head[i + half] = b * cosine[i] + a * sine[i];
  }
}

// Bidirectional attention for one patch and head in a [tokens, 3, hidden]
// buffer. Scratch holds the permitted keys for this query only.
inline void attend_patch_head(const float* qkv, int64_t hidden, int64_t head_dim, int64_t token, int64_t head,
                              std::span<const int> keys, float scale, std::span<float> scores, float* out) {
  const float* q = qkv + token * 3 * hidden + head * head_dim;
  float max_score = -std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < keys.size(); ++i) {
    const float* k = qkv + (int64_t{keys[i]} * 3 + 1) * hidden + head * head_dim;
    float dot = 0.0f;
    for (int64_t d = 0; d < head_dim; ++d) dot += q[d] * k[d];
    scores[i] = dot * scale;
    max_score = std::max(max_score, scores[i]);
  }
  float denom = 0.0f;
  for (size_t i = 0; i < keys.size(); ++i) {
    scores[i] = std::exp(scores[i] - max_score);
    denom += scores[i];
  }
  std::fill(out, out + head_dim, 0.0f);
  for (size_t i = 0; i < keys.size(); ++i) {
    const float probability = scores[i] / denom;
    const float* v = qkv + (int64_t{keys[i]} * 3 + 2) * hidden + head * head_dim;
    for (int64_t d = 0; d < head_dim; ++d) out[d] += probability * v[d];
  }
}

}  // namespace lokahi::vision
