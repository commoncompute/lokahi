#include "glm_ocr_vision.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>

#if defined(__APPLE__)
#if __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ >= 130300
#define ACCELERATE_NEW_LAPACK 1
#endif
#include <Accelerate/Accelerate.h>
#endif

#include "common.h"
#include "thread_pool.h"
#include "vision_kernels.h"

namespace lokahi {

bool is_glm_ocr_vision(const Json& config) {
  const Json* vision = config.find("vision_config");
  return config.string_or("model_type", "") == "glm_ocr" && vision != nullptr &&
         vision->string_or("model_type", "") == "glm_ocr_vision";
}

namespace {

using vision::add_rows;
using vision::dense_view;
using vision::rms_norm;
using vision::vector_of;

int dimension(const Json& config, const char* key, int fallback = 0) {
  const auto value = config.int_or(key, fallback);
  LK_CHECK(value > 0 && value <= std::numeric_limits<int>::max(), std::string("glm_ocr vision: invalid ") + key);
  return static_cast<int>(value);
}

struct Projection {
  Linear weight;
  std::vector<float> bias;

  void apply(const float* x, int64_t n, float* y, ThreadPool& pool) const {
#if defined(__APPLE__)
    if (n >= 32 && n <= std::numeric_limits<int>::max() &&
        weight.rows <= std::numeric_limits<int>::max() && weight.cols <= std::numeric_limits<int>::max()) {
      apply_accelerate(x, static_cast<int>(n), y, pool);
    } else
#endif
    {
      matmul(weight, x, n, y, pool);
    }
    if (!bias.empty()) add_rows(y, bias, n);
  }

#if defined(__APPLE__)
 private:
  void apply_accelerate(const float* x, int n, float* y, ThreadPool& pool) const {
    const int rows = static_cast<int>(weight.rows);
    const int cols = static_cast<int>(weight.cols);
    // Weight tiles are dequantized once per projection. Keep the extra
    // scratch near 1 MiB and write each tile into the strided output.
    constexpr int scratch_floats = (1 << 20) / sizeof(float);
    const int tile = std::clamp(scratch_floats / cols, 1, std::min(rows, 128));
    std::vector<float> weights(static_cast<size_t>(tile) * cols);
    for (int64_t first = 0; first < rows; first += tile) {
      const int count = static_cast<int>(std::min<int64_t>(tile, rows - first));
      pool.parallel_for(static_cast<size_t>(count), [&](size_t begin, size_t end) {
        for (size_t row = begin; row < end; ++row) {
          dequantize_row(weight, first + static_cast<int64_t>(row), weights.data() + row * cols);
        }
      }, 8);
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, count, cols, 1.0f, x, cols,
                  weights.data(), cols, 0.0f, y + first, rows);
    }
  }
#endif
};

struct GatedMlp {
  Projection gate, up, down;

  void apply(const float* x, int64_t n, float* y, ThreadPool& pool) const {
    // Limit the largest temporary buffers to a tile of patch rows.
    constexpr int64_t tile = 64;
    const int64_t inter = gate.weight.rows;
    std::vector<float> g(static_cast<size_t>(std::min(tile, n) * inter)), u(g.size());
    for (int64_t start = 0; start < n; start += tile) {
      const int64_t count = std::min(tile, n - start);
      const float* in = x + start * gate.weight.cols;
      gate.apply(in, count, g.data(), pool);
      up.apply(in, count, u.data(), pool);
      for (int64_t i = 0; i < count * inter; ++i) g[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
      down.apply(g.data(), count, y + start * down.weight.rows, pool);
    }
  }
};

#if defined(__APPLE__)
constexpr int kAttentionScratchFloats = (1 << 20) / sizeof(float);

void attend_tiled(const float* qkv, int patches, int hidden, int heads, float* out) {
  const int head_dim = hidden / heads;
  const int stride = 3 * hidden;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const int tile = std::min(64, kAttentionScratchFloats / patches);
  std::vector<float> scores(static_cast<size_t>(tile) * patches);
  std::vector<float> exp_scores(static_cast<size_t>(patches));
  for (int head = 0; head < heads; ++head) {
    const int offset = head * head_dim;
    const float* keys = qkv + hidden + offset;
    const float* values = qkv + 2 * hidden + offset;
    for (int first = 0; first < patches; first += tile) {
      const int rows = std::min(tile, patches - first);
      const float* queries = qkv + static_cast<size_t>(first) * stride + offset;
      // Score only a tile of query rows. The keys and values are strided
      // views of the fused projection's [patch, Q/K/V, hidden] buffer.
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, patches, head_dim, scale,
                  queries, stride, keys, stride, 0.0f, scores.data(), patches);
      for (int row = 0; row < rows; ++row) {
        float* logits = scores.data() + static_cast<size_t>(row) * patches;
        float peak;
        vDSP_maxv(logits, 1, &peak, patches);
        const float shift = -peak;
        vDSP_vsadd(logits, 1, &shift, logits, 1, patches);
        vvexpf(exp_scores.data(), logits, &patches);
        float total;
        vDSP_sve(exp_scores.data(), 1, &total, patches);
        const float inverse = 1.0f / total;
        vDSP_vsmul(exp_scores.data(), 1, &inverse, logits, 1, patches);
      }
      float* target = out + static_cast<size_t>(first) * hidden + offset;
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, head_dim, patches, 1.0f,
                  scores.data(), patches, values, stride, 0.0f, target, hidden);
    }
  }
}
#endif

void attend_full_image(const float* qkv, int64_t patches, int hidden, int heads, float* out, ThreadPool& pool) {
#if defined(__APPLE__)
  // Keep the score tile at or below 1 MiB even for unusually wide grids.
  if (patches >= 32 && patches <= kAttentionScratchFloats && hidden <= std::numeric_limits<int>::max() / 3) {
    attend_tiled(qkv, static_cast<int>(patches), hidden, heads, out);
    return;
  }
#endif
  const int head_dim = hidden / heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  std::vector<int> keys(static_cast<size_t>(patches));
  std::iota(keys.begin(), keys.end(), 0);
  pool.parallel_for(static_cast<size_t>(patches * heads), [&](size_t begin, size_t end) {
    std::vector<float> scores(static_cast<size_t>(patches));
    for (size_t i = begin; i < end; ++i) {
      const int64_t row = static_cast<int64_t>(i) / heads;
      const int64_t head = static_cast<int64_t>(i) % heads;
      vision::attend_patch_head(qkv, hidden, head_dim, row, head, keys, scale, scores,
                                out + row * hidden + head * head_dim);
    }
  });
}

struct Block {
  Projection qkv, output;
  GatedMlp mlp;
  std::vector<float> norm1, norm2, q_norm, k_norm;
};

class GlmOcrVisionCpu final : public VisionEncoder {
 public:
  GlmOcrVisionCpu(const std::string& directory, const Json& config, unsigned threads);

  const char* backend() const override { return "cpu"; }
  int image_token_id() const override { return image_token_; }
  int text_hidden_size() const override { return output_; }
  std::pair<int, int> target_size(int width, int height) const override;
  int tokens_for(int width, int height) const override {
    const auto [rows, cols] = token_grid(width, height);
    return rows * cols;
  }
  std::pair<int, int> token_grid(int width, int height) const override;
  std::vector<float> encode(const Image& image) override;

 private:
  void read_processor(const std::string& directory);
  Projection projection(const Json& config, const std::string& name, int64_t rows, int64_t cols, bool bias) const;
  GatedMlp mlp(const Json& config, const std::string& prefix, int hidden, int64_t intermediate, bool bias) const;

  Checkpoint checkpoint_;
  ThreadPool pool_;
  int hidden_, output_, heads_, head_dim_, patch_, temporal_, merge_, factor_, image_token_;
  int64_t min_pixels_, max_pixels_;
  float eps_, scale_, mean_[3], stddev_[3];
  std::vector<float> patch_weights_, downsample_weights_;
  Projection patch_embed_, downsample_, merger_proj_;
  std::vector<Block> blocks_;
  std::vector<float> post_norm_, projection_norm_, projection_bias_;
  GatedMlp merger_mlp_;
};

GlmOcrVisionCpu::GlmOcrVisionCpu(const std::string& directory, const Json& config, unsigned threads)
    : checkpoint_(Checkpoint::open_directory(directory)), pool_(threads) {
  const Json& vision = config.at("vision_config");
  hidden_ = dimension(vision, "hidden_size");
  output_ = dimension(vision, "out_hidden_size");
  heads_ = dimension(vision, "num_heads");
  head_dim_ = hidden_ / heads_;
  patch_ = dimension(vision, "patch_size", 14);
  temporal_ = dimension(vision, "temporal_patch_size", 2);
  merge_ = dimension(vision, "spatial_merge_size", 2);
  const int depth = dimension(vision, "depth");
  const int intermediate = dimension(vision, "intermediate_size");
  const Json& text = config.at("text_config");
  image_token_ = static_cast<int>(config.at("image_token_id").as_int());
  eps_ = static_cast<float>(vision.number_or("rms_norm_eps", 1e-5));
  LK_CHECK(head_dim_ > 0 && hidden_ % heads_ == 0 && head_dim_ % 4 == 0,
           "glm_ocr vision: head_dim must be a positive multiple of four");
  LK_CHECK(output_ == dimension(text, "hidden_size") && image_token_ >= 0 &&
               image_token_ < dimension(text, "vocab_size"),
           "glm_ocr vision: projector width or image token does not match text_config");
  LK_CHECK(dimension(vision, "in_channels", 3) == 3 && vision.string_or("hidden_act", "silu") == "silu" &&
               std::isfinite(eps_) && eps_ > 0 && int64_t{patch_} * merge_ <= std::numeric_limits<int>::max(),
           "glm_ocr vision: unsupported patch, activation or normalization geometry");
  factor_ = patch_ * merge_;
  read_processor(directory);
  const Json* attention_bias = vision.find("attention_bias");
  const bool biased = attention_bias == nullptr || attention_bias->as_bool();

  const std::string tower = checkpoint_.contains("vision_tower.patch_embed.proj.weight") ? "vision_tower"
                            : checkpoint_.contains("model.visual.patch_embed.proj.weight") ? "model.visual" : "visual";
  const std::string patch_name = tower + ".patch_embed.proj";
  patch_weights_ = vision::still_patch_weights(checkpoint_, patch_name + ".weight", hidden_, patch_, temporal_);
  patch_embed_ = {dense_view(patch_name, patch_weights_, hidden_, int64_t{3} * patch_ * patch_),
                  vector_of(checkpoint_, patch_name + ".bias", hidden_)};

  const std::string down = tower + ".downsample";
  const TensorView& conv = checkpoint_.get(down + ".weight");
  const std::vector<int64_t> mlx = {output_, merge_, merge_, hidden_}, torch = {output_, hidden_, merge_, merge_};
  LK_CHECK((conv.shape == mlx || conv.shape == torch) && mlx != torch, down + ": unexpected or ambiguous shape");
  const int64_t cells = int64_t{merge_} * merge_;
  const int64_t flattened = cells * hidden_;
  auto weights = vector_of(checkpoint_, down + ".weight", int64_t{output_} * flattened);
  if (conv.shape == torch) {
    downsample_weights_.resize(weights.size());
    for (int o = 0; o < output_; ++o) {
      for (int64_t cell = 0; cell < cells; ++cell) {
        for (int h = 0; h < hidden_; ++h) {
          downsample_weights_[static_cast<size_t>((o * cells + cell) * hidden_ + h)] =
              weights[static_cast<size_t>((int64_t{o} * hidden_ + h) * cells + cell)];
        }
      }
    }
  } else {
    downsample_weights_ = std::move(weights);
  }
  downsample_ = {dense_view(down, downsample_weights_, output_, flattened),
                 vector_of(checkpoint_, down + ".bias", output_)};

  blocks_.reserve(static_cast<size_t>(depth));
  for (int i = 0; i < depth; ++i) {
    const std::string name = tower + ".blocks." + std::to_string(i);
    blocks_.push_back({
        projection(config, name + ".attn.qkv", int64_t{3} * hidden_, hidden_, biased),
        projection(config, name + ".attn.proj", hidden_, hidden_, biased),
        mlp(config, name + ".mlp", hidden_, intermediate, biased),
        vector_of(checkpoint_, name + ".norm1.weight", hidden_),
        vector_of(checkpoint_, name + ".norm2.weight", hidden_),
        vector_of(checkpoint_, name + ".attn.q_norm.weight", head_dim_),
        vector_of(checkpoint_, name + ".attn.k_norm.weight", head_dim_),
    });
  }
  post_norm_ = vector_of(checkpoint_, tower + ".post_layernorm.weight", hidden_);
  const std::string merger = tower + ".merger";
  merger_proj_ = projection(config, merger + ".proj", output_, output_, false);
  projection_norm_ = vector_of(checkpoint_, merger + ".post_projection_norm.weight", output_);
  projection_bias_ = vector_of(checkpoint_, merger + ".post_projection_norm.bias", output_);
  merger_mlp_ = mlp(config, merger, output_, int64_t{3} * output_, false);
}

void GlmOcrVisionCpu::read_processor(const std::string& directory) {
  const Json settings = Json::parse(read_text_file(directory + "/preprocessor_config.json"));
  const std::string override_path = directory + "/processor_config.json";
  const Json processor = std::ifstream(override_path).good() ? Json::parse(read_text_file(override_path)) : Json{};
  const Json* overrides = processor.find("image_processor");
  auto setting = [&](const char* key) { return vision::processor_setting(settings, overrides, key); };
  for (const auto& [key, geometry] : {std::pair{"patch_size", patch_}, std::pair{"temporal_patch_size", temporal_},
                                    std::pair{"merge_size", merge_}}) {
    const Json* value = setting(key);
    LK_CHECK(value == nullptr || value->as_int() == geometry,
             std::string("glm_ocr vision: processor does not match ") + key);
  }
  const Json* size = setting("size");
  min_pixels_ = size == nullptr ? 112 * 112 : size->int_or("shortest_edge", 112 * 112);
  // The GLM processor budgets pixels across both repeated temporal frames.
  max_pixels_ = size == nullptr ? 9633792 : size->int_or("longest_edge", 9633792);
  LK_CHECK(min_pixels_ > 0 && max_pixels_ >= min_pixels_ && max_pixels_ / temporal_ <= std::numeric_limits<int>::max(),
           "glm_ocr vision: invalid processor pixel range");
  vision::read_clip_normalization(settings, "glm_ocr vision", scale_, mean_, stddev_, overrides);
  LK_CHECK(std::isfinite(scale_) && std::all_of(stddev_, stddev_ + 3, [](float s) { return std::isfinite(s) && s > 0; }) &&
               std::all_of(mean_, mean_ + 3, [](float m) { return std::isfinite(m); }),
           "glm_ocr vision: invalid RGB normalization");
}

Projection GlmOcrVisionCpu::projection(const Json& config, const std::string& name, int64_t rows, int64_t cols,
                                      bool bias) const {
  Linear weight = bind_linear(checkpoint_, config, name, name);
  LK_CHECK(weight.rows == rows && weight.cols == cols, name + ": unexpected shape");
  LK_CHECK(checkpoint_.contains(name + ".bias") == bias, name + ": unexpected bias configuration");
  return {std::move(weight), bias ? vector_of(checkpoint_, name + ".bias", rows) : std::vector<float>{}};
}

GatedMlp GlmOcrVisionCpu::mlp(const Json& config, const std::string& prefix, int hidden, int64_t intermediate,
                             bool bias) const {
  return {projection(config, prefix + ".gate_proj", intermediate, hidden, bias),
          projection(config, prefix + ".up_proj", intermediate, hidden, bias),
          projection(config, prefix + ".down_proj", hidden, intermediate, bias)};
}

std::pair<int, int> GlmOcrVisionCpu::target_size(int width, int height) const {
  LK_CHECK(width > 0 && height > 0, "glm_ocr vision: empty image");
  const double factor = factor_;
  double w = width, h = height;
  if (std::min(w, h) < factor) {
    const double up = factor / std::min(w, h);
    w = std::floor(w * up);
    h = std::floor(h * up);
  }
  LK_CHECK(std::max(w, h) / std::min(w, h) <= 200, "glm_ocr vision: the image's aspect ratio exceeds 200");
  double rounded_w = std::nearbyint(w / factor) * factor;
  double rounded_h = std::nearbyint(h / factor) * factor;
  const double rounded_pixels = temporal_ * rounded_w * rounded_h;
  const double pixels = temporal_ * w * h;
  if (rounded_pixels > max_pixels_) {
    const double scale = std::sqrt(pixels / max_pixels_);
    rounded_h = std::max(factor, std::floor(h / scale / factor) * factor);
    rounded_w = std::max(factor, std::floor(w / scale / factor) * factor);
  } else if (rounded_pixels < min_pixels_) {
    const double scale = std::sqrt(min_pixels_ / pixels);
    rounded_h = std::ceil(h * scale / factor) * factor;
    rounded_w = std::ceil(w * scale / factor) * factor;
  }
  LK_CHECK(rounded_w <= std::numeric_limits<int>::max() && rounded_h <= std::numeric_limits<int>::max(),
           "glm_ocr vision: resized image does not fit");
  return {static_cast<int>(rounded_w), static_cast<int>(rounded_h)};
}

std::pair<int, int> GlmOcrVisionCpu::token_grid(int width, int height) const {
  LK_CHECK(width > 0 && height > 0 && width % factor_ == 0 && height % factor_ == 0,
           "glm_ocr vision: resize the image to multiples of " + std::to_string(factor_));
  const int64_t area = int64_t{width} * height;
  LK_CHECK(area <= max_pixels_ / temporal_ && area >= (min_pixels_ - 1) / temporal_ + 1,
           "glm_ocr vision: resize the image within the processor's pixel range");
  return {height / factor_, width / factor_};
}

std::vector<float> GlmOcrVisionCpu::encode(const Image& image) {
  const auto [token_rows, token_cols] = token_grid(image.width, image.height);
  LK_CHECK(image.rgb.size() == static_cast<size_t>(image.height) * image.width * 3,
           "glm_ocr vision: RGB byte count does not match image shape");
  const int rows = token_rows * merge_, cols = token_cols * merge_;
  const int64_t n = int64_t{rows} * cols, count = int64_t{token_rows} * token_cols, h = hidden_, d = head_dim_;
  const size_t hidden_size = static_cast<size_t>(n * h);
  std::vector<float> x(hidden_size), normalized(hidden_size), qkv(3 * hidden_size), attention(hidden_size),
      residual(hidden_size), cosine(static_cast<size_t>(n * d / 2)), sine(cosine.size());
  patch_embed_.apply(vision::rgb_patch_rows(image, patch_, merge_, scale_, mean_, stddev_).data(), n, x.data(), pool_);
  vision::axial_rope_tables(rows, cols, merge_, head_dim_, cosine.data(), sine.data());

  auto norm_rows = [&](const std::vector<float>& weight, float* out) {
    for (int64_t t = 0; t < n; ++t) rms_norm(x.data() + t * h, weight.data(), h, eps_, out + t * h);
  };
  auto add_residual = [&] {
    for (size_t i = 0; i < x.size(); ++i) x[i] += residual[i];
  };

  for (const Block& block : blocks_) {
    norm_rows(block.norm1, normalized.data());
    block.qkv.apply(normalized.data(), n, qkv.data(), pool_);
    for (int64_t t = 0; t < n; ++t) {
      for (int part = 0; part < 2; ++part) {
        const float* weight = part == 0 ? block.q_norm.data() : block.k_norm.data();
        for (int head = 0; head < heads_; ++head) {
          float* qk = qkv.data() + (t * 3 + part) * h + head * d;
          rms_norm(qk, weight, d, eps_, qk);
          vision::rotate_halves(qk, cosine.data() + t * d / 2, sine.data() + t * d / 2, d / 2);
        }
      }
    }
    attend_full_image(qkv.data(), n, hidden_, heads_, attention.data(), pool_);
    block.output.apply(attention.data(), n, residual.data(), pool_);
    add_residual();
    norm_rows(block.norm2, normalized.data());
    block.mlp.apply(normalized.data(), n, residual.data(), pool_);
    add_residual();
  }

  norm_rows(post_norm_, x.data());
  std::vector<float> downsampled(static_cast<size_t>(count * output_)), projected(downsampled.size());
  // Each square's patch rows are consecutive, so flattening them matches
  // the downsampler's [merge row, merge column, channels] kernel order.
  downsample_.apply(x.data(), count, downsampled.data(), pool_);
  merger_proj_.apply(downsampled.data(), count, projected.data(), pool_);
  constexpr float inv_root_two = 0.7071067811865475f;
  for (int64_t t = 0; t < count; ++t) {
    float* row = projected.data() + t * output_;
    vision::layer_norm(row, projection_norm_, projection_bias_, output_, 1e-5f, row);
    for (int i = 0; i < output_; ++i) row[i] *= 0.5f * (1.0f + std::erf(row[i] * inv_root_two));
  }
  merger_mlp_.apply(projected.data(), count, downsampled.data(), pool_);
  return downsampled;
}

}  // namespace

std::unique_ptr<VisionEncoder> make_glm_ocr_vision_cpu(const std::string& directory, const Json& config,
                                                     unsigned threads) {
  return std::make_unique<GlmOcrVisionCpu>(directory, config, threads);
}

}  // namespace lokahi
