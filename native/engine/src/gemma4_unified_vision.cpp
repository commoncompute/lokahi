// Gemma 4 Unified projects merged RGB patches directly into the text width.
#include "gemma4_vision.h"

#include <cmath>
#include <filesystem>
#include <limits>

#include "common.h"
#include "thread_pool.h"
#include "vision_kernels.h"

namespace lokahi {

bool is_gemma4_unified_vision(const Json& config) {
  const auto* v = config.find("vision_config");
  return v && v->is_object() && v->string_or("model_type", "") == "gemma4_unified_vision" &&
         config.find("image_token_id");
}

namespace {

struct LayerNorm {
  std::vector<float> scale, bias;
  void apply(float* row) const {
    vision::layer_norm(row, scale, bias, scale.size(), 1e-5f, row);
  }
};

class UnifiedVision final : public VisionEncoder {
 public:
  UnifiedVision(const std::string& directory, const Json& config, unsigned threads)
      : weights_(Checkpoint::open_directory(directory)), pool_(threads) {
    const auto& v = config.at("vision_config");
    auto positive = [](int64_t n) {
      LK_CHECK(n > 0 && n <= std::numeric_limits<int>::max(), "invalid Gemma 4 Unified vision dimension");
      return static_cast<int>(n);
    };
    const int teacher = positive(v.int_or("patch_size", 16)), merge = positive(v.int_or("pooling_kernel_size", 3));
    patch_ = positive(v.int_or("model_patch_size", int64_t{teacher} * merge));
    LK_CHECK(int64_t{patch_} * patch_ <= std::numeric_limits<int>::max() / 3, "merged RGB patch is too large");
    const int patch_dim = 3 * patch_ * patch_;
    hidden_ = positive(v.at("mm_embed_dim").as_int());
    width_ = positive(config.at("text_config").at("hidden_size").as_int());
    positions_ = positive(v.at("mm_posemb_size").as_int());
    LK_CHECK(v.int_or("output_proj_dims", hidden_) == hidden_, "unified vision projection width mismatch");
    eps_ = v.number_or("rms_norm_eps", 1e-6);
    LK_CHECK(std::isfinite(eps_) && eps_ > 0, "invalid unified vision RMSNorm epsilon");
    image_id_ = static_cast<int>(config.at("image_token_id").as_int());
    video_id_ = static_cast<int>(config.int_or("video_token_id", -1));
    max_tokens_ = positive(config.int_or("vision_soft_tokens_per_image", 280));
    const auto path = std::filesystem::path(directory) / "processor_config.json";
    if (std::filesystem::is_regular_file(path)) {
      const auto processor = Json::parse(read_text_file(path.string()));
      for (const auto name : {"image_processor", "video_processor"}) {
        const auto* settings = processor.find(name);
        if (!settings) continue;
        LK_CHECK(settings->int_or("patch_size", teacher) == teacher && settings->int_or("pooling_kernel_size", merge) == merge &&
                 settings->int_or("model_patch_size", patch_) == patch_, "unified processor patch size mismatch");
        LK_CHECK((!settings->find("do_rescale") || settings->at("do_rescale").as_bool()) &&
                 std::abs(settings->number_or("rescale_factor", 1./255) - 1./255) < 1e-9 &&
                 (!settings->find("do_normalize") || !settings->at("do_normalize").as_bool()),
                 "unsupported unified vision pixel normalization");
        if (std::string_view(name) == "image_processor") max_tokens_ = positive(settings->int_or("max_soft_tokens", max_tokens_));
        else video_tokens_ = positive(settings->int_or("max_soft_tokens", video_tokens_));
      }
    }
    LK_CHECK(max_tokens_ <= std::numeric_limits<int>::max() / patch_, "invalid unified vision token budget");
    const bool mlx = weights_.contains("vision_embedder.pos_embedding");
    const std::string embedder = mlx ? "vision_embedder." : "model.embed_vision.";
    auto norm = [&](const std::string& name, int dim) {
      return LayerNorm{vision::vector_of(weights_, embedder + name + ".weight", dim),
                       vision::vector_of(weights_, embedder + name + ".bias", dim)};
    };
    auto linear = [&](const std::string& name, int in, int out) {
      Linear l = bind_linear(weights_, config, name, name);
      LK_CHECK(l.cols == in && l.rows == out, name + ": unexpected shape");
      return l;
    };
    norm1_ = norm("patch_ln1", patch_dim);
    dense_ = linear(embedder + "patch_dense", patch_dim, hidden_);
    bias_ = vision::vector_of(weights_, embedder + "patch_dense.bias", hidden_);
    norm2_ = norm("patch_ln2", hidden_);
    pos_norm_ = norm("pos_norm", hidden_);
    const auto name = embedder + "pos_embedding";
    const auto& table = weights_.get(name);
    LK_CHECK(table.shape == std::vector<int64_t>({positions_, 2, hidden_}), name + ": unexpected shape");
    table_ = vision::vector_of(weights_, name, table.numel());
    projection_ = linear(mlx ? "embed_vision.embedding_projection" :
                         embedder + "multimodal_embedder.embedding_projection", hidden_, width_);
  }

  const char* backend() const override { return "cpu"; }
  int text_hidden_size() const override { return width_; }
  int image_token_id() const override { return image_id_; }
  int video_token_id() const override { return video_id_; }
  int single_frame_video_token_limit() const override { return video_tokens_; }
  std::pair<int, int> target_size(int w, int h) const override { return gemma4_image_size(w, h, patch_, max_tokens_); }
  int tokens_for(int w, int h) const override {
    LK_CHECK(w > 0 && h > 0 && w % patch_ == 0 && h % patch_ == 0, "image must contain complete merged RGB patches");
    const int cols = w / patch_, rows = h / patch_;
    LK_CHECK(cols <= positions_ && rows <= positions_ && int64_t{rows} * cols <= max_tokens_, "image exceeds unified vision grid");
    return rows * cols;
  }

  std::vector<float> encode(const Image& image) override {
    const int n = tokens_for(image.width, image.height);
    LK_CHECK(image.rgb.size() == size_t(image.width) * image.height * 3, "image RGB size mismatch");
    const size_t dim = norm1_.scale.size();
    std::vector<float> patches(n * dim), hidden(size_t(n) * hidden_), result(size_t(n) * width_);
    const int cols = image.width / patch_;
    for (int i = 0; i < n; ++i) {
      float* row = patches.data() + i * dim;
      for (int y = 0; y < patch_; ++y) {
        const size_t pixel = size_t((i / cols) * patch_ + y) * image.width + (i % cols) * patch_;
        for (int k = 0; k < patch_ * 3; ++k) row[y * patch_ * 3 + k] = image.rgb[3 * pixel + k] / 255.f;
      }
      norm1_.apply(row);
    }
    matmul(dense_, patches.data(), n, hidden.data(), pool_);
    vision::add_rows(hidden.data(), bias_, n);
    for (int i = 0; i < n; ++i) {
      float* row = hidden.data() + size_t(i) * hidden_;
      norm2_.apply(row);
      const float* x = table_.data() + 2 * size_t(i % cols) * hidden_;
      const float* y = table_.data() + (2 * size_t(i / cols) + 1) * hidden_;
      for (int d = 0; d < hidden_; ++d) row[d] += x[d] + y[d];
      pos_norm_.apply(row);
      vision::rms_norm(row, nullptr, hidden_, eps_, row);
    }
    matmul(projection_, hidden.data(), n, result.data(), pool_);
    return result;
  }

 private:
  Checkpoint weights_;
  ThreadPool pool_;
  LayerNorm norm1_, norm2_, pos_norm_;
  Linear dense_, projection_;
  std::vector<float> bias_, table_;
  int width_, hidden_, patch_, positions_, max_tokens_, image_id_, video_id_, video_tokens_ = 70;
  float eps_;
};

}  // namespace

std::unique_ptr<VisionEncoder> make_gemma4_unified_vision_cpu(const std::string& directory, const Json& config,
                                                              unsigned threads) {
  return std::make_unique<UnifiedVision>(directory, config, threads);
}

}  // namespace lokahi
