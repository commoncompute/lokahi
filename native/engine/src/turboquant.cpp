#include "turboquant.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <mutex>
#include <numbers>
#include <numeric>

#include "common.h"
#include "half.h"

namespace lokahi {
namespace {

constexpr uint64_t kQjlDomain = 0xD1B54A32D192ED03ULL;

uint64_t splitmix(uint64_t& state) {
  uint64_t word = (state += 0x9E3779B97F4A7C15ULL);
  word = (word ^ (word >> 30)) * 0xBF58476D1CE4E5B9ULL;
  word = (word ^ (word >> 27)) * 0x94D049BB133111EBULL;
  return word ^ (word >> 31);
}

// Positive half of the sphere-coordinate Lloyd–Max codebooks, computed by
// the NumPy oracle. Negative centroids are their exact reflection.
std::span<const double> positive_centroids(size_t width, int bits) {
  static constexpr double d64b2[] = {0.056514868764066, 0.18749684942026};
  static constexpr double d64b3[] = {0.030469178931005, 0.093832263217918, 0.16616785892460, 0.26391393084401};
  static constexpr double d64b4[] = {0.015919022553604, 0.048089783208341, 0.081311768518229, 0.11648675232092,
                                     0.15492552778920, 0.19885614111703, 0.25291372822271, 0.33079631137563};
  static constexpr double d128b2[] = {0.039991595197518, 0.13304152024942};
  static constexpr double d128b3[] = {0.021604310641981, 0.066585608046955, 0.11813976699615, 0.18839718596951};
  static constexpr double d128b4[] = {0.011302496590305, 0.034151570703142, 0.057772298775233, 0.082828457304844,
                                      0.11028836904696, 0.14180519678058, 0.18083596375038, 0.23766382676283};
  static constexpr double d256b2[] = {0.028288598940624, 0.094237782148401};
  static constexpr double d256b3[] = {0.015297487664689, 0.047166710338216, 0.083765456876156, 0.13385429007436};
  static constexpr double d256b4[] = {0.0080083741817827, 0.024200877694087, 0.040949196989218, 0.058732107791437,
                                      0.078249313691437, 0.10069800755327, 0.12858820061206, 0.16941043719531};
  static constexpr double d512b2[] = {0.020006660243539, 0.066693908107969};
  static constexpr double d512b3[] = {0.010824349115747, 0.033381461001565, 0.059311966738803, 0.094875930376973};
  static constexpr double d512b4[] = {0.0056685428833705, 0.017131033277706, 0.028990170197628, 0.041587859635996,
                                      0.055424229675336, 0.071355941210284, 0.091181380767806, 0.12027615209024};
  static const std::span<const double> tables[][3] = {
      {d64b2, d64b3, d64b4}, {d128b2, d128b3, d128b4}, {d256b2, d256b3, d256b4},
      {d512b2, d512b3, d512b4}};
  LK_CHECK((width == 64 || width == 128 || width == 256 || width == 512) && bits >= 2 && bits <= 4,
           "TurboQuant supports head dimensions 64, 128, 256 and 512 at 2, 3 or 4 scalar bits");
  return tables[std::countr_zero(width) - 6][bits - 2];
}

void write_scale(std::span<std::byte> out, double scale) {
  const auto word = std::bit_cast<uint32_t>(static_cast<float>(scale));
  for (size_t i = 0; i < 4; ++i) out[i] = static_cast<std::byte>((word >> (8 * i)) & 255u);
}

double read_scale(std::span<const std::byte> in) {
  uint32_t word = 0;
  for (size_t i = 0; i < 4; ++i) word |= std::to_integer<uint32_t>(in[i]) << (8 * i);
  const double result = std::bit_cast<float>(word);
  LK_CHECK(std::isfinite(result) && result >= 0, "invalid TurboQuant scale");
  return result;
}

unsigned read_code(std::span<const std::byte> codes, size_t index, int bits) {
  const size_t bit = index * bits;
  unsigned word = std::to_integer<unsigned>(codes[bit / 8]);
  if (bit % 8 + bits > 8) word |= std::to_integer<unsigned>(codes[bit / 8 + 1]) << 8;
  return (word >> (bit % 8)) & ((1u << bits) - 1);
}

double norm(std::span<const double> row) {
  return std::sqrt(std::inner_product(row.begin(), row.end(), row.begin(), 0.0));
}

template <class Store>
void gaussian_projection(size_t width, uint64_t seed, Store store) {
  uint64_t state = seed ^ kQjlDomain;
  auto uniform = [&] { return (static_cast<double>(splitmix(state) >> 11) + 0.5) * 0x1p-53; };
  for (size_t i = 0; i < width * width; i += 2) {
    const double radius = std::sqrt(-2.0 * std::log(uniform()));
    const double angle = 2.0 * std::numbers::pi * uniform();
    store(i, radius * std::cos(angle));
    store(i + 1, radius * std::sin(angle));
  }
}

InferenceVector<double> make_projection(size_t width, uint64_t seed, bool orthogonal_sketch) {
  InferenceVector<double> projection(width * width);
  gaussian_projection(width, seed, [&](size_t i, double value) { projection[i] = value; });
  if (orthogonal_sketch) {
    // Positive-diagonal QR of the transposed Gaussian draw. Reorthogonalize
    // in double precision before converting the shared table to Metal floats.
    for (size_t i = 0; i < width; ++i) {
      auto row = std::span(projection).subspan(i * width, width);
      for (int pass = 0; pass < 2; ++pass) {
        for (size_t j = 0; j < i; ++j) {
          const auto unit = std::span(projection).subspan(j * width, width);
          const double dot = std::inner_product(row.begin(), row.end(), unit.begin(), 0.0);
          for (size_t d = 0; d < width; ++d) row[d] -= dot * unit[d];
        }
      }
      const double length = norm(row);
      LK_CHECK(length > 0 && std::isfinite(length), "degenerate orthogonal sketch");
      for (double& value : row) value /= length;
    }
    // For a uniform unit direction u, E|u[0]| = Gamma(d/2)/(sqrt(pi)*Gamma((d+1)/2)).
    // Keep the packed format and sqrt(pi/2)/d decoder multiplier by scaling the table.
    const double scale = std::sqrt(2.0) * std::exp(std::lgamma((width + 1) / 2.0) - std::lgamma(width / 2.0));
    for (double& value : projection) value *= scale;
  }
  return projection;
}

}  // namespace

struct TurboQuant::Sketch {
  Sketch(uint64_t seed, bool orthogonal) : seed(seed), orthogonal(orthogonal) {}
  const uint64_t seed;
  const bool orthogonal;
  std::once_flag ready;
  InferenceVector<double> projection;
};

TurboQuant::TurboQuant(size_t width, int bits, uint64_t seed, bool orthogonal_sketch)
    : width_(width), bits_(bits), sketch_(std::make_shared<Sketch>(seed, orthogonal_sketch)) {
  const auto positive = positive_centroids(width, bits);
  for (auto it = positive.rbegin(); it != positive.rend(); ++it) centers_.push_back(-*it);
  centers_.insert(centers_.end(), positive.begin(), positive.end());
  for (size_t i = 1; i < centers_.size(); ++i) cuts_.push_back((centers_[i - 1] + centers_[i]) * 0.5);

  uint64_t state = seed;
  signs_.resize(width);
  for (double& sign : signs_) sign = (splitmix(state) & 1) ? -1.0 : 1.0;
}

std::span<const double> TurboQuant::residual_projection() const {
  std::call_once(sketch_->ready, [&] {
    sketch_->projection = make_projection(width_, sketch_->seed, sketch_->orthogonal);
  });
  return sketch_->projection;
}

void TurboQuant::write_metal_table(std::span<float> output) const {
  LK_CHECK(output.size() == metal_table_floats(), "invalid Metal TurboQuant table size");
  std::copy(centers_.begin(), centers_.end(), output.begin());
  std::copy(signs_.begin(), signs_.end(), output.begin() + centers_.size());
  auto matrix = output.subspan(centers_.size() + width_);
  auto transposed = [&](size_t i, double value) {
    matrix[(i % width_) * width_ + i / width_] = static_cast<float>(value);
  };
  if (sketch_->orthogonal) {
    // Orthogonalization needs double scratch for one layer during upload.
    const auto temporary = make_projection(width_, sketch_->seed, true);
    for (size_t i = 0; i < temporary.size(); ++i) transposed(i, temporary[i]);
  } else {
    gaussian_projection(width_, sketch_->seed, transposed);
  }
}

void TurboQuant::rotate(std::span<double> row, bool inverse) const {
  if (!inverse) {
    for (size_t i = 0; i < width_; ++i) row[i] *= signs_[i];
  }
  for (size_t stride = 1; stride < width_; stride *= 2) {
    for (size_t base = 0; base < width_; base += 2 * stride) {
      for (size_t j = base; j < base + stride; ++j) {
        const double a = row[j], b = row[j + stride];
        row[j] = a + b;
        row[j + stride] = a - b;
      }
    }
  }
  const double scaling = 1 / std::sqrt(static_cast<double>(width_));
  for (size_t i = 0; i < width_; ++i) row[i] *= inverse ? scaling * signs_[i] : scaling;
}

InferenceVector<double> TurboQuant::project(std::span<const double> row) const {
  const auto projection = residual_projection();
  InferenceVector<double> result(width_);
  for (size_t i = 0; i < width_; ++i) {
    result[i] = std::inner_product(row.begin(), row.end(), projection.begin() + i * width_, 0.0);
  }
  return result;
}

void TurboQuant::pack(std::span<const uint16_t> input, bool key, std::span<std::byte> output,
                      std::span<const uint16_t> center) const {
  LK_CHECK(center.empty() || (key && center.size() == width_), "invalid TurboQuant key center");
  LK_CHECK(input.size() == width_ && output.size() == (key ? key_bytes() : value_bytes()),
           "invalid TurboQuant row length");
  InferenceVector<double> original(width_);
  for (size_t i = 0; i < width_; ++i) {
    original[i] = f16_to_f32(input[i]);
    if (!center.empty()) original[i] -= f16_to_f32(center[i]);
    LK_CHECK(std::isfinite(original[i]), "TurboQuant requires finite FP16 inputs");
  }
  const double scale = norm(original);
  auto rotated = original;
  const double stored_scale = static_cast<float>(scale);
  rotate(rotated, false);
  std::fill(output.begin(), output.end(), std::byte{});
  write_scale(output, stored_scale);
  auto codes = output.subspan(4, value_bytes() - 4);
  for (size_t i = 0; i < width_; ++i) {
    const double unit = scale == 0 ? 0 : rotated[i] / scale;
    const unsigned code = static_cast<unsigned>(std::lower_bound(cuts_.begin(), cuts_.end(), unit) - cuts_.begin());
    const size_t bit = i * bits_;
    codes[bit / 8] |= static_cast<std::byte>((code << (bit % 8)) & 255u);
    if (bit % 8 + bits_ > 8) codes[bit / 8 + 1] |= static_cast<std::byte>(code >> (8 - bit % 8));
    rotated[i] = centers_[code] * stored_scale;
  }
  if (!key) return;

  rotate(rotated, true);
  for (size_t i = 0; i < width_; ++i) rotated[i] = original[i] - rotated[i];
  write_scale(output.subspan(value_bytes()), norm(rotated));
  const auto projections = project(rotated);
  auto signs = output.subspan(value_bytes() + 4);
  for (size_t i = 0; i < width_; ++i) {
    if (projections[i] >= 0) signs[i / 8] |= static_cast<std::byte>(1u << (i % 8));
  }
}

TurboQuant::Query TurboQuant::prepare_query(std::span<const float> query) const {
  LK_CHECK(query.size() == width_, "invalid TurboQuant query length");
  for (const float value : query) LK_CHECK(std::isfinite(value), "TurboQuant requires finite queries");
  Query prepared{InferenceVector<double>(query.begin(), query.end()), {}};
  prepared.projected = project(prepared.rotated);
  rotate(prepared.rotated, false);
  return prepared;
}

double TurboQuant::key_dot(const Query& query, std::span<const std::byte> key) const {
  LK_CHECK(key.size() == key_bytes() && query.rotated.size() == width_ && query.projected.size() == width_,
           "invalid TurboQuant key or query length");
  const double scale = read_scale(key);
  const auto codes = key.subspan(4, value_bytes() - 4);
  const auto signs = key.subspan(value_bytes() + 4);
  double base = 0, correction = 0;
  for (size_t i = 0; i < width_; ++i) {
    base += query.rotated[i] * centers_[read_code(codes, i, bits_)];
    const bool positive = (std::to_integer<unsigned>(signs[i / 8]) >> (i % 8)) & 1u;
    correction += positive ? query.projected[i] : -query.projected[i];
  }
  return base * scale + correction * read_scale(key.subspan(value_bytes())) *
                            (std::sqrt(std::numbers::pi / 2) / width_);
}

void TurboQuant::decode_value(std::span<const std::byte> row, std::span<float> output) const {
  InferenceVector<double> scratch(width_);
  decode_value(row, output, scratch);
}

void TurboQuant::decode_value(std::span<const std::byte> row, std::span<float> output,
                              std::span<double> rotated) const {
  LK_CHECK((row.size() == value_bytes() || row.size() == key_bytes()) && output.size() == width_ &&
               rotated.size() == width_,
           "invalid TurboQuant value or output length");
  const double scale = read_scale(row);
  const auto codes = row.subspan(4, value_bytes() - 4);
  for (size_t i = 0; i < width_; ++i) rotated[i] = centers_[read_code(codes, i, bits_)] * scale;
  rotate(rotated, true);
  std::copy(rotated.begin(), rotated.end(), output.begin());
}

}  // namespace lokahi
