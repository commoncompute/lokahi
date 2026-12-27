// Dependency-free unit tests for the Lokahi engine core.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include "conversation_cache.h"
#include "decoder.h"
#include "governor.h"
#include "half.h"
#include "json.h"
#include "lokahi/lokahi.h"
#include "model.h"
#include "quant.h"
#include "qwen3_5_vision.h"
#include "regex.h"
#include "safetensors.h"
#include "sampling.h"
#include "service.h"
#include "speculation.h"
#include "thread_pool.h"
#include "tokenizer.h"
#include "unicode.h"
#if defined(LOKAHI_WITH_METAL)
#include "metal/metal_decoder.h"
#endif

using namespace lokahi;

namespace {

int g_failures = 0;

#define EXPECT(cond)                                                    \
  do {                                                                  \
    if (!(cond)) {                                                      \
      std::fprintf(stderr, "%s:%d: EXPECT(%s) failed\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                     \
    }                                                                   \
  } while (0)

bool throws(const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

void test_json() {
  Json value = Json::parse(R"({"a": [1, 2.5, -3e2], "b": {"c": "xé\n"}, "d": null, "e": true})");
  EXPECT(value.at("a").as_array().size() == 3);
  EXPECT(value.at("a").as_array()[2].as_number() == -300.0);
  EXPECT(value.at("b").at("c").as_string() == "x\xc3\xa9\n");
  EXPECT(value.at("d").is_null());
  EXPECT(value.at("e").as_bool());
  EXPECT(value.int_or("missing", 7) == 7);
  EXPECT(throws([] { Json::parse("{\"a\": 1,}"); }));
  EXPECT(throws([] { Json::parse("[1, 2"); }));
  EXPECT(throws([] { Json::parse("{} extra"); }));
  const char* tokenizer = R"({"noise":[{"vocab":{"end":9}}],"model":{"vocab":{"end":2,"end":3}}})";
  EXPECT(Json::parse_path(tokenizer, {"model", "vocab", "end"}).as_int() == 3);
  EXPECT(Json::parse_path(tokenizer, {"noise"}).as_array()[0].at("vocab").at("end").as_int() == 9);
  EXPECT(Json::parse_path(tokenizer, {"noise", "vocab"}).is_null());
  EXPECT(Json::parse_path(tokenizer, {"model", "missing"}).is_null());
  EXPECT(throws([] { Json::parse_path(R"({"keep":2,"other":[1,]})", {"keep"}); }));
}

void test_half() {
  EXPECT(bf16_to_f32(f32_to_bf16(1.0f)) == 1.0f);
  EXPECT(bf16_to_f32(f32_to_bf16(33.941125f)) == 34.0f);  // sqrt(1152) in BF16
  EXPECT(f16_to_f32(0x3C00) == 1.0f);
  EXPECT(f16_to_f32(0xC000) == -2.0f);
  EXPECT(f16_to_f32(0x0001) > 0.0f && f16_to_f32(0x0001) < 1e-7f);  // subnormal
  EXPECT(std::isinf(f16_to_f32(0x7C00)));
  // f32_to_f16 inverts f16_to_f32 on every finite half, and rounds each
  // midpoint between neighbours to the one with an even code, as Metal does.
  for (uint32_t h = 0; h < 0x10000u; ++h) {
    if ((h & 0x7C00u) == 0x7C00u) continue;  // infinities and NaNs
    EXPECT(f32_to_f16(f16_to_f32(static_cast<uint16_t>(h))) == h);
    if ((h & 0x7FFFu) == 0x7BFFu) continue;  // the largest finite half: its midpoint is the overflow edge
    const double low = f16_to_f32(static_cast<uint16_t>(h)), high = f16_to_f32(static_cast<uint16_t>(h + 1));
    const float midpoint = static_cast<float>((low + high) / 2.0);  // exact in float
    EXPECT(f32_to_f16(midpoint) == ((h & 1u) == 0 ? h : h + 1));
    EXPECT(f32_to_f16(std::nextafter(midpoint, static_cast<float>(high))) == h + 1);
  }
  EXPECT(f32_to_f16(65504.0f) == 0x7BFF && f32_to_f16(65519.0f) == 0x7BFF && f32_to_f16(65520.0f) == 0x7C00);
  EXPECT(f32_to_f16(-1e9f) == 0xFC00 && f32_to_f16(1e-9f) == 0 && f32_to_f16(-0.0f) == 0x8000);
  EXPECT((f32_to_f16(std::nanf("")) & 0x7FFFu) > 0x7C00u);
}

struct QuantFixture {
  std::vector<uint32_t> words;
  std::vector<uint16_t> scales, biases;
  std::vector<float> dense;  // reference dequantized weights
  Linear linear;
};

QuantFixture make_quant(int rows, int cols, int bits, int group_size, unsigned seed) {
  QuantFixture f;
  std::mt19937 rng(seed);
  const int groups = cols / group_size;
  const size_t words_per_row = static_cast<size_t>(cols) * bits / 32;
  f.words.assign(static_cast<size_t>(rows) * words_per_row, 0);
  f.scales.resize(static_cast<size_t>(rows) * groups);
  f.biases.resize(static_cast<size_t>(rows) * groups);
  f.dense.resize(static_cast<size_t>(rows) * cols);
  std::uniform_int_distribution<uint32_t> code(0, (1u << bits) - 1);
  std::uniform_real_distribution<float> uniform(-0.05f, 0.05f);
  for (int r = 0; r < rows; ++r) {
    for (int g = 0; g < groups; ++g) {
      f.scales[static_cast<size_t>(r) * groups + g] = f32_to_bf16(0.01f + std::fabs(uniform(rng)));
      f.biases[static_cast<size_t>(r) * groups + g] = f32_to_bf16(uniform(rng));
    }
    for (int c = 0; c < cols; ++c) {
      uint32_t q = code(rng);
      // MLX's layout: each row one little-endian bit stream, so a code can
      // straddle two words (3, 5 and 6 bits).
      const size_t bit = static_cast<size_t>(c) * bits;
      uint32_t* row_words = f.words.data() + static_cast<size_t>(r) * words_per_row;
      row_words[bit / 32] |= q << (bit % 32);
      if (bit % 32 + bits > 32) row_words[bit / 32 + 1] |= q >> (32 - bit % 32);
      int g = c / group_size;
      f.dense[static_cast<size_t>(r) * cols + c] =
          bf16_to_f32(f.scales[static_cast<size_t>(r) * groups + g]) * static_cast<float>(q) +
          bf16_to_f32(f.biases[static_cast<size_t>(r) * groups + g]);
    }
  }
  f.linear.rows = rows;
  f.linear.cols = cols;
  f.linear.quant = {group_size, bits};
  f.linear.words = f.words.data();
  f.linear.scales = f.scales.data();
  f.linear.biases = f.biases.data();
  f.linear.scale_dtype = DType::BF16;
  return f;
}

void test_quant_kernels() {
  ThreadPool pool(3);
  for (int bits : {2, 3, 4, 5, 6, 8}) {
    for (int group : {32, 64, 128}) {
      const int rows = 37, cols = 256;
      QuantFixture f = make_quant(rows, cols, bits, group, 1234u + bits + group);
      std::vector<float> row(cols);
      for (int r : {0, 5, rows - 1}) {
        dequantize_row(f.linear, r, row.data());
        for (int c = 0; c < cols; ++c) EXPECT(row[c] == f.dense[static_cast<size_t>(r) * cols + c]);
      }

      std::mt19937 rng(7);
      std::normal_distribution<float> normal(0.0f, 1.0f);
      const int n = 3;
      std::vector<float> x(static_cast<size_t>(n) * cols);
      for (float& v : x) v = normal(rng);
      std::vector<float> y(static_cast<size_t>(n) * rows), yv(rows);
      matmul(f.linear, x.data(), n, y.data(), pool);
      matvec(f.linear, x.data() + cols, yv.data(), pool);
      for (int t = 0; t < n; ++t) {
        for (int r = 0; r < rows; ++r) {
          double ref = 0.0;
          for (int c = 0; c < cols; ++c) ref += static_cast<double>(f.dense[r * cols + c]) * x[t * cols + c];
          EXPECT(std::fabs(y[t * rows + r] - ref) < 1e-3 * (1.0 + std::fabs(ref)));
          if (t == 1) EXPECT(std::fabs(yv[r] - ref) < 1e-3 * (1.0 + std::fabs(ref)));
        }
      }
    }
  }
}

void test_quant_config() {
  Json config = Json::parse(R"({"quantization": {"group_size": 64, "bits": 4,
      "model.layers.0.mlp.up_proj": {"bits": 8}, "model.norm": false}})");
  EXPECT(quant_spec_for(config, "model.layers.1.mlp.up_proj").bits == 4);
  EXPECT(quant_spec_for(config, "model.layers.0.mlp.up_proj").bits == 8);
  EXPECT(quant_spec_for(config, "model.layers.0.mlp.up_proj").group_size == 64);
  EXPECT(!quant_spec_for(config, "model.norm").quantized());
  EXPECT(!quant_spec_for(Json::parse("{}"), "x").quantized());
  // GPT-OSS's layout: mxfp4 by default, affine overrides, one without a mode.
  const Json oss = Json::parse(R"({"quantization": {"group_size": 32, "bits": 4, "mode": "mxfp4",
      "q": {"group_size": 64, "bits": 8, "mode": "affine"}, "router": {"group_size": 64, "bits": 8}}})");
  EXPECT(quant_spec_for(oss, "expert").mxfp4() && quant_spec_for(oss, "expert").group_size == 32);
  EXPECT(!quant_spec_for(oss, "q").mxfp4() && quant_spec_for(oss, "q").bits == 8);
  EXPECT(!quant_spec_for(oss, "router").mxfp4() && quant_spec_for(oss, "router").group_size == 64);
  EXPECT(throws([] {
    quant_spec_for(Json::parse(R"({"quantization": {"group_size": 64, "bits": 4, "mode": "mxfp4"}})"), "x");
  }));
  EXPECT(throws([] {
    quant_spec_for(Json::parse(R"({"quantization": {"group_size": 16, "bits": 4, "mode": "nvfp4"}})"), "x");
  }));
  // lmstudio-community's 5- and 6-bit MLX builds, and 3 bits; groups must
  // start on word boundaries (16 six-bit codes fill 3 words, 16 three-bit
  // codes do not), and 7 bits is not an MLX width.
  auto spec = [](const char* quant) { return quant_spec_for(Json::parse(quant), "x"); };
  EXPECT(spec(R"({"quantization": {"group_size": 64, "bits": 5, "mode": "affine"}})").bits == 5);
  EXPECT(spec(R"({"quantization": {"group_size": 64, "bits": 6}})").bits == 6);
  EXPECT(spec(R"({"quantization": {"group_size": 32, "bits": 3}})").bits == 3);
  EXPECT(spec(R"({"quantization": {"group_size": 16, "bits": 6}})").group_size == 16);
  EXPECT(throws([&] { spec(R"({"quantization": {"group_size": 16, "bits": 3}})"); }));
  EXPECT(throws([&] { spec(R"({"quantization": {"group_size": 64, "bits": 7}})"); }));
}

// MXFP4 rows against hand-computed values, including exponent 0 (2^-127).
void test_mxfp4_kernels() {
  Linear l;
  l.rows = 2;
  l.cols = 64;
  l.quant.group_size = 32;
  l.quant.bits = 4;
  l.quant.mode = QuantMode::Mxfp4;
  std::vector<uint32_t> words(16);
  std::vector<uint8_t> exponents = {127, 125, 0, 130};  // 1, 1/4, 2^-127, 8
  const float lut[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6};
  std::vector<float> expected(128), x(64);
  std::mt19937 rng(7);
  for (int i = 0; i < 128; ++i) {
    const uint32_t code = rng() & 0xF;
    words[static_cast<size_t>(i / 8)] |= code << (4 * (i % 8));
    const float scale = std::ldexp(1.0f, static_cast<int>(exponents[static_cast<size_t>(i / 32)]) - 127);
    expected[static_cast<size_t>(i)] = lut[code] * scale;
  }
  for (int i = 0; i < 64; ++i) x[static_cast<size_t>(i)] = static_cast<float>(i % 7) - 3.0f;
  l.words = words.data();
  l.exponents = exponents.data();
  std::vector<float> row(64);
  for (int r = 0; r < 2; ++r) {
    dequantize_row(l, r, row.data());
    double dot = 0.0;
    for (int c = 0; c < 64; ++c) {
      EXPECT(row[static_cast<size_t>(c)] == expected[static_cast<size_t>(r * 64 + c)]);
      dot += static_cast<double>(expected[static_cast<size_t>(r * 64 + c)]) * x[static_cast<size_t>(c)];
    }
    ThreadPool pool(1);
    float y[2];
    matvec(l, x.data(), y, pool);
    EXPECT(std::fabs(y[r] - dot) <= 1e-5 * std::max(1.0, std::fabs(dot)));
  }
  EXPECT(l.weight_bytes() == 2 * 8 * 4 + 2 * 2);
}

std::string write_safetensors(const std::string& header, const std::vector<uint8_t>& payload) {
  char path[] = "/tmp/lokahi_test_XXXXXX";
  int fd = mkstemp(path);
  EXPECT(fd >= 0);
  close(fd);
  std::string dir = std::string(path) + ".d";
  std::string cmd = "mkdir -p " + dir;
  EXPECT(std::system(cmd.c_str()) == 0);
  std::ofstream out(dir + "/model.safetensors", std::ios::binary);
  uint64_t len = header.size();
  out.write(reinterpret_cast<const char*>(&len), 8);
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
  unlink(path);
  return dir;
}

void test_safetensors() {
  std::vector<uint8_t> payload(8 + 4);
  float values[2] = {1.5f, -2.0f};
  std::memcpy(payload.data(), values, 8);
  uint16_t halfs[2] = {0x3C00, 0x4000};
  std::memcpy(payload.data() + 8, halfs, 4);
  std::string dir = write_safetensors(
      R"({"__metadata__":{"format":"pt"},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},)"
      R"("b":{"dtype":"F16","shape":[1,2],"data_offsets":[8,12]}})",
      payload);
  Checkpoint ck = Checkpoint::open_directory(dir);
  EXPECT(ck.tensors().size() == 2);
  EXPECT(ck.get("a").as<float>()[1] == -2.0f);
  EXPECT(ck.get("b").shape.size() == 2 && ck.get("b").dim(1) == 2);
  float out[2];
  load_vector(ck, "b", 2, out);
  EXPECT(out[0] == 1.0f && out[1] == 2.0f);
  EXPECT(throws([&] { ck.get("missing"); }));

  std::string bad = write_safetensors(R"({"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})", payload);
  EXPECT(throws([&] { Checkpoint::open_directory(bad); }));
}

void test_thread_pool() {
  ThreadPool pool(4);
  std::vector<int> hits(1000, 0);
  for (int round = 0; round < 50; ++round) {
    pool.parallel_for(hits.size(), [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) ++hits[i];
    });
  }
  bool all = true;
  for (int h : hits) all = all && h == 50;
  EXPECT(all);

  // Both worker and caller failures must reach the owner after the other
  // chunks finish. The same pool must be usable on the next pass.
  for (size_t failing : {0u, 2u}) {
    std::vector<int> visits(4, 0);
    EXPECT(throws([&] {
      pool.parallel_for(visits.size(), [&](size_t b, size_t) {
        ++visits[b];
        if (b == failing) throw std::runtime_error("injected row failure");
      });
    }));
    EXPECT(visits == std::vector<int>(4, 1));
  }
  std::vector<int> final(4, 0);
  pool.parallel_for(final.size(), [&](size_t b, size_t) { ++final[b]; });
  EXPECT(final == std::vector<int>(4, 1));
}

void test_unicode() {
  using namespace unicode;
  auto length = [](std::string_view bytes) { return utf8_sequence_length(bytes, 0); };
  EXPECT(length("A") == 1 && length("\xC3\xA9") == 2 && length("\xE2\x82\xAC") == 3);
  EXPECT(length("\xF0\x9F\x99\x82") == 4 && length("\xF4\x8F\xBF\xBF") == 4);
  EXPECT(length("\xC0\x80") == 0);          // overlong
  EXPECT(length("\xE0\x80\x80") == 0);      // overlong
  EXPECT(length("\xED\xA0\x80") == 0);      // surrogate
  EXPECT(length("\xF4\x90\x80\x80") == 0);  // above U+10FFFF
  EXPECT(length("\xE2\x82") == 0 && length("\x80") == 0 && length("\xFF") == 0);
  EXPECT(throws([] { decode_utf8("a\xED\xBF\xBF" "b"); }));
  EXPECT(decode_utf8("a\xC3\xA9\xF0\x9F\x99\x82") == std::u32string({'a', 0xE9, 0x1F642}));

  EXPECT(category('A') == Lu && category('a') == Ll && category(0x01C5) == Lt && category('7') == Nd);
  EXPECT(category(0x4E00) == Lo && category(0x0301) == Mn && category(0x00A0) == Zs && category(0x0378) == Cn);
  EXPECT(category(0xE000) == Co && category(0x10FFFF) == Cn && category(0x200D) == Cf);
  EXPECT(category(0x13460) == Lo);  // Egyptian Hieroglyphs Extended-A, as the reference's Unicode 16 data says
  EXPECT(is_space('\t') && is_space(0x0B) && is_space(0x85) && is_space(0x3000) && is_space(0x2029));
  EXPECT(!is_space(0x200B) && !is_space(0x180E) && !is_space('x'));

  EXPECT(nfc("e\xCC\x81") == "\xC3\xA9");                            // e + U+0301 -> U+00E9
  EXPECT(nfc("\xE2\x84\xAB") == "\xC3\x85");                        // U+212B ANGSTROM SIGN -> U+00C5
  EXPECT(nfc("\xE1\x84\x80\xE1\x85\xA1\xE1\x86\xA8") == "\xEA\xB0\x81");  // jamo -> U+AC01
  // a + U+0301 (230) + U+0316 (220): reordered, then the acute composes past
  // the lower-class mark.
  EXPECT(nfc("a\xCC\x81\xCC\x96") == "\xC3\xA1\xCC\x96");
  // Dives Akuru U+11935 U+11930 compose in Unicode 13+, but not in the
  // reference normalizer, so they stay apart.
  EXPECT(nfc("\xF0\x91\xA4\xB5\xF0\x91\xA4\xB0") == "\xF0\x91\xA4\xB5\xF0\x91\xA4\xB0");
  EXPECT(std::string(reference()).rfind("tokenizers ", 0) == 0);
}

// All matches of `pattern` in `text`, as code-point [begin, end) pairs.
std::vector<std::pair<size_t, size_t>> matches(const char* pattern, std::string_view text) {
  const Regex regex = Regex::compile(pattern);
  const std::u32string chars = unicode::decode_utf8(text);
  std::vector<std::pair<size_t, size_t>> out;
  size_t from = 0, begin = 0, end = 0;
  while (from <= chars.size() && regex.search(chars, from, &begin, &end)) {
    out.emplace_back(begin, end);
    from = end > begin ? end : end + 1;
  }
  return out;
}

void test_regex() {
  using M = std::vector<std::pair<size_t, size_t>>;
  EXPECT(matches("a+?b", "aaab") == M({{0, 4}}));
  EXPECT(matches("a*+a", "aaa").empty());  // possessive: never gives back
  EXPECT(matches("(?:ab|a)+b", "abab") == M({{0, 4}}));
  EXPECT(matches("(?:a|ab)(?:c|bcd)", "abcd") == M({{0, 4}}));  // leftmost-first, with backtracking
  EXPECT(matches("x(?=y)", "xyxz") == M({{0, 1}}));
  EXPECT(matches("x(?!y)", "xyxz") == M({{2, 3}}));
  EXPECT(matches("a{2}", "aaaaa") == M({{0, 2}, {2, 4}}));
  EXPECT(matches("a{,2}b", "aaab") == M({{1, 4}}));  // {,n} is {0,n}
  EXPECT(matches("a{x", "a{x") == M({{0, 3}}));      // not an interval: literal
  EXPECT(matches("(?i:'s|'ll)", "'S 'Ll '\xC5\xBF") == M({{0, 2}, {3, 6}, {7, 9}}));  // includes U+017F
  EXPECT(matches("\\s+(?!\\S)|\\s+", "a   b") == M({{1, 3}, {3, 4}}));
  EXPECT(matches("[^\\r\\n\\p{L}\\p{N}]?\\p{L}+", "\"Hello, w\xC3\xB6rld") == M({{0, 6}, {7, 13}}));
  EXPECT(matches("\\p{N}{1,3}", "12345") == M({{0, 3}, {3, 5}}));
  EXPECT(matches("[\\p{Lu}\\p{Lt}]+", "abCD\xC7\x85" "e") == M({{2, 5}}));
  EXPECT(matches("\\p{Uppercase_Letter}", "aB") == M({{1, 2}}));
  EXPECT(matches("\\P{L}+|\\p{^N}", "ab12") == M({{0, 1}, {1, 2}, {2, 4}}));
  EXPECT(matches("[\\]\\-a-c]+", "]-abcd") == M({{0, 5}}));
  EXPECT(matches("^ab|cd$", "ab\nab cd\ncd") == M({{0, 2}, {3, 5}, {6, 8}, {9, 11}}));
  EXPECT(matches("\\x{1F642}|\\u00e9", "\xF0\x9F\x99\x82\xC3\xA9") == M({{0, 1}, {1, 2}}));

  for (const char* bad : {"\\w", "(?<name>a)", "[[a]]", "[a&&b]", "\\p{Han}", "*a", "a)", "(a", "[a", "a{3,2}",
                          "(?i:\\p{L})", "(?i:[a])", "(?i:\\u00e9)", "(?=a)*"}) {
    EXPECT(throws([&] { Regex::compile(bad); }));
  }
  // Group repetition is capped well inside small thread stacks.
  std::string under, over;
  for (int i = 0; i < 200; ++i) under += "ab";
  for (int i = 0; i < 300; ++i) over += "ab";
  EXPECT(matches("(?:ab)+", under) == M({{0, 400}}));
  EXPECT(throws([&] { matches("(?:ab)+", over); }));
}

// For every prefix of random id sequences, decode(ids[0, stable_prefix))
// must be a prefix of every later full decode.
bool streaming_is_prefix_stable(const Tokenizer& tokenizer, const std::vector<int32_t>& pool, unsigned seed) {
  std::mt19937 rng(seed);
  for (int trial = 0; trial < 400; ++trial) {
    std::vector<int32_t> ids;
    for (int i = 0; i < 12; ++i) ids.push_back(pool[rng() % pool.size()]);
    for (bool skip : {true, false}) {
      for (size_t n = 0; n <= ids.size(); ++n) {
        std::vector<int32_t> head(ids.begin(), ids.begin() + static_cast<long>(n));
        const size_t stable = tokenizer.stable_prefix(head, skip);
        const std::string emitted =
            tokenizer.decode(std::vector<int32_t>(head.begin(), head.begin() + static_cast<long>(stable)), skip);
        for (size_t m = n; m <= ids.size(); ++m) {
          const std::string later =
              tokenizer.decode(std::vector<int32_t>(ids.begin(), ids.begin() + static_cast<long>(m)), skip);
          if (later.compare(0, emitted.size(), emitted) != 0) return false;
        }
      }
    }
  }
  return true;
}

// Streaming must never emit text that a later token rewrites. Byte-fallback
// groups are the case that makes this nontrivial for SentencePiece models.
void test_tokenizer_stable_prefix() {
  std::string vocab = R"("<unk>": 0, "<s>": 1, "a": 258, "\u2581": 259, "b": 260)";
  for (int b = 0; b < 256; ++b) {
    char entry[32];
    std::snprintf(entry, sizeof(entry), ", \"<0x%02X>\": %d", b, b + 2);
    vocab += entry;
  }
  Json root = Json::parse(
      R"({"added_tokens": [{"id": 1, "content": "<s>", "special": true}],
          "model": {"type": "BPE", "unk_token": "<unk>", "byte_fallback": true, "merges": [], "vocab": {)" +
      vocab +
      R"(}}, "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"}, {"type": "Fuse"}]}})");
  Tokenizer tokenizer = Tokenizer::from_json(root);
  // Bytes of "é" (C3 A9) and "€" (E2 82 AC) plus stray continuation bytes.
  EXPECT(streaming_is_prefix_stable(
      tokenizer, {258, 259, 260, 1, 0xC3 + 2, 0xA9 + 2, 0xE2 + 2, 0x82 + 2, 0xAC + 2, 0x91 + 2, 'Z' + 2}, 5));
  // Without the hold-back, "Z" then 0x91 would rewrite "Z" as two U+FFFD.
  EXPECT(tokenizer.decode({'Z' + 2}, true) == "Z");
  EXPECT(tokenizer.decode({'Z' + 2, 0x91 + 2}, true) == "\xEF\xBF\xBD\xEF\xBF\xBD");
  EXPECT(tokenizer.stable_prefix({258, 'Z' + 2}, true) == 1);
}

// Byte-level tokens can end inside a UTF-8 sequence; decoding is lossy, so
// a held-back incomplete sequence must not be emitted early.
void test_byte_level_stable_prefix() {
  // GPT-2's byte-to-character alphabet: id b is byte b; 256.. are merges.
  std::string vocab;
  int next = 256;
  std::vector<std::string> chars(256);
  for (int b = 0; b < 256; ++b) {
    const bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
    std::string utf8;
    unicode::append_utf8(utf8, static_cast<char32_t>(printable ? b : next++));
    chars[static_cast<size_t>(b)] = utf8;
  }
  for (int b = 0; b < 256; ++b) {
    if (chars[static_cast<size_t>(b)] == "\"" || chars[static_cast<size_t>(b)] == "\\") {
      vocab += (b ? ", " : "") + std::string("\"\\") + chars[static_cast<size_t>(b)] + "\": " + std::to_string(b);
    } else {
      vocab += (b ? ", " : "") + std::string("\"") + chars[static_cast<size_t>(b)] + "\": " + std::to_string(b);
    }
  }
  const std::string e_acute = chars[0xC3] + chars[0xA9];  // "é" as one token, id 256
  const std::string euro_head = chars[0xE2] + chars[0x82];  // first two bytes of "€", id 257
  Json root = Json::parse(R"({"added_tokens": [{"id": 258, "content": "<s>", "special": true}],
      "model": {"type": "BPE", "merges": [], "vocab": {)" + vocab + ", \"" + e_acute + "\": 256, \"" + euro_head +
                          R"(": 257}}, "decoder": {"type": "ByteLevel"}})");
  Tokenizer tokenizer = Tokenizer::from_json(root);
  EXPECT(tokenizer.decode({256, 'a'}, true) == "\xC3\xA9" "a");
  EXPECT(tokenizer.decode({257, 0xAC}, true) == "\xE2\x82\xAC");
  EXPECT(tokenizer.decode({257, 'a'}, true) == "\xEF\xBF\xBD" "a");  // maximal subpart -> one U+FFFD
  EXPECT(tokenizer.stable_prefix({'a', 257}, true) == 1);
  EXPECT(tokenizer.stable_prefix({'a', 257, 0xAC}, true) == 3);
  EXPECT(tokenizer.stable_prefix({'a', 0xE2, 258}, true) == 1);   // a skipped special does not end the run
  EXPECT(tokenizer.stable_prefix({'a', 0xE2, 258}, false) == 3);  // "<s>" ends it when kept
  EXPECT(tokenizer.stable_prefix({'a', 0x80}, true) == 2);        // a stray continuation is final
  EXPECT(streaming_is_prefix_stable(tokenizer, {'a', 256, 257, 258, 0xC3, 0xA9, 0xE2, 0x82, 0xAC, 0xF0, 0x9F,
                                                0x99, 0x80, 0xED, 0xA0, 0xC0},
                                    9));
}

}  // namespace

void test_sampling() {
  // Known-answer vectors for Philox4x32-10 from Random123 (kat_vectors).
  EXPECT((philox4x32_10({0, 0, 0, 0}, {0, 0}) == PhiloxBlock{0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8}));
  EXPECT((philox4x32_10({0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff}, {0xffffffff, 0xffffffff}) ==
          PhiloxBlock{0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd}));
  EXPECT((philox4x32_10({0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344}, {0xa4093822, 0x299f31d0}) ==
          PhiloxBlock{0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1}));

  // The key orders floats, including signs, zeros and infinities.
  const float ordered[] = {-INFINITY, -1e30f, -2.5f, -1e-30f, -0.0f, 0.0f, 1e-30f, 2.5f, 1e30f, INFINITY};
  for (size_t i = 1; i < sizeof(ordered) / sizeof(ordered[0]); ++i) {
    EXPECT(order_key(ordered[i - 1]) < order_key(ordered[i]));
  }

  const std::vector<float> logits = {0.5f, 3.0f, 2.9f, -1.0f, 3.0f, 0.0f, 1.0f};
  SamplingParams greedy;
  EXPECT(sample_token(logits.data(), 7, greedy, 0) == 1);  // lowest index on ties
  SamplingParams top1{1.0f, 1.0f, 1, 0.0f, 9};
  EXPECT(sample_token(logits.data(), 7, top1, 3) == 1);
  // Filters bound the support: min_p = 1 keeps only the tied maxima.
  SamplingParams max_only{1.5f, 1.0f, 0, 1.0f, 5};
  SamplingParams top3{2.0f, 1.0f, 3, 0.0f, 5};
  SamplingParams nucleus{1.0f, 0.5f, 0, 0.0f, 5};
  for (int step = 0; step < 200; ++step) {
    const int32_t a = sample_token(logits.data(), 7, max_only, step);
    EXPECT(a == 1 || a == 4);
    const int32_t b = sample_token(logits.data(), 7, top3, step);
    EXPECT(b == 1 || b == 2 || b == 4);
    // The two tied maxima hold about 0.36 each, so the strictly greater mass
    // before token 2 is about 0.72 >= 0.5 and the nucleus is {1, 4}.
    const int32_t c = sample_token(logits.data(), 7, nucleus, step);
    EXPECT(c == 1 || c == 4);
  }
  // Deterministic for a seed and step, and the noise matches its definition.
  SamplingParams warm{0.8f, 0.95f, 0, 0.05f, 1234};
  EXPECT(sample_token(logits.data(), 7, warm, 17) == sample_token(logits.data(), 7, warm, 17));
  EXPECT(gumbel_noise(1234, 17, 5) == gumbel_noise(1234, 17, 5));
  EXPECT(gumbel_noise(1234, 17, 5) != gumbel_noise(1234, 18, 5));
  EXPECT(throws([] { validate_sampling(SamplingParams{-1.0f, 1.0f, 0, 0.0f, 0}); }));
  EXPECT(throws([] { validate_sampling(SamplingParams{1.0f, 0.0f, 0, 0.0f, 0}); }));
  EXPECT(throws([] { validate_sampling(SamplingParams{1.0f, 1.0f, 0, 1.5f, 0}); }));
}

// The text configuration of mlx-community/gemma-4-e2b-it-4bit, as published.
static const char* kGemma4E2BConfig = R"({
  "model_type": "gemma4", "eos_token_id": [1, 106, 50], "tie_word_embeddings": true,
  "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
  "text_config": {
    "attention_bias": false, "attention_k_eq_v": false, "enable_moe_block": false, "eos_token_id": 1,
    "expert_intermediate_size": null, "final_logit_softcapping": 30.0, "global_head_dim": 512, "head_dim": 256,
    "hidden_activation": "gelu_pytorch_tanh", "hidden_size": 1536, "hidden_size_per_layer_input": 256,
    "intermediate_size": 6144,
    "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
      "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
      "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
      "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
      "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
      "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
      "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
      "full_attention"],
    "max_position_embeddings": 131072, "model_type": "gemma4_text", "num_attention_heads": 8, "num_experts": null,
    "num_global_key_value_heads": null, "num_hidden_layers": 35, "num_key_value_heads": 1,
    "num_kv_shared_layers": 20, "rms_norm_eps": 1e-06,
    "rope_parameters": {
      "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
      "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}},
    "sliding_window": 512, "tie_word_embeddings": true, "top_k_experts": null,
    "use_bidirectional_attention": null, "use_double_wide_mlp": true, "vocab_size": 262144,
    "vocab_size_per_layer_input": 262144}
})";

// The text configuration of google/gemma-4-12B-it (gemma4_unified), as
// published with its QAT checkpoints; the vision and audio configs omitted.
static const char* kGemma4_12BConfig = R"({
  "architectures": ["Gemma4UnifiedForConditionalGeneration"], "model_type": "gemma4_unified",
  "eos_token_id": [1, 106], "tie_word_embeddings": true,
  "text_config": {
    "attention_bias": false, "attention_dropout": 0.0, "attention_k_eq_v": true, "bos_token_id": 2,
    "dtype": "bfloat16", "enable_moe_block": false, "eos_token_id": 1, "final_logit_softcapping": 30.0,
    "global_head_dim": 512, "head_dim": 256, "hidden_activation": "gelu_pytorch_tanh", "hidden_size": 3840,
    "hidden_size_per_layer_input": 0, "initializer_range": 0.02, "intermediate_size": 15360,
    "layer_types": [
      "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
      "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
      "sliding_attention", "full_attention", "sliding_attention", "sliding_attention", "sliding_attention",
      "sliding_attention", "sliding_attention", "full_attention", "sliding_attention", "sliding_attention",
      "sliding_attention", "sliding_attention", "sliding_attention", "full_attention", "sliding_attention",
      "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
      "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
      "full_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
      "sliding_attention", "full_attention", "sliding_attention", "sliding_attention", "sliding_attention",
      "sliding_attention", "sliding_attention", "full_attention"],
    "max_position_embeddings": 262144, "model_type": "gemma4_unified_text", "moe_intermediate_size": null,
    "num_attention_heads": 16, "num_experts": null, "num_global_key_value_heads": 1, "num_hidden_layers": 48,
    "num_key_value_heads": 8, "num_kv_shared_layers": 0, "pad_token_id": 0, "rms_norm_eps": 1e-06,
    "rope_parameters": {
      "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
      "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}},
    "sliding_window": 1024, "tie_word_embeddings": true, "top_k_experts": null,
    "use_bidirectional_attention": "vision", "use_cache": true, "use_double_wide_mlp": false,
    "vocab_size": 262144, "vocab_size_per_layer_input": 0}
})";

// mlx-community/gemma-3-4b-it-4bit's config: the text fields not listed take
// Transformers' Gemma3TextConfig defaults.
static const char* kGemma3_4BConfig = R"({
  "architectures": ["Gemma3ForConditionalGeneration"], "boi_token_index": 255999, "eoi_token_index": 256000,
  "eos_token_id": [1, 106], "image_token_index": 262144, "initializer_range": 0.02, "mm_tokens_per_image": 256,
  "model_type": "gemma3", "quantization": {"group_size": 64, "bits": 4},
  "text_config": {"hidden_size": 2560, "intermediate_size": 10240, "model_type": "gemma3_text",
                  "num_hidden_layers": 34, "rope_scaling": {"factor": 8.0, "rope_type": "linear"},
                  "sliding_window": 1024},
  "torch_dtype": "bfloat16", "transformers_version": "4.50.0.dev0",
  "vision_config": {"hidden_size": 1152, "image_size": 896, "intermediate_size": 4304,
                    "model_type": "siglip_vision_model", "num_attention_heads": 16, "num_hidden_layers": 27,
                    "patch_size": 14, "vision_use_head": false, "skip_vision": true}
})";

void test_gemma3_config() {
  const DecoderConfig c = DecoderConfig::from_json(Json::parse(kGemma3_4BConfig));
  EXPECT(c.architecture == "gemma3" && c.num_layers == 34 && c.hidden_size == 2560);
  EXPECT(c.vocab_size == 262208 && c.num_heads == 8 && c.num_kv_heads == 4 && c.head_dim == 256);
  EXPECT(c.attn_scale == 0.0625f && c.sliding_window == 1024 && c.eos_token_ids == std::vector<int32_t>({1, 106}));
  EXPECT(c.embed_scale == 50.5f);  // sqrt(2560) rounded to BF16
  EXPECT(c.rope_scaling.kind == RopeScaling::Kind::Linear && c.rope_scaling.factor == 8.0);
  for (int l = 0; l < c.num_layers; ++l) EXPECT(c.layer_is_sliding[static_cast<size_t>(l)] == (l % 6 != 5));
}

void test_gemma4_config() {
  const DecoderConfig c = DecoderConfig::from_json(Json::parse(kGemma4E2BConfig));
  EXPECT(c.architecture == "gemma4" && c.num_layers == 35);
  EXPECT(c.per_layer_embed_scale == 16.0f && c.per_layer_input_scale == 0.70703125f);  // BF16-rounded 2^-0.5
  EXPECT(c.eos_token_ids == std::vector<int32_t>({1, 106, 50}));
  EXPECT(c.embed_scale == 39.25f);  // sqrt(1536) rounded to BF16
  EXPECT(c.norm_offset == 0.0f && c.attn_scale == 1.0f && c.v_norm && c.per_layer_input == 256);
  for (int l = 0; l < c.num_layers; ++l) {
    const bool full = l % 5 == 4;
    EXPECT(c.layer_is_sliding[static_cast<size_t>(l)] == !full);
    EXPECT(c.head_dim_of(l) == (full ? 512 : 256) && c.kv_heads_of(l) == 1 && !c.k_eq_v(l));
    // Layers 15-34 attend over the last unshared layer of their kind: 13 or 14.
    EXPECT(c.kv_source(l) == (l < 15 ? l : full ? 14 : 13));
    EXPECT(c.intermediate_of(l) == (l < 15 ? 6144 : 12288));
  }
  const std::vector<double> global = c.rope_inv_freq(false), local = c.rope_inv_freq(true);
  EXPECT(global.size() == 256 && local.size() == 128);
  int rotated = 0;
  for (double f : global) rotated += f != 0.0;
  EXPECT(rotated == 64 && global[0] == 1.0 && global[63] != 0.0 && global[64] == 0.0);
  EXPECT(std::fabs(global[1] / std::pow(1e6, -2.0 / 512) - 1.0) < 1e-12);
  EXPECT(std::fabs(local[1] / std::pow(1e4, -2.0 / 256) - 1.0) < 1e-12 && local[127] != 0.0);

  // The same document with text_config fields replaced.
  auto with = [](std::initializer_list<std::pair<const char*, const char*>> changes) {
    std::string text = kGemma4E2BConfig;
    for (const auto& [key, value] : changes) {
      const std::string field = "\"" + std::string(key) + "\": ";
      const size_t at = text.find(field) + field.size();
      text.replace(at, text.find_first_of(",}", at) - at, value);
    }
    return Json::parse(text);
  };
  EXPECT(throws([&] { DecoderConfig::from_json(with({{"enable_moe_block", "true"}})); }));
  EXPECT(throws([&] { DecoderConfig::from_json(with({{"use_bidirectional_attention", "true"}})); }));
  EXPECT(throws([&] { DecoderConfig::from_json(with({{"num_kv_shared_layers", "35"}})); }));
  // num_global_key_value_heads applies to k_eq_v (full) layers only.
  EXPECT(DecoderConfig::from_json(with({{"num_global_key_value_heads", "4"}})).kv_heads_of(4) == 1);
  const DecoderConfig keqv =
      DecoderConfig::from_json(with({{"attention_k_eq_v", "true"}, {"num_global_key_value_heads", "4"}}));
  EXPECT(keqv.k_eq_v(4) && !keqv.k_eq_v(3) && keqv.kv_heads_of(4) == 4 && keqv.kv_heads_of(3) == 1);
  EXPECT(keqv.kv_heads_of(34) == 4 && keqv.kv_source(34) == 14);
  // Without global_head_dim, full layers are 512 wide, as Transformers and
  // MLX-LM default it.
  std::string no_global = kGemma4E2BConfig;
  const std::string global_field = "\"global_head_dim\": 512, ";
  no_global.erase(no_global.find(global_field), global_field.size());
  EXPECT(DecoderConfig::from_json(Json::parse(no_global)).head_dim_of(4) == 512);
  EXPECT(throws([&] { DecoderConfig::from_json(with({{"use_bidirectional_attention", "\"all\""}})); }));

  // Gemma 4 12B: 48 layers, every sixth full; 16 query heads over 8 KV heads
  // of 256 on sliding layers, and over one 512-wide head whose values are its
  // keys on full layers; no per-layer inputs, KV sharing or experts.
  const DecoderConfig g12 = DecoderConfig::from_json(Json::parse(kGemma4_12BConfig));
  EXPECT(g12.architecture == "gemma4_unified" && g12.num_layers == 48 && g12.hidden_size == 3840);
  EXPECT(g12.num_heads == 16 && g12.per_layer_input == 0 && g12.num_experts == 0 && g12.sliding_window == 1024);
  EXPECT(g12.final_logit_softcapping == 30.0f && g12.eos_token_ids == std::vector<int32_t>({1, 106}));
  EXPECT(g12.image_blocks == DecoderConfig::ImageBlocks::SlidingLayers);
  for (int l = 0; l < g12.num_layers; ++l) {
    const bool full = l % 6 == 5;
    EXPECT(g12.layer_is_sliding[static_cast<size_t>(l)] == !full && g12.kv_source(l) == l);
    EXPECT(g12.head_dim_of(l) == (full ? 512 : 256) && g12.kv_heads_of(l) == (full ? 1 : 8));
    EXPECT(g12.k_eq_v(l) == full && g12.intermediate_of(l) == 15360);
  }
  // A text_config without its own model_type takes the document's.
  std::string untyped = kGemma4_12BConfig;
  const std::string text_type = "\"model_type\": \"gemma4_unified_text\", ";
  untyped.erase(untyped.find(text_type), text_type.size());
  EXPECT(DecoderConfig::from_json(Json::parse(untyped)).architecture == "gemma4_unified");
  // Its defaults are Transformers' Gemma4UnifiedTextConfig's: a 1024-token
  // window, "vision" attention and every sixth layer full.
  std::string bare = kGemma4_12BConfig;
  for (const char* field : {"\"sliding_window\": 1024, ", "\"use_bidirectional_attention\": \"vision\", "}) {
    bare.erase(bare.find(field), std::string(field).size());
  }
  const size_t types = bare.find("\"layer_types\": [");
  bare.erase(types, bare.find("],", types) + 2 - types);
  const DecoderConfig defaults = DecoderConfig::from_json(Json::parse(bare));
  EXPECT(defaults.sliding_window == 1024 && defaults.image_blocks == DecoderConfig::ImageBlocks::SlidingLayers);
  for (int l = 0; l < defaults.num_layers; ++l) {
    EXPECT(defaults.layer_is_sliding[static_cast<size_t>(l)] == (l % 6 != 5));
  }
}

// The text fields of openai/gpt-oss-20b's config as mlx-community publishes it.
static const char* kGptOss20BConfig = R"({
  "attention_bias": true, "head_dim": 64, "hidden_act": "silu", "hidden_size": 2880, "intermediate_size": 2880,
  "initial_context_length": 4096, "max_position_embeddings": 131072, "model_type": "gpt_oss",
  "num_attention_heads": 64, "num_experts_per_tok": 4, "experts_per_token": 4, "num_hidden_layers": 24,
  "num_key_value_heads": 8, "num_local_experts": 32, "rms_norm_eps": 1e-05, "rope_theta": 150000,
  "rope_scaling": {"beta_fast": 32.0, "beta_slow": 1.0, "factor": 32.0, "original_max_position_embeddings": 4096,
                   "rope_type": "yarn", "truncate": false},
  "sliding_window": 128, "swiglu_limit": 7.0, "tie_word_embeddings": false, "vocab_size": 201088,
  "eos_token_id": 200002,
  "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention",
    "sliding_attention", "full_attention", "sliding_attention", "full_attention", "sliding_attention",
    "full_attention", "sliding_attention", "full_attention", "sliding_attention", "full_attention",
    "sliding_attention", "full_attention", "sliding_attention", "full_attention", "sliding_attention",
    "full_attention", "sliding_attention", "full_attention", "sliding_attention", "full_attention"]
})";

void test_gpt_oss_config() {
  const DecoderConfig c = DecoderConfig::from_json(Json::parse(kGptOss20BConfig));
  EXPECT(c.architecture == "gpt_oss" && c.num_layers == 24 && c.num_experts == 32 && c.experts_per_token == 4);
  EXPECT(c.moe_intermediate == 2880 && c.sliding_window == 128 && c.qkv_bias && c.o_bias && c.attention_sinks);
  EXPECT(c.router == DecoderConfig::Router::TopKSoftmax && c.router_module == "mlp.router" && c.expert_bias);
  EXPECT(c.activation == Activation::ClampedSwiglu && c.swiglu_limit == 7.0f);
  for (int l = 0; l < 24; ++l) EXPECT(c.layer_is_sliding[static_cast<size_t>(l)] == (l % 2 == 0) && c.is_moe(l));
  EXPECT(c.eos_token_ids == std::vector<int32_t>({200002}));
  // YaRN's attention factor 0.1 ln 32 + 1, squared into the logit scale.
  const double factor = 0.1 * std::log(32.0) + 1.0;
  EXPECT(std::fabs(c.attn_scale / (factor * factor / 8.0) - 1.0) < 1e-6);
  // Untruncated ramp between dimensions 8.09 and 17.4: pairs below extrapolate,
  // pairs above interpolate (divide by 32), pairs between mix.
  const std::vector<double> inv = c.rope_inv_freq(true);
  auto plain = [](int i) { return std::pow(150000.0, -2.0 * i / 64); };
  EXPECT(inv.size() == 32 && inv[0] == 1.0 && std::fabs(inv[8] / plain(8) - 1.0) < 1e-12);
  EXPECT(std::fabs(inv[18] / (plain(18) / 32) - 1.0) < 1e-12 && std::fabs(inv[31] / (plain(31) / 32) - 1.0) < 1e-12);
  const double pi = 3.14159265358979323846;
  const double low = 64 * std::log(4096 / (32 * 2 * pi)) / (2 * std::log(150000.0));
  const double high = 64 * std::log(4096 / (2 * pi)) / (2 * std::log(150000.0));
  const double ramp = (12 - low) / (high - low);
  EXPECT(std::fabs(inv[12] / (plain(12) / 32 * ramp + plain(12) * (1 - ramp)) - 1.0) < 1e-12);
}

// mlx-community/GLM-4.5-Air-4bit's config.json, as published.
static const char* kGlm45AirConfig = R"({
  "architectures": ["Glm4MoeForCausalLM"], "attention_bias": true, "attention_dropout": 0.0,
  "eos_token_id": [151329, 151336, 151338], "first_k_dense_replace": 1, "head_dim": 128, "hidden_act": "silu",
  "hidden_size": 4096, "initializer_range": 0.02, "intermediate_size": 10944, "max_position_embeddings": 131072,
  "model_type": "glm4_moe", "moe_intermediate_size": 1408, "n_group": 1, "n_routed_experts": 128,
  "n_shared_experts": 1, "norm_topk_prob": true, "num_attention_heads": 96, "num_experts_per_tok": 8,
  "num_hidden_layers": 46, "num_key_value_heads": 8, "num_nextn_predict_layers": 1, "pad_token_id": 151329,
  "partial_rotary_factor": 0.5, "quantization": {"group_size": 64, "bits": 4},
  "quantization_config": {"group_size": 64, "bits": 4}, "rms_norm_eps": 1e-05, "rope_scaling": null,
  "rope_theta": 1000000, "routed_scaling_factor": 1.0, "tie_word_embeddings": false, "topk_group": 1,
  "torch_dtype": "bfloat16", "transformers_version": "4.54.0", "use_cache": true, "use_qk_norm": false,
  "vocab_size": 151552
})";

void test_glm_config() {
  const DecoderConfig c = DecoderConfig::from_json(Json::parse(kGlm45AirConfig));
  EXPECT(c.architecture == "glm4_moe" && c.num_layers == 46 && c.num_experts == 128 && c.experts_per_token == 8);
  EXPECT(c.router == DecoderConfig::Router::SigmoidGrouped && c.n_group == 1 && c.routed_scaling == 1.0f);
  EXPECT(c.shared_intermediate == 1408 && c.moe_intermediate == 1408 && c.norm_topk_prob);
  EXPECT(c.qkv_bias && !c.o_bias && !c.qk_norm && c.rotary_dim == 64);
  EXPECT(!c.is_moe(0) && c.is_moe(1) && c.is_moe(45) && c.intermediate_size == 10944);
  EXPECT(c.eos_token_ids == std::vector<int32_t>({151329, 151336, 151338}));
  // RoPE over the first 64 of 128 dimensions, exponents over 64.
  const std::vector<double> inv = c.rope_inv_freq(false);
  EXPECT(inv.size() == 32 && inv[0] == 1.0 && std::fabs(inv[1] / std::pow(1e6, -2.0 / 64) - 1.0) < 1e-12);
}

// deepseek-ai/DeepSeek-V3's config.json, as published (FP8 weights; the
// config alone parses).
static const char* kDeepseekV3Config = R"({
  "architectures": ["DeepseekV3ForCausalLM"], "attention_bias": false, "attention_dropout": 0.0, "bos_token_id": 0,
  "eos_token_id": 1, "ep_size": 1, "first_k_dense_replace": 3, "hidden_act": "silu", "hidden_size": 7168,
  "initializer_range": 0.02, "intermediate_size": 18432, "kv_lora_rank": 512, "max_position_embeddings": 163840,
  "model_type": "deepseek_v3", "moe_intermediate_size": 2048, "moe_layer_freq": 1, "n_group": 8,
  "n_routed_experts": 256, "n_shared_experts": 1, "norm_topk_prob": true, "num_attention_heads": 128,
  "num_experts_per_tok": 8, "num_hidden_layers": 61, "num_key_value_heads": 128, "num_nextn_predict_layers": 1,
  "q_lora_rank": 1536, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64,
  "quantization_config": {"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8",
                          "weight_block_size": [128, 128]},
  "rms_norm_eps": 1e-06, "rope_scaling": {"beta_fast": 32, "beta_slow": 1, "factor": 40, "mscale": 1.0,
  "mscale_all_dim": 1.0, "original_max_position_embeddings": 4096, "type": "yarn"}, "rope_theta": 10000,
  "routed_scaling_factor": 2.5, "scoring_func": "sigmoid", "tie_word_embeddings": false, "topk_group": 4,
  "topk_method": "noaux_tc", "torch_dtype": "bfloat16", "transformers_version": "4.33.1", "use_cache": true,
  "v_head_dim": 128, "vocab_size": 129280
})";

// mlx-community/DeepSeek-V2-Lite-Chat-4bit-mlx's config.json, as published.
static const char* kDeepseekV2LiteConfig = R"({
  "architectures": ["DeepseekV2ForCausalLM"], "attention_bias": false, "attention_dropout": 0.0,
  "aux_loss_alpha": 0.001, "bos_token_id": 100000, "eos_token_id": 100001, "first_k_dense_replace": 1,
  "hidden_act": "silu", "hidden_size": 2048, "initializer_range": 0.02, "intermediate_size": 10944,
  "kv_lora_rank": 512, "max_position_embeddings": 163840, "model_type": "deepseek_v2",
  "moe_intermediate_size": 1408, "moe_layer_freq": 1, "n_group": 1, "n_routed_experts": 64, "n_shared_experts": 2,
  "norm_topk_prob": false, "num_attention_heads": 16, "num_experts_per_tok": 6, "num_hidden_layers": 27,
  "num_key_value_heads": 16, "pretraining_tp": 1, "q_lora_rank": null, "qk_nope_head_dim": 128,
  "qk_rope_head_dim": 64, "quantization": {"group_size": 64, "bits": 4}, "rms_norm_eps": 1e-06,
  "rope_scaling": {"beta_fast": 32, "beta_slow": 1, "factor": 40, "mscale": 0.707, "mscale_all_dim": 0.707,
                   "original_max_position_embeddings": 4096, "type": "yarn"},
  "rope_theta": 10000, "routed_scaling_factor": 1.0, "scoring_func": "softmax", "seq_aux": true,
  "tie_word_embeddings": false, "topk_group": 1, "topk_method": "greedy", "torch_dtype": "bfloat16",
  "transformers_version": "4.33.1", "use_cache": true, "v_head_dim": 128, "vocab_size": 102400
})";

// moonshotai/Moonlight-16B-A3B-Instruct's config.json, as published.
static const char* kMoonlightConfig = R"({
  "architectures": ["DeepseekV3ForCausalLM"], "attention_bias": false, "attention_dropout": 0.0,
  "aux_loss_alpha": 0.001, "bos_token_id": 163584, "eos_token_id": 163586, "ep_size": 1, "first_k_dense_replace": 1,
  "hidden_act": "silu", "hidden_size": 2048, "initializer_range": 0.02, "intermediate_size": 11264,
  "kv_lora_rank": 512, "max_position_embeddings": 8192, "model_type": "deepseek_v3", "moe_intermediate_size": 1408,
  "moe_layer_freq": 1, "n_group": 1, "n_routed_experts": 64, "n_shared_experts": 2, "norm_topk_prob": true,
  "num_attention_heads": 16, "num_experts_per_tok": 6, "num_hidden_layers": 27, "num_key_value_heads": 16,
  "num_nextn_predict_layers": 0, "pretraining_tp": 1, "q_lora_rank": null, "qk_nope_head_dim": 128,
  "qk_rope_head_dim": 64, "rms_norm_eps": 1e-05, "rope_theta": 50000.0, "routed_scaling_factor": 2.446,
  "scoring_func": "sigmoid", "seq_aux": true, "tie_word_embeddings": false, "topk_group": 1,
  "topk_method": "noaux_tc", "torch_dtype": "bfloat16", "transformers_version": "4.46.3", "use_cache": true,
  "v_head_dim": 128, "vocab_size": 163840
})";

// moonshotai/Kimi-K2-Instruct's config.json, as published.
static const char* kKimiK2Config = R"({
  "architectures": ["DeepseekV3ForCausalLM"], "attention_bias": false, "attention_dropout": 0.0,
  "aux_loss_alpha": 0.001, "bos_token_id": 163584, "eos_token_id": 163585, "first_k_dense_replace": 1,
  "hidden_act": "silu", "hidden_size": 7168, "initializer_range": 0.02, "intermediate_size": 18432,
  "kv_lora_rank": 512, "max_position_embeddings": 131072, "model_type": "kimi_k2", "moe_intermediate_size": 2048,
  "moe_layer_freq": 1, "n_group": 1, "n_routed_experts": 384, "n_shared_experts": 1, "norm_topk_prob": true,
  "num_attention_heads": 64, "num_experts_per_tok": 8, "num_hidden_layers": 61, "num_key_value_heads": 64,
  "num_nextn_predict_layers": 0, "pretraining_tp": 1, "q_lora_rank": 1536, "qk_nope_head_dim": 128,
  "qk_rope_head_dim": 64, "quantization_config": {"activation_scheme": "dynamic", "fmt": "e4m3",
  "quant_method": "fp8", "weight_block_size": [128, 128]}, "rms_norm_eps": 1e-06, "rope_theta": 50000.0,
  "routed_scaling_factor": 2.827, "rope_scaling": {"beta_fast": 1.0, "beta_slow": 1.0, "factor": 32.0,
  "mscale": 1.0, "mscale_all_dim": 1.0, "original_max_position_embeddings": 4096, "type": "yarn"},
  "scoring_func": "sigmoid", "seq_aux": true, "tie_word_embeddings": false, "topk_group": 1,
  "topk_method": "noaux_tc", "torch_dtype": "bfloat16", "transformers_version": "4.48.3", "use_cache": true,
  "v_head_dim": 128, "vocab_size": 163840
})";

// zai-org/GLM-4.7-Flash's config.json, as published.
static const char* kGlm47FlashConfig = R"({
  "architectures": ["Glm4MoeLiteForCausalLM"], "attention_bias": false, "attention_dropout": 0.0,
  "pad_token_id": 154820, "eos_token_id": [154820, 154827, 154829], "hidden_act": "silu", "hidden_size": 2048,
  "intermediate_size": 10240, "max_position_embeddings": 202752, "model_type": "glm4_moe_lite",
  "moe_intermediate_size": 1536, "topk_method": "noaux_tc", "norm_topk_prob": true, "num_attention_heads": 20,
  "n_group": 1, "topk_group": 1, "n_routed_experts": 64, "n_shared_experts": 1, "routed_scaling_factor": 1.8,
  "num_experts_per_tok": 4, "first_k_dense_replace": 1, "num_hidden_layers": 47, "num_key_value_heads": 20,
  "num_nextn_predict_layers": 1, "partial_rotary_factor": 1.0, "rms_norm_eps": 1e-05, "rope_scaling": null,
  "rope_theta": 1000000, "tie_word_embeddings": false, "dtype": "bfloat16", "transformers_version": "5.0.0rc0",
  "q_lora_rank": 768, "kv_lora_rank": 512, "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
  "vocab_size": 154880
})";

void test_deepseek_configs() {
  const double pi = 3.14159265358979323846;
  auto mscale = [](double factor, double m) { return 0.1 * m * std::log(factor) + 1.0; };
  auto plain = [](double base, int i) { return std::pow(base, -2.0 * i / 64); };

  const DecoderConfig v3 = DecoderConfig::from_json(Json::parse(kDeepseekV3Config));
  EXPECT(v3.architecture == "deepseek_v3" && v3.mla() && v3.num_layers == 61 && v3.num_heads == 128);
  EXPECT(v3.kv_lora_rank == 512 && v3.q_lora_rank == 1536 && v3.latent_width() == 576 && v3.head_dim == 192);
  EXPECT(v3.qk_nope_dim == 128 && v3.qk_rope_dim == 64 && v3.v_head_dim == 128 && v3.rotary_dim == 64);
  EXPECT(v3.rope_pairs && v3.rope_factor == 1.0f);
  // The softmax scale takes mscale(40, 1) squared; the attention factor is 1.
  EXPECT(std::fabs(v3.attn_scale / (std::pow(mscale(40, 1.0), 2) / std::sqrt(192.0)) - 1.0) < 1e-6);
  EXPECT(v3.router == DecoderConfig::Router::SigmoidGrouped && v3.exclude_dropped_groups);
  EXPECT(v3.num_experts == 256 && v3.experts_per_token == 8 && v3.n_group == 8 && v3.topk_group == 4);
  EXPECT(v3.moe_intermediate == 2048 && v3.shared_intermediate == 2048 && v3.routed_scaling == 2.5f && v3.norm_topk_prob);
  EXPECT(!v3.is_moe(2) && v3.is_moe(3) && v3.is_moe(60));
  // YaRN over the 64 rope dimensions: the ramp runs from floor(10.5) to
  // ceil(22.5); below it frequencies extrapolate, above it they interpolate.
  const std::vector<double> inv = v3.rope_inv_freq(false);
  EXPECT(inv.size() == 32 && inv[0] == 1.0 && std::fabs(inv[9] / plain(1e4, 9) - 1.0) < 1e-12);
  EXPECT(std::fabs(inv[23] / (plain(1e4, 23) / 40) - 1.0) < 1e-12 && std::fabs(inv[31] / (plain(1e4, 31) / 40) - 1.0) < 1e-12);
  const double low = std::floor(64 * std::log(4096 / (32 * 2 * pi)) / (2 * std::log(1e4)));
  const double high = std::ceil(64 * std::log(4096 / (2 * pi)) / (2 * std::log(1e4)));
  EXPECT(low == 10.0 && high == 23.0);
  const double ramp = (16 - low) / (high - low);
  EXPECT(std::fabs(inv[16] / (plain(1e4, 16) / 40 * ramp + plain(1e4, 16) * (1 - ramp)) - 1.0) < 1e-12);

  const DecoderConfig v2 = DecoderConfig::from_json(Json::parse(kDeepseekV2LiteConfig));
  EXPECT(v2.architecture == "deepseek_v2" && v2.mla() && v2.q_lora_rank == 0 && v2.num_heads == 16 && v2.rope_pairs);
  EXPECT(v2.router == DecoderConfig::Router::Softmax && v2.n_group == 1 && !v2.exclude_dropped_groups);
  EXPECT(v2.num_experts == 64 && v2.experts_per_token == 6 && v2.shared_intermediate == 2816 && !v2.norm_topk_prob);
  EXPECT(v2.routed_scaling == 1.0f && v2.rope_factor == 1.0f && !v2.is_moe(0) && v2.is_moe(1));
  EXPECT(std::fabs(v2.attn_scale / (std::pow(mscale(40, 0.707), 2) / std::sqrt(192.0)) - 1.0) < 1e-6);

  const DecoderConfig moon = DecoderConfig::from_json(Json::parse(kMoonlightConfig));
  EXPECT(moon.architecture == "deepseek_v3" && moon.q_lora_rank == 0 && moon.rms_norm_eps == 1e-5f);
  EXPECT(moon.rope_scaling.kind == RopeScaling::Kind::None && std::fabs(moon.attn_scale * std::sqrt(192.0) - 1.0) < 1e-6);
  EXPECT(moon.routed_scaling == 2.446f && moon.shared_intermediate == 2816 && moon.n_group == 1);
  EXPECT(moon.eos_token_ids == std::vector<int32_t>({163586}));

  const DecoderConfig kimi = DecoderConfig::from_json(Json::parse(kKimiK2Config));
  EXPECT(kimi.architecture == "deepseek_v3" && kimi.num_experts == 384 && kimi.num_heads == 64);
  EXPECT(std::fabs(kimi.attn_scale / (std::pow(mscale(32, 1.0), 2) / std::sqrt(192.0)) - 1.0) < 1e-6);
  // beta_fast = beta_slow = 1: the ramp spans the one dimension around 19.2.
  const std::vector<double> k_inv = kimi.rope_inv_freq(false);
  EXPECT(std::fabs(k_inv[18] / plain(5e4, 18) - 1.0) < 1e-12 && std::fabs(k_inv[20] / (plain(5e4, 20) / 32) - 1.0) < 1e-12);

  // GLM-4.7-Flash: V3's latent attention and routing, values wider than the
  // unrotated keys, the latent norms at 1e-6 under rms_norm_eps 1e-5.
  const DecoderConfig glm = DecoderConfig::from_json(Json::parse(kGlm47FlashConfig));
  EXPECT(glm.architecture == "glm4_moe_lite" && glm.mla() && glm.num_heads == 20 && glm.q_lora_rank == 768);
  EXPECT(glm.head_dim == 256 && glm.v_head_dim == 256 && glm.latent_width() == 576 && glm.rope_pairs);
  EXPECT(glm.rms_norm_eps == 1e-5f && glm.latent_norm_eps == 1e-6f && glm.rope_factor == 1.0f);
  EXPECT(std::fabs(glm.attn_scale * std::sqrt(256.0) - 1.0) < 1e-6);
  EXPECT(glm.router == DecoderConfig::Router::SigmoidGrouped && glm.exclude_dropped_groups && glm.n_group == 1);
  EXPECT(glm.num_experts == 64 && glm.experts_per_token == 4 && glm.shared_intermediate == 1536);
  EXPECT(glm.routed_scaling == 1.8f && glm.norm_topk_prob && !glm.is_moe(0) && glm.is_moe(1) && glm.is_moe(46));
  EXPECT(glm.eos_token_ids == std::vector<int32_t>({154820, 154827, 154829}));
  const std::vector<double> g_inv = glm.rope_inv_freq(false);
  EXPECT(g_inv.size() == 32 && std::fabs(g_inv[1] / std::pow(1e6, -2.0 / 64) - 1.0) < 1e-12);
}

// The text configuration of Qwen/Qwen3.5-0.8B (Transformers' BF16 layout), as
// published; vision_config omitted.
static const char* kQwen35_08BConfig = R"({
  "architectures": ["Qwen3_5ForConditionalGeneration"], "image_token_id": 248056, "model_type": "qwen3_5",
  "text_config": {
    "attention_bias": false, "attention_dropout": 0.0, "attn_output_gate": true, "dtype": "bfloat16",
    "eos_token_id": 248044, "full_attention_interval": 4, "head_dim": 256, "hidden_act": "silu",
    "hidden_size": 1024, "initializer_range": 0.02, "intermediate_size": 3584,
    "layer_types": [
      "linear_attention", "linear_attention", "linear_attention", "full_attention", "linear_attention",
      "linear_attention", "linear_attention", "full_attention", "linear_attention", "linear_attention",
      "linear_attention", "full_attention", "linear_attention", "linear_attention", "linear_attention",
      "full_attention", "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
    "linear_num_value_heads": 16, "linear_value_head_dim": 128, "max_position_embeddings": 262144,
    "mlp_only_layers": [], "model_type": "qwen3_5_text", "mtp_num_hidden_layers": 1,
    "mtp_use_dedicated_embeddings": false, "num_attention_heads": 8, "num_hidden_layers": 24,
    "num_key_value_heads": 2, "rms_norm_eps": 1e-06, "tie_word_embeddings": true, "use_cache": true,
    "vocab_size": 248320, "mamba_ssm_dtype": "float32",
    "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "rope_type": "default",
                        "rope_theta": 10000000, "partial_rotary_factor": 0.25}},
  "tie_word_embeddings": true, "transformers_version": "4.57.0.dev0", "video_token_id": 248057,
  "vision_end_token_id": 248054, "vision_start_token_id": 248053
})";

// The text configuration of mlx-community/Qwen3.5-35B-A3B-4bit, as
// published; vision_config omitted.
static const char* kQwen35_35BA3BConfig = R"({
  "architectures": ["Qwen3_5MoeForConditionalGeneration"], "eos_token_id": [248046, 248044],
  "image_token_id": 248056, "model_type": "qwen3_5_moe",
  "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
  "quantization_config": {"group_size": 64, "bits": 4, "mode": "affine"},
  "text_config": {
    "attention_bias": false, "attention_dropout": 0.0, "attn_output_gate": true, "dtype": "bfloat16",
    "eos_token_id": 248044, "full_attention_interval": 4, "head_dim": 256, "hidden_act": "silu",
    "hidden_size": 2048, "initializer_range": 0.02,
    "layer_types": [
      "linear_attention", "linear_attention", "linear_attention", "full_attention", "linear_attention",
      "linear_attention", "linear_attention", "full_attention", "linear_attention", "linear_attention",
      "linear_attention", "full_attention", "linear_attention", "linear_attention", "linear_attention",
      "full_attention", "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention", "linear_attention",
      "linear_attention", "linear_attention", "full_attention", "linear_attention", "linear_attention",
      "linear_attention", "full_attention", "linear_attention", "linear_attention", "linear_attention",
      "full_attention", "linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
    "linear_num_value_heads": 32, "linear_value_head_dim": 128, "max_position_embeddings": 262144,
    "mlp_only_layers": [], "model_type": "qwen3_5_moe_text", "moe_intermediate_size": 512,
    "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": false, "num_attention_heads": 16,
    "num_experts": 256, "num_experts_per_tok": 8, "num_hidden_layers": 40, "num_key_value_heads": 2,
    "rms_norm_eps": 1e-06, "router_aux_loss_coef": 0.001, "shared_expert_intermediate_size": 512,
    "use_cache": true, "vocab_size": 248320, "mamba_ssm_dtype": "float32",
    "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "rope_type": "default",
                        "rope_theta": 10000000, "partial_rotary_factor": 0.25}},
  "tie_word_embeddings": false, "transformers_version": "4.57.0.dev0", "video_token_id": 248057,
  "vision_end_token_id": 248054, "vision_start_token_id": 248053
})";

// Qwen/Qwen3.8-27B's config, as published (Transformers 5's layout, as
// lmstudio-community's and mlx-community's MLX conversions keep it).
static const char* kQwen38_27BConfig = R"({
  "architectures": ["Qwen3_5ForConditionalGeneration"], "image_token_id": 248056, "language_model_only": false,
  "model_type": "qwen3_5",
  "text_config": {
    "attention_bias": false, "attention_dropout": 0.0, "attn_output_gate": true, "bos_token_id": 248044,
    "dtype": "bfloat16", "eos_token_id": 248044, "full_attention_interval": 4, "head_dim": 256,
    "hidden_act": "silu", "hidden_size": 5120, "initializer_range": 0.02, "intermediate_size": 17408,
    "layer_types": [
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
    "linear_num_value_heads": 48, "linear_value_head_dim": 128, "mamba_ssm_dtype": "float32",
    "max_position_embeddings": 262144, "model_type": "qwen3_5_text", "mtp_num_hidden_layers": 1,
    "mtp_use_dedicated_embeddings": false, "num_attention_heads": 24, "num_hidden_layers": 64,
    "num_key_value_heads": 4, "output_gate_type": "swish", "pad_token_id": null, "partial_rotary_factor": 0.25,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25,
                        "rope_theta": 10000000, "rope_type": "default"},
    "tie_word_embeddings": false, "use_cache": true, "vocab_size": 248320},
  "tie_word_embeddings": false, "transformers_version": "5.8.0.dev0", "video_token_id": 248057,
  "vision_config": {"deepstack_visual_indexes": [], "depth": 27, "hidden_act": "gelu_pytorch_tanh",
                    "hidden_size": 1152, "in_channels": 3, "initializer_range": 0.02, "intermediate_size": 4304,
                    "model_type": "qwen3_5", "num_heads": 16, "num_position_embeddings": 2304,
                    "out_hidden_size": 5120, "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2},
  "vision_end_token_id": 248054, "vision_start_token_id": 248053
})";

// Qwen/Qwen3-Next-80B-A3B-Instruct's config, as published.
static const char* kQwen3Next80BConfig = R"({
  "architectures": ["Qwen3NextForCausalLM"], "attention_dropout": 0.0, "bos_token_id": 151643,
  "decoder_sparse_step": 1, "eos_token_id": 151645, "full_attention_interval": 4, "head_dim": 256,
  "hidden_act": "silu", "hidden_size": 2048, "initializer_range": 0.02, "intermediate_size": 5120,
  "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
  "linear_num_value_heads": 32, "linear_value_head_dim": 128, "max_position_embeddings": 262144,
  "mlp_only_layers": [], "model_type": "qwen3_next", "moe_intermediate_size": 512, "norm_topk_prob": true,
  "num_attention_heads": 16, "num_experts": 512, "num_experts_per_tok": 10, "num_hidden_layers": 48,
  "num_key_value_heads": 2, "output_router_logits": false, "partial_rotary_factor": 0.25, "rms_norm_eps": 1e-06,
  "rope_scaling": null, "rope_theta": 10000000, "router_aux_loss_coef": 0.001,
  "shared_expert_intermediate_size": 512, "tie_word_embeddings": false, "torch_dtype": "bfloat16",
  "transformers_version": "4.57.0.dev0", "use_cache": true, "use_sliding_window": false, "vocab_size": 151936
})";

void test_qwen3_5_configs() {
  auto linear_every_fourth = [](const DecoderConfig& c) {
    for (int l = 0; l < c.num_layers; ++l) {
      if (c.is_linear(l) != ((l + 1) % 4 != 0)) return false;
    }
    return true;
  };
  // Partial RoPE: rotate-half within the first 64 of 256 dimensions, exponents over 64.
  auto rope_64_of_256 = [](const DecoderConfig& c) {
    const std::vector<double> inv = c.rope_inv_freq(false);
    return c.rotary_dim == 64 && inv.size() == 32 && std::fabs(inv[1] / std::pow(1e7, -2.0 / 64) - 1.0) < 1e-12;
  };

  const DecoderConfig small = DecoderConfig::from_json(Json::parse(kQwen35_08BConfig));
  EXPECT(small.architecture == "qwen3_5" && small.num_layers == 24 && small.hidden_size == 1024);
  EXPECT(small.num_heads == 8 && small.num_kv_heads == 2 && small.head_dim == 256 && small.qk_norm);
  EXPECT(small.attn_output_gate && !small.shared_expert_gate && small.intermediate_size == 3584);
  EXPECT(small.linear_k_heads == 16 && small.linear_v_heads == 16 && small.linear_k_dim == 128);
  EXPECT(small.linear_v_dim == 128 && small.linear_conv == 4 && small.linear_channels() == 6144);
  EXPECT(linear_every_fourth(small) && small.num_experts == 0 && !small.is_moe(0) && rope_64_of_256(small));
  EXPECT(std::fabs(small.attn_scale * 16.0f - 1.0f) < 1e-6f && small.eos_token_ids == std::vector<int32_t>({248044}));

  const DecoderConfig moe = DecoderConfig::from_json(Json::parse(kQwen35_35BA3BConfig));
  EXPECT(moe.architecture == "qwen3_5_moe" && moe.num_layers == 40 && moe.num_heads == 16);
  EXPECT(moe.linear_k_heads == 16 && moe.linear_v_heads == 32 && moe.linear_channels() == 8192);
  EXPECT(moe.num_experts == 256 && moe.experts_per_token == 8 && moe.moe_intermediate == 512);
  EXPECT(moe.shared_intermediate == 512 && moe.shared_expert_gate && moe.norm_topk_prob);
  EXPECT(moe.router == DecoderConfig::Router::Softmax && moe.routed_scaling == 1.0f);
  EXPECT(moe.is_moe(0) && moe.is_moe(3) && moe.is_moe(39) && linear_every_fourth(moe) && rope_64_of_256(moe));
  EXPECT(moe.eos_token_ids == std::vector<int32_t>({248046, 248044}));

  // Qwen3.8-27B is a Qwen3.5 model: 16 groups of three Gated DeltaNet layers
  // and one gated full-attention layer, 48 value heads over 16 key heads.
  const DecoderConfig q38 = DecoderConfig::from_json(Json::parse(kQwen38_27BConfig));
  EXPECT(q38.architecture == "qwen3_5" && q38.num_layers == 64 && q38.hidden_size == 5120);
  EXPECT(q38.num_heads == 24 && q38.num_kv_heads == 4 && q38.head_dim == 256 && q38.qk_norm);
  EXPECT(q38.attn_output_gate && q38.intermediate_size == 17408 && q38.num_experts == 0);
  EXPECT(q38.linear_k_heads == 16 && q38.linear_v_heads == 48 && q38.linear_k_dim == 128);
  EXPECT(q38.linear_v_dim == 128 && q38.linear_channels() == 10240 && q38.vocab_size == 248320);
  EXPECT(linear_every_fourth(q38) && rope_64_of_256(q38) && q38.eos_token_ids == std::vector<int32_t>({248044}));
  // output_gate_type names the Gated DeltaNet norm's gate: SiLU ("swish"),
  // as in Qwen3.5. Another activation fails closed.
  std::string silu_gate = kQwen38_27BConfig, sigmoid_gate = kQwen38_27BConfig;
  silu_gate.replace(silu_gate.find("\"swish\""), 7, "\"silu\"");
  sigmoid_gate.replace(sigmoid_gate.find("\"swish\""), 7, "\"sigmoid\"");
  EXPECT(DecoderConfig::from_json(Json::parse(silu_gate)).linear_channels() == 10240);
  EXPECT(throws([&] { DecoderConfig::from_json(Json::parse(sigmoid_gate)); }));

  const DecoderConfig next = DecoderConfig::from_json(Json::parse(kQwen3Next80BConfig));
  EXPECT(next.architecture == "qwen3_next" && next.num_layers == 48 && next.intermediate_size == 5120);
  EXPECT(next.num_experts == 512 && next.experts_per_token == 10 && next.norm_topk_prob && next.shared_expert_gate);
  EXPECT(next.is_moe(0) && next.is_moe(47) && linear_every_fourth(next) && rope_64_of_256(next));
  EXPECT(next.attn_output_gate && next.linear_v_heads == 32 && next.eos_token_ids == std::vector<int32_t>({151645}));

  // Interleaved M-RoPE over the 32 rotary frequencies, sections [11, 11, 10]:
  // rows at 1, 4, ..., 31, columns at 2, 5, ..., 29, time elsewhere.
  auto interleaved = [](const DecoderConfig& c) {
    if (c.rope_axes.size() != 32) return false;
    for (int i = 0; i < 32; ++i) {
      const int expected = i % 3 == 1 && i < 33 ? 1 : i % 3 == 2 && i < 30 ? 2 : 0;
      if (c.rope_axes[static_cast<size_t>(i)] != expected) return false;
    }
    return true;
  };
  EXPECT(interleaved(small) && interleaved(moe) && interleaved(q38) && next.rope_axes.empty());
  // Without mrope_section, Transformers and MLX-VLM use [11, 11, 10].
  std::string unsectioned = kQwen35_08BConfig;
  const std::string section = "\"mrope_section\": [11, 11, 10], ";
  unsectioned.erase(unsectioned.find(section), section.size());
  EXPECT(interleaved(DecoderConfig::from_json(Json::parse(unsectioned))));
  // Uneven sections [16, 6, 3]: rows at 1, 4, ..., 16, columns at 2, 5, 8.
  std::string uneven = kQwen35_08BConfig;
  uneven.replace(uneven.find("[11, 11, 10]"), 12, "[16, 6, 3]");
  const DecoderConfig custom = DecoderConfig::from_json(Json::parse(uneven));
  bool sections = custom.rope_axes.size() == 32;
  for (int i = 0; sections && i < 32; ++i) {
    const int expected = i % 3 == 1 && i < 18 ? 1 : i % 3 == 2 && i < 9 ? 2 : 0;
    sections = custom.rope_axes[static_cast<size_t>(i)] == expected;
  }
  EXPECT(sections);
  EXPECT(small.injection_rules(7).mrope && !small.injection_rules(7).bidirectional_blocks &&
         small.injection_rules(7).rope_offset == 7);
}

// Qwen/Qwen3-VL-2B-Instruct's config.json, as published.
static const char* kQwen3VL2BConfig = R"({
  "architectures": ["Qwen3VLForConditionalGeneration"], "image_token_id": 151655, "model_type": "qwen3_vl",
  "text_config": {
    "attention_bias": false, "attention_dropout": 0.0, "bos_token_id": 151643, "dtype": "bfloat16",
    "eos_token_id": 151645, "head_dim": 128, "hidden_act": "silu", "hidden_size": 2048, "initializer_range": 0.02,
    "intermediate_size": 6144, "max_position_embeddings": 262144, "model_type": "qwen3_vl_text",
    "num_attention_heads": 16, "num_hidden_layers": 28, "num_key_value_heads": 8, "rms_norm_eps": 1e-06,
    "rope_scaling": {"mrope_interleaved": true, "mrope_section": [24, 20, 20], "rope_type": "default"},
    "rope_theta": 5000000, "tie_word_embeddings": true, "use_cache": true, "vocab_size": 151936},
  "tie_word_embeddings": true, "transformers_version": "4.57.0.dev0", "video_token_id": 151656,
  "vision_config": {
    "deepstack_visual_indexes": [5, 11, 17], "depth": 24, "hidden_act": "gelu_pytorch_tanh", "hidden_size": 1024,
    "in_channels": 3, "initializer_range": 0.02, "intermediate_size": 4096, "model_type": "qwen3_vl",
    "num_heads": 16, "num_position_embeddings": 2304, "out_hidden_size": 2048, "patch_size": 16,
    "spatial_merge_size": 2, "temporal_patch_size": 2},
  "vision_end_token_id": 151653, "vision_start_token_id": 151652
})";

// mlx-community/Muse-Glimmer-30B-4bit's config.json, as published (Meta's
// Transformers 5.15 layout; whitespace compacted).
static const char* kMuseGlimmer30BConfig = R"({
  "architectures": ["MuseGlimmerForConditionalGeneration"], "do_sample": false, "dtype": "bfloat16",
  "eos_token_id": [200001, 200008],
  "generation_config": {"bos_token_id": 200000, "eos_token_id": [200001, 200008], "pad_token_id": 200018,
                        "max_length": 131072, "do_sample": false},
  "image_token_id": 200092, "model_type": "muse_glimmer", "out_hidden_size": 6144, "projector_hidden_act": "gelu",
  "projector_hidden_size": 4096,
  "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
  "quantization_config": {"group_size": 64, "bits": 4, "mode": "affine"},
  "text_config": {
    "attention_bias": false, "attention_dropout": 0.0, "bos_token_id": 200000, "eos_token_id": 200001,
    "final_logit_softcapping": 20.0, "head_dim": 128, "hidden_activation": "silu", "hidden_size": 6656,
    "initializer_range": 0.02, "intermediate_size": 19968,
    "layer_rope_theta": [
      500000.0, 500000.0, 500000.0, 0,
      500000.0, 500000.0, 500000.0, 0,
      500000.0, 500000.0, 500000.0, 0,
      500000.0, 500000.0, 500000.0, 0,
      500000.0, 500000.0, 500000.0, 0,
      500000.0, 500000.0, 500000.0, 0,
      500000.0, 500000.0, 500000.0, 0,
      500000.0, 500000.0, 500000.0, 0,
      500000.0, 500000.0, 500000.0, 0,
      500000.0, 500000.0, 500000.0, 0,
      500000.0, 500000.0, 500000.0, 0,
      500000.0, 500000.0, 500000.0, 0,
      500000.0, 500000.0, 500000.0, 0
    ],
    "layer_types": [
      "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
      "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
      "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
      "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
      "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
      "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
      "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
      "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
      "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
      "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
      "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
      "sliding_attention", "sliding_attention", "sliding_attention", "full_attention",
      "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"
    ],
    "max_position_embeddings": 131072, "model_type": "muse_glimmer_text", "num_attention_heads": 32,
    "num_hidden_layers": 52, "num_key_value_heads": 2, "output_multiplier": 0.19611613513818404,
    "pad_token_id": null, "post_norm_eps": 1e-08, "qk_scale_factor": 3.87, "rms_norm_eps": 1e-05,
    "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}, "sliding_window": 2048,
    "tie_word_embeddings": false, "use_cache": true, "vocab_size": 202048
  },
  "transformers_version": "5.15.0.dev0", "video_token_id": 200091,
  "vision_config": {
    "hidden_act": "gelu", "hidden_size": 1536, "intermediate_size": 8960, "layer_norm_eps": 1e-05,
    "layer_types": [
      "window_attention", "window_attention", "window_attention", "full_attention",
      "window_attention", "window_attention", "window_attention", "full_attention",
      "window_attention", "window_attention", "window_attention", "full_attention",
      "window_attention", "window_attention", "window_attention", "full_attention",
      "window_attention", "window_attention", "window_attention", "full_attention",
      "window_attention", "window_attention", "window_attention", "full_attention",
      "window_attention", "window_attention", "window_attention", "full_attention",
      "window_attention", "window_attention", "window_attention", "full_attention",
      "window_attention", "window_attention", "window_attention", "full_attention",
      "window_attention", "window_attention", "window_attention", "full_attention",
      "window_attention", "window_attention", "window_attention", "full_attention",
      "window_attention", "window_attention", "window_attention", "full_attention",
      "window_attention", "full_attention"
    ],
    "max_position_embeddings": 1024, "merge_size": 2, "model_type": "muse_glimmer_vision", "num_attention_heads": 16,
    "num_hidden_layers": 50, "patch_size": 14, "patch_temporal": 2, "pos_emb_height": 32, "pos_emb_width": 32,
    "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}
  }
})";

void test_muse_glimmer_config() {
  const DecoderConfig c = DecoderConfig::from_json(Json::parse(kMuseGlimmer30BConfig));
  EXPECT(c.architecture == "muse_glimmer" && c.num_layers == 52 && c.hidden_size == 6656 && c.vocab_size == 202048);
  EXPECT(c.num_heads == 32 && c.num_kv_heads == 2 && c.head_dim == 128 && c.intermediate_size == 19968);
  EXPECT(c.activation == Activation::Silu && c.rms_norm_eps == 1e-5f && c.post_norm_eps == 1e-8f);
  // Centered block norms, scale-free Q/K norms, the gate's own projection,
  // the embedding norm and a plain final norm with the logit multiplier.
  EXPECT(c.norm_offset == 1.0f && c.sandwich_norms && c.qk_norm && !c.qk_norm_scale && !c.v_norm);
  EXPECT(c.attn_output_gate && c.attn_gate_proj && c.embed_norm && c.embed_scale == 1.0f);
  EXPECT(c.plain_final_norm && c.logit_multiplier == 0.19611613513818404f && c.final_logit_softcapping == 20.0f);
  // q times qk_scale_factor, folded into the attention scale head_dim^-0.5.
  EXPECT(std::fabs(c.attn_scale - 3.87f / std::sqrt(128.0f)) < 1e-7f);
  bool pattern = c.sliding_window == 2048;
  for (int i = 0; i < 52; ++i) pattern = pattern && c.layer_is_sliding[static_cast<size_t>(i)] == (i % 4 != 3);
  EXPECT(pattern);
  // RoPE at theta 500000 on the sliding layers; none on the full ones.
  const std::vector<double> local = c.rope_inv_freq(true), global = c.rope_inv_freq(false);
  EXPECT(local.size() == 64 && local[0] == 1.0 && std::fabs(local[1] - std::pow(500000.0, -2.0 / 128)) < 1e-15);
  EXPECT(global.size() == 64 && std::all_of(global.begin(), global.end(), [](double f) { return f == 0.0; }));
  EXPECT(c.eos_token_ids == std::vector<int32_t>({200001, 200008}));
  // A full layer with RoPE, or a sliding one without, fails closed.
  std::string rotary_full = kMuseGlimmer30BConfig, plain_sliding = kMuseGlimmer30BConfig;
  const std::string row = "500000.0, 500000.0, 500000.0, 0,";
  rotary_full.replace(rotary_full.find(row), row.size(), "500000.0, 500000.0, 500000.0, 500000.0,");
  plain_sliding.replace(plain_sliding.find(row), row.size(), "0, 500000.0, 500000.0, 0,");
  EXPECT(throws([&] { DecoderConfig::from_json(Json::parse(rotary_full)); }));
  EXPECT(throws([&] { DecoderConfig::from_json(Json::parse(plain_sliding)); }));
  // MLX-LM's flattened config (text fields at the top level) reads the same.
  Json flat = Json::parse(kMuseGlimmer30BConfig).at("text_config");
  const DecoderConfig f = DecoderConfig::from_json(flat);
  EXPECT(f.architecture == "muse_glimmer" && f.num_layers == 52 && f.attn_gate_proj && f.eos_token_ids == std::vector<int32_t>({200001}));
}

void test_qwen3_vl_config() {
  // Sections [temporal 24, rows 20, columns 20] over 64 frequencies: rows at
  // 1, 4, ..., 58, columns at 2, 5, ..., 59, the rest temporal.
  auto sections = [](const DecoderConfig& c) {
    if (c.rope_axes.size() != 64) return false;
    for (int i = 0; i < 64; ++i) {
      const int expected = i % 3 == 1 && i < 60 ? 1 : i % 3 == 2 && i < 60 ? 2 : 0;
      if (c.rope_axes[static_cast<size_t>(i)] != expected) return false;
    }
    return true;
  };
  const DecoderConfig c = DecoderConfig::from_json(Json::parse(kQwen3VL2BConfig));
  EXPECT(c.architecture == "qwen3_vl" && c.num_layers == 28 && c.hidden_size == 2048 && c.head_dim == 128);
  EXPECT(c.qk_norm && c.num_kv_heads == 8 && c.rotary_dim == 0 && sections(c) && c.deepstack);
  EXPECT(std::fabs(c.rope_theta - 5e6f) < 1.0f && c.eos_token_ids == std::vector<int32_t>({151645}));
  EXPECT(c.injection_rules(0).deepstack_layers == 28 && c.injection_rules(0).mrope);
  // Transformers 5 writes rope_parameters, with rope_theta inside, which
  // wins over the rope_theta beside it.
  std::string v5 = kQwen3VL2BConfig;
  const std::string scaling =
      R"("rope_scaling": {"mrope_interleaved": true, "mrope_section": [24, 20, 20], "rope_type": "default"},)";
  const std::string parameters =
      R"("rope_parameters": {"mrope_interleaved": true, "mrope_section": [24, 20, 20], "rope_type": "default", "rope_theta": 4000000},)";
  v5.replace(v5.find(scaling), scaling.size(), parameters);
  const DecoderConfig five = DecoderConfig::from_json(Json::parse(v5));
  EXPECT(sections(five) && std::fabs(five.rope_theta - 4e6f) < 1.0f);
  // Beside rope_scaling, Transformers ignores rope_parameters entirely: the
  // sections and theta come from rope_scaling and the rope_theta beside it.
  std::string both = kQwen3VL2BConfig;
  std::string other = parameters;
  other.replace(other.find("[24, 20, 20]"), 12, "[32, 16, 16]");
  both.insert(both.find(scaling), other);
  const DecoderConfig legacy = DecoderConfig::from_json(Json::parse(both));
  EXPECT(sections(legacy) && std::fabs(legacy.rope_theta - 5e6f) < 1.0f);
  // Without any rope_theta, Transformers' Qwen3-VL default is 500000.
  std::string untheta = kQwen3VL2BConfig;
  const std::string theta = R"("rope_theta": 5000000, )";
  untheta.erase(untheta.find(theta), theta.size());
  EXPECT(std::fabs(DecoderConfig::from_json(Json::parse(untheta)).rope_theta - 5e5f) < 1.0f);
  // Without mrope_section, Transformers and MLX-VLM use [24, 20, 20].
  std::string unsectioned = kQwen3VL2BConfig;
  const std::string section = R"("mrope_section": [24, 20, 20], )";
  unsectioned.erase(unsectioned.find(section), section.size());
  EXPECT(sections(DecoderConfig::from_json(Json::parse(unsectioned))));
  // Text-only families take no deepstack rows.
  EXPECT(DecoderConfig::from_json(Json::parse(kQwen35_08BConfig)).injection_rules(0).deepstack_layers == 0);

  const Json processor = Json::parse(R"({"size": {"longest_edge": 16777216, "shortest_edge": 65536}})");
  const Qwen35VisionConfig vision = Qwen35VisionConfig::from_json(Json::parse(kQwen3VL2BConfig), &processor);
  EXPECT(vision.deepstack == std::vector<int>({5, 11, 17}) && vision.depth == 24 && vision.text_hidden_size == 2048);
}

// Qwen/Qwen2.5-VL-3B-Instruct's config.json, as published (Transformers 4:
// the text fields at the top level).
static const char* kQwen25VL3BConfig = R"({
  "architectures": ["Qwen2_5_VLForConditionalGeneration"], "attention_dropout": 0.0, "bos_token_id": 151643,
  "eos_token_id": 151645, "vision_start_token_id": 151652, "vision_end_token_id": 151653,
  "vision_token_id": 151654, "image_token_id": 151655, "video_token_id": 151656, "hidden_act": "silu",
  "hidden_size": 2048, "initializer_range": 0.02, "intermediate_size": 11008, "max_position_embeddings": 128000,
  "max_window_layers": 70, "model_type": "qwen2_5_vl", "num_attention_heads": 16, "num_hidden_layers": 36,
  "num_key_value_heads": 2, "rms_norm_eps": 1e-06, "rope_theta": 1000000.0, "sliding_window": 32768,
  "tie_word_embeddings": true, "torch_dtype": "bfloat16", "transformers_version": "4.41.2", "use_cache": true,
  "use_sliding_window": false,
  "vision_config": {
    "depth": 32, "hidden_act": "silu", "hidden_size": 1280, "intermediate_size": 3420, "num_heads": 16,
    "in_chans": 3, "out_hidden_size": 2048, "patch_size": 14, "spatial_merge_size": 2, "spatial_patch_size": 14,
    "window_size": 112, "fullatt_block_indexes": [7, 15, 23, 31], "tokens_per_second": 2,
    "temporal_patch_size": 2},
  "rope_scaling": {"type": "mrope", "mrope_section": [16, 24, 24]},
  "vocab_size": 151936
})";

void test_qwen2_5_vl_config() {
  // Chunked sections [temporal 16, rows 24, columns 24] over 64 frequencies.
  auto chunked = [](const DecoderConfig& c, int temporal, int rows) {
    if (c.rope_axes.size() != 64) return false;
    for (int i = 0; i < 64; ++i) {
      if (c.rope_axes[static_cast<size_t>(i)] != (i < temporal ? 0 : i < temporal + rows ? 1 : 2)) return false;
    }
    return true;
  };
  const DecoderConfig c = DecoderConfig::from_json(Json::parse(kQwen25VL3BConfig));
  EXPECT(c.architecture == "qwen2_5_vl" && c.num_layers == 36 && c.hidden_size == 2048 && c.head_dim == 128);
  EXPECT(c.qkv_bias && !c.qk_norm && c.num_kv_heads == 2 && c.rotary_dim == 0 && chunked(c, 16, 24));
  EXPECT(std::fabs(c.rope_theta - 1e6f) < 1.0f && c.eos_token_ids == std::vector<int32_t>({151645}));
  EXPECT(c.injection_rules(3).mrope && c.injection_rules(3).deepstack_layers == 0 &&
         !c.injection_rules(3).bidirectional_blocks && c.injection_rules(3).rope_offset == 3);
  // Uneven sections, and Transformers' default [16, 24, 24] without any.
  std::string uneven = kQwen25VL3BConfig;
  uneven.replace(uneven.find("[16, 24, 24]"), 12, "[10, 30, 24]");
  EXPECT(chunked(DecoderConfig::from_json(Json::parse(uneven)), 10, 30));
  std::string unsectioned = kQwen25VL3BConfig;
  const std::string section = R"(, "mrope_section": [16, 24, 24])";
  unsectioned.erase(unsectioned.find(section), section.size());
  EXPECT(chunked(DecoderConfig::from_json(Json::parse(unsectioned)), 16, 24));
  // Outside Qwen2.5-VL, {"type": "mrope"} is no scaling the Llama family knows.
  std::string plain = kQwen25VL3BConfig;
  const std::string type = R"("model_type": "qwen2_5_vl")";
  plain.replace(plain.find(type), type.size(), R"("model_type": "qwen2")");
  EXPECT(throws([&] { DecoderConfig::from_json(Json::parse(plain)); }));
  // Transformers 5 saves text_config with rope_parameters (rope_theta inside)
  // and layer_types; without any rope_theta its default is 1000000.
  const std::string v5 = R"({"model_type": "qwen2_5_vl", "image_token_id": 151655, "text_config": {
    "model_type": "qwen2_5_vl_text", "hidden_size": 2048, "intermediate_size": 11008, "num_hidden_layers": 2,
    "num_attention_heads": 16, "num_key_value_heads": 2, "rms_norm_eps": 1e-06, "vocab_size": 151936,
    "use_sliding_window": false, "sliding_window": null, "layer_types": ["full_attention", "full_attention"],
    "rope_parameters": {"type": "mrope", "mrope_section": [8, 28, 28], "rope_theta": 250000.0, "rope_type": "default"}},
    "vision_config": {}})";
  const DecoderConfig five = DecoderConfig::from_json(Json::parse(v5));
  EXPECT(five.architecture == "qwen2_5_vl" && chunked(five, 8, 28) && std::fabs(five.rope_theta - 2.5e5f) < 1.0f);
  std::string untheta = v5;
  const std::string theta = R"(, "rope_theta": 250000.0)";
  untheta.erase(untheta.find(theta), theta.size());
  EXPECT(std::fabs(DecoderConfig::from_json(Json::parse(untheta)).rope_theta - 1e6f) < 1.0f);

  const Json processor = Json::parse(R"({"min_pixels": 3136, "max_pixels": 12845056, "patch_size": 14,
    "temporal_patch_size": 2, "merge_size": 2})");
  const Qwen35VisionConfig vision = Qwen35VisionConfig::from_json(Json::parse(kQwen25VL3BConfig), &processor);
  EXPECT(vision.qwen2_5() && vision.depth == 32 && vision.hidden_size == 1280 && vision.patch_size == 14);
  EXPECT(vision.window == 4 && vision.full_attention == std::vector<int>({7, 15, 23, 31}) && vision.deepstack.empty());
  EXPECT(vision.position_side == 0 && vision.text_hidden_size == 2048 && vision.factor() == 28);
  EXPECT(vision.min_pixels == 3136 && vision.max_pixels == 12845056 &&
         std::fabs(vision.image_pixels.mean[0] - 0.48145466f) < 1e-7f);
  // A window_size that is not a multiple of the merged patch floors, as in
  // Transformers (112 // 2 // 14 == 4, 120 // 2 // 14 == 4).
  std::string wider = kQwen25VL3BConfig;
  wider.replace(wider.find("\"window_size\": 112"), 18, "\"window_size\": 120");
  EXPECT(Qwen35VisionConfig::from_json(Json::parse(wider), &processor).window == 4);
}

// Qwen/Qwen2-VL-2B-Instruct's config.json, as published.
static const char* kQwen2VL2BConfig = R"({
  "architectures": ["Qwen2VLForConditionalGeneration"], "attention_dropout": 0.0, "bos_token_id": 151643,
  "eos_token_id": 151645, "vision_start_token_id": 151652, "vision_end_token_id": 151653,
  "vision_token_id": 151654, "image_token_id": 151655, "video_token_id": 151656, "hidden_act": "silu",
  "hidden_size": 1536, "initializer_range": 0.02, "intermediate_size": 8960, "max_position_embeddings": 32768,
  "max_window_layers": 28, "model_type": "qwen2_vl", "num_attention_heads": 12, "num_hidden_layers": 28,
  "num_key_value_heads": 2, "rms_norm_eps": 1e-06, "rope_theta": 1000000.0, "sliding_window": 32768,
  "tie_word_embeddings": true, "torch_dtype": "bfloat16", "transformers_version": "4.41.2", "use_cache": true,
  "use_sliding_window": false,
  "vision_config": {
    "depth": 32, "embed_dim": 1280, "mlp_ratio": 4, "num_heads": 16, "in_chans": 3, "hidden_size": 1536,
    "patch_size": 14, "spatial_merge_size": 2, "spatial_patch_size": 14, "temporal_patch_size": 2},
  "rope_scaling": {"type": "mrope", "mrope_section": [16, 24, 24]},
  "vocab_size": 151936
})";

void test_qwen2_vl_config() {
  const DecoderConfig c = DecoderConfig::from_json(Json::parse(kQwen2VL2BConfig));
  EXPECT(c.architecture == "qwen2_vl" && c.num_layers == 28 && c.hidden_size == 1536 && c.head_dim == 128);
  EXPECT(c.qkv_bias && c.num_kv_heads == 2 && c.rope_axes.size() == 64 && c.rope_axes[15] == 0 &&
         c.rope_axes[16] == 1 && c.rope_axes[39] == 1 && c.rope_axes[40] == 2 && c.rope_axes[63] == 2);
  EXPECT(std::fabs(c.rope_theta - 1e6f) < 1.0f && c.injection_rules(0).mrope &&
         c.injection_rules(0).deepstack_layers == 0);
  const Json processor = Json::parse(R"({"min_pixels": 3136, "max_pixels": 12845056, "patch_size": 14,
    "temporal_patch_size": 2, "merge_size": 2})");
  const Qwen35VisionConfig vision = Qwen35VisionConfig::from_json(Json::parse(kQwen2VL2BConfig), &processor);
  // embed_dim is the tower's width, mlp_ratio sizes its MLP, hidden_size is the text width.
  EXPECT(vision.tower == Qwen35VisionConfig::Tower::Qwen2 && vision.hidden_size == 1280 &&
         vision.intermediate_size == 5120 && vision.text_hidden_size == 1536);
  EXPECT(!vision.qwen2_5() && !vision.qwen3_5() && vision.window == 0 && vision.full_attention.empty() &&
         vision.position_side == 0 && vision.factor() == 28 && vision.head_dim() == 80);
}

// Qwen35VisionEncoder's geometry reads only the config; this encoder runs nothing.
class GeometryEncoder final : public Qwen35VisionEncoder {
 public:
  explicit GeometryEncoder(Qwen35VisionConfig c) : Qwen35VisionEncoder(weights(std::move(c))) {}
  const char* backend() const override { return "test"; }
  using Qwen35VisionEncoder::run_order;

 private:
  ImageFeatures encode_tube(const Image&, const Image*) override { return {}; }
  static std::shared_ptr<const Qwen35VisionWeights> weights(Qwen35VisionConfig c) {
    auto w = std::make_shared<Qwen35VisionWeights>();
    w->config = std::move(c);
    return w;
  }
};

void test_qwen2_5_vl_window_order() {
  // A 6 x 10 patch grid (3 x 5 merged tokens) in windows of 2 x 2 tokens, as
  // Transformers' get_vision_window_index orders it: merged tokens 0 1 5 6 |
  // 2 3 7 8 | 4 9 | 10 11 | 12 13 | 14, each token's four patches together.
  Qwen35VisionConfig c;
  c.tower = Qwen35VisionConfig::Tower::Qwen2_5;
  c.merge = 2;
  c.window = 2;
  std::vector<int32_t> bounds;
  const std::vector<int> order = GeometryEncoder(c).run_order(6, 10, &bounds);
  std::vector<int> expected;
  for (int token : {0, 1, 5, 6, 2, 3, 7, 8, 4, 9, 10, 11, 12, 13, 14}) {
    for (int i = 0; i < 4; ++i) expected.push_back(token * 4 + i);
  }
  EXPECT(order == expected);
  std::vector<int32_t> windows;
  int begin = 0;
  for (int length : {16, 16, 8, 8, 8, 4}) {
    for (int i = 0; i < length; ++i) windows.insert(windows.end(), {begin, begin + length});
    begin += length;
  }
  EXPECT(bounds == windows);
  // Outside Qwen2.5-VL, patches keep merge-block order and see the whole image.
  c.tower = Qwen35VisionConfig::Tower::Qwen3_5;
  const std::vector<int> identity = GeometryEncoder(c).run_order(2, 4, &bounds);
  EXPECT(identity == std::vector<int>({0, 1, 2, 3, 4, 5, 6, 7}) && bounds.size() == 16 && bounds[6] == 0 &&
         bounds[7] == 8);
}

void test_timed_video_plan() {
  const std::vector<int32_t> tokens{7, 501, 501, 501, 501, 501, 501, 8};
  std::vector<ImageFeatures> pairs(3);
  for (auto& pair : pairs) pair.rows = {1, 2};
  std::vector<std::pair<int, int>> grids(3, {1, 2});
  const auto clip = place_video(tokens, 10, 501, 1, pairs, grids, 3.5f);
  EXPECT(clip.video_time == std::vector<int>({0, 3, 7}));
  const auto plan = plan_injection(clip, 10, 8, 1, 3, {false, true, 0});
  EXPECT(plan.rope == InferenceVector<int32_t>({10,10,10, 11,11,11, 11,11,12, 14,11,11,
                                           14,11,12, 18,11,11, 18,11,12, 13,13,13}));
  EXPECT(18 + plan.rope_offset == 19);
  EXPECT(throws([&] { place_video(tokens, 10, 501, 1, pairs, grids, 0); }));
  auto separated = tokens;
  separated.insert(separated.begin() + 3, 8);
  EXPECT(throws([&] { place_video(separated, 10, 501, 1, pairs, grids, 3.5f); }));
  pairs[0].rows.resize(1);
  pairs[1].rows.resize(3);
  EXPECT(throws([&] { place_video(tokens, 10, 501, 1, pairs, grids, 3.5f); }));
}

void test_mrope_injection_plan() {
  // Two images in a 20-token prefill at position 10, after earlier images
  // moved RoPE positions 5 ahead: a 2x3 grid at 12 and a 4x2 grid at 20.
  PromptInjection injection;
  injection.blocks = {{12, 18}, {20, 28}};
  injection.grids = {{2, 3}, {4, 2}};
  for (int pos = 12; pos < 28; ++pos) {
    if (pos >= 18 && pos < 20) continue;
    injection.positions.push_back(pos);
    injection.rows.push_back(static_cast<float>(pos));
  }
  const InjectionRules mrope{false, true, 5};
  const InjectionPlan plan = plan_injection(injection, 10, 20, 1, 4, mrope);
  std::vector<int32_t> expected = {15, 15, 15, 16, 16, 16};  // text: index + 5
  for (int j = 0; j < 6; ++j) expected.insert(expected.end(), {17, 17 + j / 3, 17 + j % 3});
  expected.insert(expected.end(), {20, 20, 20, 21, 21, 21});  // 5 + max(2, 3) - 6 = 2 ahead
  for (int j = 0; j < 8; ++j) expected.insert(expected.end(), {22, 22 + j / 2, 22 + j % 2});
  expected.insert(expected.end(), {26, 26, 26, 27, 27, 27});  // 2 + max(4, 2) - 8 = -2
  EXPECT(std::ranges::equal(plan.rope, expected) && plan.rope_offset == -2);
  // Causal images: passes of 4 may split them, so the plan keeps no blocks.
  EXPECT(plan.blocks.empty() && plan.reach == 0 && plan.pass_length(0, 4) == 4 && plan.last_key[3] == 13);

  // A text-only prefill carries the offset through.
  const InjectionPlan text = plan_injection(PromptInjection{}, 30, 3, 1, 4, InjectionRules{false, true, -2});
  EXPECT(text.rope.empty() && text.rope_offset == -2);

  auto fails = [&](PromptInjection bad, InjectionRules rules) {
    return throws([&] { plan_injection(bad, 10, 20, 1, 4, rules); });
  };
  PromptInjection orphan_rows;
  orphan_rows.rows = {1.0f};
  EXPECT(fails(orphan_rows, mrope));
  PromptInjection orphan_grid;
  orphan_grid.grids = {{1, 1}};
  EXPECT(fails(orphan_grid, mrope));
  PromptInjection no_grids = injection;
  no_grids.grids.clear();
  PromptInjection short_grid = injection;
  short_grid.grids[1] = {3, 2};
  PromptInjection outside = injection;
  outside.positions.push_back(18);
  outside.rows.push_back(18.0f);
  EXPECT(!fails(injection, mrope));
  EXPECT(fails(no_grids, mrope) && fails(short_grid, mrope) && fails(outside, mrope));
  EXPECT(fails(injection, InjectionRules{false, false, 0}));  // grids for a model without M-RoPE
  EXPECT(fails(no_grids, InjectionRules{true, false, 0}));    // a bidirectional block must fit a chunk of 4
  EXPECT(!throws([&] { plan_injection(no_grids, 10, 20, 1, 8, InjectionRules{true, false, 0}); }));

  // Deepstack rows: as many as the injected rows, for no more layers than allowed.
  PromptInjection deep = injection;
  deep.layer_rows.assign(2, injection.rows);
  EXPECT(!fails(deep, InjectionRules{false, true, 5, 2}));
  EXPECT(fails(deep, InjectionRules{false, true, 5, 1}) && fails(deep, mrope));
  deep.layer_rows[1].pop_back();
  EXPECT(fails(deep, InjectionRules{false, true, 5, 2}));
}

void test_qwen3_5_vision_config() {
  // Qwen/Qwen3.5-0.8B's vision fields and preprocessor_config.json.
  const Json config = Json::parse(R"({
    "model_type": "qwen3_5", "image_token_id": 248056, "text_config": {"hidden_size": 1024},
    "vision_config": {"deepstack_visual_indexes": [], "depth": 12, "hidden_act": "gelu_pytorch_tanh",
                      "hidden_size": 768, "in_channels": 3, "intermediate_size": 3072, "model_type": "qwen3_5",
                      "num_heads": 12, "num_position_embeddings": 2304, "out_hidden_size": 1024,
                      "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2}})");
  const Json processor = Json::parse(R"({"size": {"longest_edge": 16777216, "shortest_edge": 65536},
    "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2, "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5], "image_processor_type": "Qwen2VLImageProcessorFast"})");
  const Qwen35VisionConfig c = Qwen35VisionConfig::from_json(config, &processor);
  EXPECT(c.depth == 12 && c.hidden_size == 768 && c.head_dim() == 64 && c.position_side == 48);
  EXPECT(c.factor() == 32 && c.min_pixels == 65536 && c.max_pixels == 16777216 && c.text_hidden_size == 1024);
  EXPECT(c.image_pixels.mean[0] == 0.5f && c.image_pixels.std[2] == 0.5f &&
         std::fabs(c.image_pixels.rescale * 255.0f - 1.0f) < 1e-6f);
  // min_pixels and max_pixels override the size's edges; CLIP's mean and std are the default.
  const Json legacy = Json::parse(R"({"min_pixels": 3136, "max_pixels": 12845056})");
  const Qwen35VisionConfig old = Qwen35VisionConfig::from_json(config, &legacy);
  EXPECT(old.min_pixels == 3136 && old.max_pixels == 12845056 &&
         std::fabs(old.image_pixels.mean[0] - 0.48145466f) < 1e-7f);
  EXPECT(throws([&] { Qwen35VisionConfig::from_json(config, nullptr); }));

  // Qwen/Qwen3.8-27B's tower: 27 blocks 1152 wide (16 heads of 72), without
  // deepstack, and its preprocessor_config.json.
  const Json q38_processor = Json::parse(R"({"size": {"longest_edge": 16777216, "shortest_edge": 65536},
    "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2, "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5], "processor_class": "Qwen3VLProcessor",
    "image_processor_type": "Qwen2VLImageProcessorFast"})");
  const Qwen35VisionConfig q38 = Qwen35VisionConfig::from_json(Json::parse(kQwen38_27BConfig), &q38_processor);
  EXPECT(q38.tower == Qwen35VisionConfig::Tower::Qwen3_5 && q38.depth == 27 && q38.hidden_size == 1152);
  EXPECT(q38.intermediate_size == 4304 && q38.num_heads == 16 && q38.head_dim() == 72);
  EXPECT(q38.position_side == 48 && q38.factor() == 32 && q38.text_hidden_size == 5120);
  EXPECT(q38.deepstack.empty() && q38.min_pixels == 65536 && q38.max_pixels == 16777216);
}

void test_prompt_lookup_drafter() {
  using V = std::vector<int32_t>;
  // From the context alone: what followed the latest earlier occurrence of
  // the longest suffix (up to 3 tokens), clipped to max_draft.
  PromptLookupDrafter context_only;
  EXPECT(context_only.propose({1, 2, 3, 9, 1, 2, 3, 8, 7, 1, 2, 3}, 2) == V({8, 7}));
  EXPECT(context_only.propose({5, 6, 7, 5, 6}, 4) == V({7, 5, 6}));  // 2-gram (5, 6), to the end
  EXPECT(context_only.propose({4, 1, 2, 4}, 3) == V({1, 2, 4}));       // 1-gram 4
  EXPECT(context_only.propose({1, 2, 3, 9, 5, 3, 6, 1, 2, 3}, 2) == V({9, 5}));  // not 3's latest (6, 1)
  EXPECT(context_only.propose({1, 2, 3}, 3).empty() && context_only.propose({}, 3).empty());
  EXPECT(context_only.propose({1, 2, 1, 2}, 0).empty());
  // A reference comes first, onward from where its last run ended.
  PromptLookupDrafter edit(V{10, 11, 12, 13, 14, 15, 16, 11, 12, 99});
  EXPECT(edit.propose({0, 10, 11, 12}, 2) == V({13, 14}));
  EXPECT(edit.propose({0, 10, 11, 12, 13, 14}, 2) == V({15, 16}));  // continues, not the later (11, 12)
  // Its later occurrence is found when the suffix moves past the cursor...
  EXPECT(edit.propose({0, 16, 11, 12}, 1) == V({99}));
  // ...and earlier ones from the start; without a match, the context.
  EXPECT(edit.propose({0, 10, 11}, 1) == V({12}));
  EXPECT(edit.propose({7, 8, 7}, 2) == V({8, 7}));
  // A repeated run follows the cursor: the second (1, 2, 3) continues with
  // 5, not with what followed the first.
  PromptLookupDrafter repeat(V{7, 1, 2, 3, 4, 8, 1, 2, 3, 5, 9});
  EXPECT(repeat.propose({7, 1, 2, 3, 4, 8, 1, 2}, 1) == V({3}));
  EXPECT(repeat.propose({7, 1, 2, 3, 4, 8, 1, 2, 3}, 2) == V({5, 9}));
}

void test_draft_budget() {
  // With c = 0.25 a k-token draft pays when 1 + p + ... + p^k > 1 + 0.25 k.
  DraftBudget budget(0.25);
  // The priors: a one-token lookup match (p = 0.3) drafts 1; a three-token
  // match (p = 0.6) drafts 2 of the 4 available.
  EXPECT(budget.length(DraftBudget::kLookup1, 4) == 1);
  EXPECT(budget.length(DraftBudget::kLookup3, 4) == 2);
  // Rejected drafts drive p down until drafting stops, except one probe
  // token every kProbeEvery plain steps.
  for (int i = 0; i < 12; ++i) budget.update(DraftBudget::kLookup1, 1, 0);
  EXPECT(budget.acceptance(DraftBudget::kLookup1) < 0.1);
  int drafted = 0;
  for (int step = 0; step < 4 * DraftBudget::kProbeEvery; ++step) drafted += budget.length(DraftBudget::kLookup1, 4);
  EXPECT(drafted == 4);
  // Accepted drafts drive it up until the whole room is worth drafting.
  for (int i = 0; i < 12; ++i) budget.update(DraftBudget::kLookup2, 4, 4);
  EXPECT(budget.acceptance(DraftBudget::kLookup2) > 0.95 && budget.length(DraftBudget::kLookup2, 7) == 7);
  // A pass observes accepted positions and the first rejected one only.
  DraftBudget one(0.25);
  const double before = one.acceptance(DraftBudget::kMtp);
  one.update(DraftBudget::kMtp, 4, 4);
  const double all = one.acceptance(DraftBudget::kMtp);
  DraftBudget two(0.25);
  two.update(DraftBudget::kMtp, 4, 3);
  EXPECT(all > before && two.acceptance(DraftBudget::kMtp) < all);
  EXPECT(DraftBudget::lookup_source(0) == DraftBudget::kLookup1 && DraftBudget::lookup_source(5) == DraftBudget::kLookup3);
  EXPECT(parse_draft_policy("adaptive") == DraftPolicy::Adaptive && parse_draft_policy("fixed") == DraftPolicy::Fixed);
  EXPECT(throws([] { parse_draft_policy("greedy"); }));
  // A shortened reference proposal resumes where the shortened draft ended.
  PromptLookupDrafter drafter({1, 2, 3, 4, 5, 6, 7, 8});
  int matched = 0;
  std::vector<int32_t> first = drafter.propose({9, 1, 2}, 4, &matched);
  EXPECT(matched == 2 && first == std::vector<int32_t>({3, 4, 5, 6}));
  drafter.shorten(3);  // kept only its first token
  EXPECT(drafter.propose({9, 1, 2, 3}, 2) == std::vector<int32_t>({4, 5}));
}

void test_kv_cache_option() {
  // Metal stores standard attention's keys and values as FP16 unless asked
  // for FP32; the CPU keeps FP32 unless asked; latent attention keeps FP32.
  const DecoderConfig dense = DecoderConfig::from_json(Json::parse(kQwen38_27BConfig));
  DecoderConfig latent = dense;
  latent.kv_lora_rank = 512;
  LoadOptions o;
  EXPECT(kv_cache_f16(o, dense, true) && !kv_cache_f16(o, dense, false) && !kv_cache_f16(o, latent, true));
  o.kv_cache = "f32";
  EXPECT(!kv_cache_f16(o, dense, true));
  o.kv_cache = "f16";
  EXPECT(kv_cache_f16(o, dense, false) && throws([&] { kv_cache_f16(o, latent, true); }));
  o.kv_cache = "bf16";
  EXPECT(throws([&] { kv_cache_f16(o, dense, true); }));
  // The profiler's attention traffic: q in and out in float32, and every
  // visible key and value at the cache's width. Qwen3.8's layer 3 (24 heads,
  // 4 KV heads of 256) decoding at position 99 sees 100 keys.
  const double f32 = traffic::attention(dense, 3, 99, 1), f16 = traffic::attention(dense, 3, 99, 1, 2.0);
  EXPECT(f32 == 256.0 * (4.0 * 2 * 24 + 4.0 * 2 * 100 * 4) && f16 == 256.0 * (4.0 * 2 * 24 + 2.0 * 2 * 100 * 4));
}

void test_dynamic_governor() {
  constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;

  // Live telemetry sampling on macOS should return live OS memory headroom and footprint.
  const SystemTelemetry live = sample_system_telemetry();
  EXPECT(live.process_rss_bytes > 0);
#if defined(__APPLE__)
  EXPECT(live.has_live_os_telemetry);
  EXPECT(live.proc_available_memory_bytes > 0);
#endif

  // Preset & custom policy normalization/validation.
  const LokahiPolicy speed = LokahiPolicy::from_objective(PolicyObjective::max_speed, 16 * kGiB, 8 * kGiB);
  EXPECT(std::fabs((speed.w_ram + speed.w_ssd + speed.w_speed) - 1.0f) < 1e-5f);
  LokahiPolicy bad_custom;
  bad_custom.objective = PolicyObjective::custom;
  bad_custom.w_ram = bad_custom.w_ssd = bad_custom.w_speed = 0.0f;
  EXPECT(throws([&] { (void)bad_custom.normalized(); }));
  bad_custom.w_ram = -1.0f;
  EXPECT(throws([&] { (void)bad_custom.normalized(); }));

  // Max speed under comfortable headroom: FP16 KV, wide tail, MTP drafting, full video frames.
  SystemTelemetry t;
  t.live_ram_bytes = 2 * kGiB;
  t.live_ssd_bytes = 0;
  t.memory_pressure = MemoryPressure::normal;
  t.thermal_state = ThermalState::nominal;
  const GovernorDecision d_speed = RuntimeGovernor::evaluate(speed, t);
  EXPECT(d_speed.kv_tier == KvTier::fp16 && d_speed.fp16_tail_tokens == 128);
  EXPECT(d_speed.draft_mode == DraftMode::mtp && d_speed.max_video_frames == 256);
  EXPECT(!d_speed.spill_cold_kv && !d_speed.drop_cold_kv && d_speed.allow_ane_cache && d_speed.admit_new_request);

  // Simulated 16 GB Mac (11 GiB RAM budget): moderate -> warn -> critical pressure transitions.
  const LokahiPolicy balanced = LokahiPolicy::from_objective(PolicyObjective::balanced, 11 * kGiB, 4 * kGiB);
  t.live_ram_bytes = 6 * kGiB;  // ~54.5% -> moderate
  const GovernorDecision d_mod = RuntimeGovernor::evaluate(balanced, t);
  EXPECT(d_mod.kv_tier == KvTier::tq3_5 && d_mod.max_video_frames == 128 && !d_mod.spill_cold_kv);

  t.live_ram_bytes = 8 * kGiB;  // ~72.7% -> high
  const GovernorDecision d_high = RuntimeGovernor::evaluate(balanced, t);
  EXPECT(d_high.kv_tier == KvTier::tq3_5 && d_high.fp16_tail_tokens == 32);
  EXPECT(d_high.spill_cold_kv && !d_high.drop_cold_kv && d_high.max_video_frames == 64);

  t.live_ram_bytes = 10 * kGiB;  // ~90.9% -> critical with SSD headroom
  t.memory_pressure = MemoryPressure::critical;
  const GovernorDecision d_crit = RuntimeGovernor::evaluate(balanced, t);
  EXPECT(d_crit.kv_tier == KvTier::tq2_5 && d_crit.fp16_tail_tokens == 16);
  EXPECT(d_crit.spill_cold_kv && !d_crit.drop_cold_kv && d_crit.draft_mode == DraftMode::none);
  EXPECT(d_crit.max_video_frames == 32 && d_crit.max_video_pixels == 256u * 256u && !d_crit.admit_new_request);

  // Zero SSD budget forbids NVMe spill and persistent ANE caches, dropping cold KV on critical pressure.
  const LokahiPolicy no_ssd = LokahiPolicy::from_objective(PolicyObjective::balanced, 11 * kGiB, 0);
  const GovernorDecision d_no_ssd = RuntimeGovernor::evaluate(no_ssd, t);
  EXPECT(!d_no_ssd.spill_cold_kv && d_no_ssd.drop_cold_kv && !d_no_ssd.allow_ane_cache);

  // Thermal serious routes drafting to ANE when allowed, or disables drafting when ANE cache is forbidden.
  SystemTelemetry warm;
  warm.live_ram_bytes = 2 * kGiB;
  warm.thermal_state = ThermalState::serious;
  EXPECT(RuntimeGovernor::evaluate(balanced, warm).draft_mode == DraftMode::ane_draft);
  EXPECT(RuntimeGovernor::evaluate(no_ssd, warm).draft_mode == DraftMode::none);
  warm.thermal_state = ThermalState::critical;
  EXPECT(RuntimeGovernor::evaluate(balanced, warm).draft_mode == DraftMode::none);

  // Effective RAM budget respects live OS available memory ceiling.
  SystemTelemetry os_tight;
  os_tight.live_ram_bytes = 8 * kGiB;
  os_tight.proc_available_memory_bytes = 1 * kGiB;
  os_tight.has_live_os_telemetry = true;
  const GovernorDecision d_os = RuntimeGovernor::evaluate(balanced, os_tight);
  EXPECT(d_os.effective_ram_budget_bytes == 9 * kGiB);
  EXPECT(d_os.kv_tier == KvTier::tq3_5 && d_os.spill_cold_kv);

  // RuntimeGovernor attached to ByteBudgets refuses reductions below live leases without mutating state.
  auto ram = std::make_shared<ByteBudget>(1024, "ram");
  auto ssd = std::make_shared<ByteBudget>(1024, "ssd");
  RuntimeGovernor gov(LokahiPolicy::from_objective(PolicyObjective::balanced, 1024, 1024), ram, ssd);
  ByteBudget::Lease ram_lease(ram, 512);
  ByteBudget::Lease ssd_lease(ssd, 256);
  EXPECT(!gov.set_policy(LokahiPolicy::from_objective(PolicyObjective::min_ram, 256, 1024)));
  EXPECT(gov.policy().ram_budget_bytes == 1024 && gov.policy().objective == PolicyObjective::balanced);
  EXPECT(!gov.set_policy(LokahiPolicy::from_objective(PolicyObjective::min_storage, 768, 128)));
  EXPECT(gov.policy().ram_budget_bytes == 1024 && gov.policy().ssd_budget_bytes == 1024);
  EXPECT(gov.set_policy(LokahiPolicy::from_objective(PolicyObjective::min_ram, 512, 256)));
  EXPECT(gov.policy().ram_budget_bytes == 512 && gov.policy().ssd_budget_bytes == 256);
  gov.record_nvme_read(1000000000ull, 0.25);  // 4.0 GB/s
  EXPECT(std::fabs(gov.nvme_read_gb_s() - 4.0) < 1e-6);
  gov.record_nvme_read(1000000000ull, 0.50);  // 2.0 GB/s -> EWMA = 0.7*4 + 0.3*2 = 3.4
  EXPECT(std::fabs(gov.nvme_read_gb_s() - 3.4) < 1e-6);

  // Dynamic per-Mac N-chats capacity planner (plan_capacity).
  const LokahiPolicy mac32 = LokahiPolicy::from_objective(PolicyObjective::balanced, 18 * kGiB, 10 * kGiB);
  SystemTelemetry norm;
  norm.memory_pressure = MemoryPressure::normal;
  norm.thermal_state = ThermalState::nominal;
  CapacitySnapshot snap;
  snap.weight_bytes = 3 * kGiB;
  snap.kv_bytes_per_token = 6400;  // ~6.25 KB/tok (Qwen3.5 4B tq2_5)
  snap.max_slots = 8;
  snap.active_chats = 2;
  snap.active_kv_bytes = 200ull * 1024 * 1024;
  snap.warm_kv_bytes = 2 * kGiB;
  snap.cold_ssd_bytes = 1 * kGiB;
  snap.avg_active_context_tokens = 16384;
  snap.incoming_new_tokens = 8192;
  snap.incoming_max_output_tokens = 1024;
  snap.internal_ssd_free_bytes = 80 * kGiB;
  const CapacityPlan p_ok = RuntimeGovernor::plan_capacity(mac32, snap, norm);
  EXPECT(!p_ok.unload_required && p_ok.admit_now && p_ok.max_active_chats == 8);
  EXPECT(p_ok.evict_warm_to_ssd_bytes == 0 && p_ok.drop_warm_bytes == 0 && p_ok.evict_cold_ssd_bytes == 0);

  // SLA roofline cap: if adding a 3rd active chat would drop below 15 tok/s, cap at active_chats.
  CapacitySnapshot sla_snap = snap;
  sla_snap.measured_step_ms = 66.0;  // ~15.15 tok/s at 2 chats -> adding 3rd drops below 15.0
  sla_snap.min_decode_tok_s = 15.0;
  const CapacityPlan p_sla = RuntimeGovernor::plan_capacity(mac32, sla_snap, norm);
  EXPECT(p_sla.max_active_chats == 2 && !p_sla.admit_now);

  // 40 GiB internal-SSD reserve guard: when free < 40 GiB, force cold SSD eviction.
  CapacitySnapshot low_ssd = snap;
  low_ssd.internal_ssd_free_bytes = 35 * kGiB;
  const CapacityPlan p_ssd = RuntimeGovernor::plan_capacity(mac32, low_ssd, norm);
  EXPECT(p_ssd.evict_cold_ssd_bytes == 0);  // reserve_cap = cold_ssd_bytes + 0 -> no new spill allowed
  low_ssd.warm_kv_bytes = 20 * kGiB;        // warm exceeds RAM, but SSD headroom is 0 -> must drop, not spill
  const CapacityPlan p_drop = RuntimeGovernor::plan_capacity(mac32, low_ssd, norm);
  EXPECT(p_drop.evict_warm_to_ssd_bytes == 0 && p_drop.drop_warm_bytes > 0);

  // Live user RAM slider lowered below resident weights -> unload_required, stop admissions, reclaim Warm.
  const LokahiPolicy slider_low = LokahiPolicy::from_objective(PolicyObjective::balanced, 2 * kGiB, 10 * kGiB);
  const CapacityPlan p_unload = RuntimeGovernor::plan_capacity(slider_low, snap, norm);
  EXPECT(p_unload.unload_required && !p_unload.admit_now && p_unload.max_active_chats == 0);
  EXPECT(p_unload.evict_warm_to_ssd_bytes == snap.warm_kv_bytes && p_unload.drop_warm_bytes == 0);
}

void test_conversation_cache_and_encrypted_spill() {
  // 1. Ephemeral AEAD cipher: round-trip, tamper rejection, and cryptographic key wipe.
  EphemeralSpillCipher cipher;
  const std::string secret = "top-secret-customer-kv-payload-1234567890";
  const auto pt = std::as_bytes(std::span(secret.data(), secret.size()));
  std::vector<std::byte> sealed = cipher.seal(pt);
  EXPECT(sealed.size() == pt.size() + 48);
  // Ciphertext must not contain plaintext.
  const std::string_view sealed_sv(reinterpret_cast<const char*>(sealed.data()), sealed.size());
  EXPECT(sealed_sv.find("top-secret-customer") == std::string_view::npos);
  const std::vector<std::byte> opened = cipher.open(sealed);
  EXPECT(opened.size() == pt.size() && std::memcmp(opened.data(), pt.data(), pt.size()) == 0);
  // Flipping one ciphertext byte must fail HMAC verification.
  sealed[20] ^= std::byte{0x01};
  EXPECT(throws([&] { (void)cipher.open(sealed); }));
  sealed[20] ^= std::byte{0x01};
  // Wiping the RAM key permanently denies decryption.
  cipher.wipe();
  EXPECT(cipher.wiped());
  EXPECT(throws([&] { (void)cipher.open(sealed); }));

  // 2. Private spill directory: startup crash sweep + tenant-isolated Warm/Cold transitions + secure erase.
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() / ("lokahi_conv_cache_test_" + std::to_string(::getpid()));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  // Plant an orphaned spill file from a simulated prior crash.
  {
    std::ofstream orphan(dir / "0123456789abcdef0123456789abcdef.lokahi.enc", std::ios::binary);
    orphan << "leftover-bytes";
  }
  {
    ConversationCache cache(dir);
    // Startup sweep must have erased the orphan.
    EXPECT(!std::filesystem::exists(dir / "0123456789abcdef0123456789abcdef.lokahi.enc"));

    const std::vector<int32_t> turn1 = {10, 20, 30, 40};
    const std::vector<int32_t> turn2 = {10, 20, 30, 40, 50, 60};
    std::vector<std::byte> payload(4096);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<std::byte>((i * 13 + 7) & 0xff);

    // Empty namespace (sealed / uncached) must never be retained.
    cache.park_warm("", turn1, payload);
    EXPECT(cache.stats().warm_chats == 0);

    // Park under tenant_a -> tenant_b must get zero hits on identical tokens.
    cache.park_warm("c_tenant_a", turn1, payload);
    EXPECT(cache.stats().warm_chats == 1 && cache.stats().warm_bytes == 4096);
    EXPECT(!cache.lookup_longest_prefix("c_tenant_b", turn2).has_value());

    // Demote tenant_a from Warm RAM -> Encrypted Cold SSD.
    const size_t freed = cache.demote_lru_warm_to_cold(4096);
    EXPECT(freed == 4096 && cache.stats().warm_chats == 0 && cache.stats().cold_chats == 1);
    size_t files_on_disk = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
      if (entry.path().filename().string().ends_with(".lokahi.enc")) ++files_on_disk;
    }
    EXPECT(files_on_disk == 1);

    // Cold hit under tenant_a decrypts, matches byte-for-byte, promotes to Warm, and erases the SSD file.
    const auto hit = cache.lookup_longest_prefix("c_tenant_a", turn2);
    EXPECT(hit.has_value() && hit->was_cold && hit->matched_tokens == 4);
    EXPECT(hit->payload.size() == payload.size() &&
           std::memcmp(hit->payload.data(), payload.data(), payload.size()) == 0);
    EXPECT(cache.stats().warm_chats == 1 && cache.stats().cold_chats == 0);
    files_on_disk = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
      if (entry.path().filename().string().ends_with(".lokahi.enc")) ++files_on_disk;
    }
    EXPECT(files_on_disk == 0);

    // Demote again and explicitly erase_namespace -> zero files on disk, zero entries.
    EXPECT(cache.demote_lru_warm_to_cold(4096) == 4096);
    EXPECT(cache.erase_namespace("c_tenant_a") == 1);
    EXPECT(cache.stats().warm_chats == 0 && cache.stats().cold_chats == 0);
    files_on_disk = 0;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
      if (entry.path().filename().string().ends_with(".lokahi.enc")) ++files_on_disk;
    }
    EXPECT(files_on_disk == 0);
  }
  std::filesystem::remove_all(dir);
}

void test_weight_streamer_and_expert_cache() {
  // 1. Unified-memory weight budget equation:
  //    B_weights = min(B_user, B_runtime - B_KV - B_activation - B_temporary).
  constexpr size_t kMiB = 1024ull * 1024ull;
  EXPECT(compute_weight_residency_budget(512 * kMiB, 2048 * kMiB, 512 * kMiB, 256 * kMiB, 128 * kMiB) == 512 * kMiB);
  EXPECT(compute_weight_residency_budget(1500 * kMiB, 2048 * kMiB, 512 * kMiB, 256 * kMiB, 128 * kMiB) == 1152 * kMiB);
  // Saturates cleanly to 0 when non-weight budgets exceed runtime ceiling.
  EXPECT(compute_weight_residency_budget(512 * kMiB, 500 * kMiB, 400 * kMiB, 200 * kMiB, 100 * kMiB) == 0);

  // 2. Forbidden / HDD cold-archive paths fail closed immediately without disk access.
  EXPECT(throws([] { validate_ssd_weight_path("/Volumes/Tyler HDD/model.safetensors"); }));
  EXPECT(throws([] { validate_ssd_weight_path("/Volumes/Tyler HDD 6TB/archive/model.safetensors"); }));

  // 3. Canonical LOKAHIPK v1 pack reader + F_NOCACHE PreadRangeLoader scatter reads.
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() / ("lokahi_weight_pack_test_" + std::to_string(::getpid()));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path pack_path = dir / "weights.lkp";
  std::vector<std::byte> t0(300), t1(512);
  for (size_t i = 0; i < t0.size(); ++i) t0[i] = static_cast<std::byte>((i * 7 + 3) & 0xff);
  for (size_t i = 0; i < t1.size(); ++i) t1[i] = static_cast<std::byte>((i * 19 + 11) & 0xff);
  {
    const std::string h0 = sha256_hex(t0);
    const std::string h1 = sha256_hex(t1);
    const uint64_t align = 4096;
    const uint64_t off0 = 4096;
    const uint64_t off1 = 8192;
    const uint64_t fsize = off1 + t1.size();
    const std::string manifest =
        "{\"alignment\":4096,\"data_offset\":4096,\"file_size\":" + std::to_string(fsize) +
        ",\"format\":\"lokahi-weight-pack\",\"tensors\":["
        "{\"length\":300,\"name\":\"expert.0\",\"offset\":4096,\"sha256\":\"" + h0 + "\"},"
        "{\"length\":512,\"name\":\"expert.1\",\"offset\":8192,\"sha256\":\"" + h1 + "\"}],"
        "\"version\":1}";
    const auto mdigest = sha256_digest(std::as_bytes(std::span(manifest.data(), manifest.size())));
    std::vector<uint8_t> file(static_cast<size_t>(fsize), 0);
    std::memcpy(file.data(), "LOKAHIPK", 8);
    auto write_u32 = [&](size_t at, uint32_t v) {
      for (int b = 0; b < 4; ++b) file[at + b] = static_cast<uint8_t>((v >> (8 * b)) & 0xffu);
    };
    auto write_u64 = [&](size_t at, uint64_t v) {
      for (int b = 0; b < 8; ++b) file[at + b] = static_cast<uint8_t>((v >> (8 * b)) & 0xffu);
    };
    write_u32(8, 1u);
    write_u32(12, 128u);
    write_u64(16, manifest.size());
    write_u64(24, off0);
    write_u64(32, fsize);
    std::memcpy(file.data() + 40, mdigest.data(), 32);
    std::memcpy(file.data() + 128, manifest.data(), manifest.size());
    std::memcpy(file.data() + off0, t0.data(), t0.size());
    std::memcpy(file.data() + off1, t1.data(), t1.size());
    (void)align;
    std::ofstream out(pack_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size()));
  }
  {
    NativeWeightPack pack(pack_path);
    EXPECT(pack.alignment() == 4096 && pack.tensors().size() == 2);
    const auto r0 = pack.read_tensor("expert.0");
    const auto r1 = pack.read_tensor("expert.1");
    EXPECT(r0 == t0 && r1 == t1);

    PreadRangeLoader loader;
    std::vector<std::byte> dst(1024);
    auto fut = loader.submit_async({pack.tensor_slice("expert.1", 128), pack.tensor_slice("expert.0", 700)},
                                   dst.data(), dst.size());
    EXPECT(fut.get() >= 0.0);
    EXPECT(std::memcmp(dst.data() + 128, t1.data(), t1.size()) == 0);
    EXPECT(std::memcmp(dst.data() + 700, t0.data(), t0.size()) == 0);
  }
  std::filesystem::remove_all(dir);

  // 4. Sparse MoE ExpertCache: batch deduplication + frequency-boosted LRU retention.
  ExpertCache ec(/*num_layers=*/2, /*num_experts=*/8, /*capacity_slots=*/3);
  // Multi-chat batch routes [2, 5, 2, 5] -> deduplicated to 2 unique misses (experts 2 and 5).
  const auto p1 = ec.plan_batch(0, std::array<int32_t, 4>{2, 5, 2, 5});
  EXPECT(p1.unique_hits == 0 && p1.unique_misses == 2 && p1.misses.size() == 2);
  EXPECT(p1.remapped_slots[0] == p1.remapped_slots[2] && p1.remapped_slots[1] == p1.remapped_slots[3]);
  // Repeatedly hit hub expert 2 so its frequency score rises, while filling slot 2 with expert 6.
  const auto p2 = ec.plan_batch(0, std::array<int32_t, 2>{2, 6});
  EXPECT(p2.unique_hits == 1 && p2.unique_misses == 1);
  const auto p3 = ec.plan_batch(0, std::array<int32_t, 2>{2, 2});
  EXPECT(p3.unique_hits == 1 && p3.unique_misses == 0);
  // Now introduce cold experts 7 and 1: expert 5 and 6 should be evicted before high-frequency hub expert 2!
  const auto p4 = ec.plan_batch(0, std::array<int32_t, 2>{7, 1});
  EXPECT(p4.unique_misses == 2);
  const auto p5 = ec.plan_batch(0, std::array<int32_t, 1>{2});
  EXPECT(p5.unique_hits == 1 && p5.unique_misses == 0);

  // 5. Dense rolling-layer planner: automatic maximum pinned-layer prefix + 2-slot overlap.
  const std::array<size_t, 4> layers{100, 100, 100, 100};
  const auto full = plan_rolling_layers(50, layers, 500, /*prefetch_distance=*/1);
  EXPECT(full.pinned_layers == 4 && full.rolling_slots == 0);
  // Budget 360: backbone(50) + 1 pinned(100) + 2 rolling slots(200) = 350 <= 360.
  const auto roll2 = plan_rolling_layers(50, layers, 360, /*prefetch_distance=*/1);
  EXPECT(roll2.pinned_layers == 1 && roll2.rolling_slots == 2 && roll2.resident_weight_bytes == 350);
  // Below minimum (backbone 50 + 1 slot 100 = 150) fails closed with ByteBudgetExceeded.
  EXPECT(throws([&] { (void)plan_rolling_layers(50, layers, 140, 1); }));
}

void test_streaming_tokenizer_parity() {
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() / ("lokahi_stream_tok_" + std::to_string(::getpid()));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);

  // Test 1: string merges + escapes + surrogate pair + merges before vocab in JSON.
  const std::string tok1 = R"({
    "version": "1.0",
    "added_tokens": [
      {"id": 15, "content": "<|im_end|>", "special": true, "normalized": false, "lstrip": false, "rstrip": false, "single_word": false}
    ],
    "normalizer": {"type": "NFC"},
    "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
    "decoder": {"type": "ByteLevel"},
    "model": {
      "type": "BPE",
      "dropout": null,
      "unk_token": null,
      "continuing_subword_prefix": "",
      "end_of_word_suffix": "",
      "byte_fallback": false,
      "fuse_unk": false,
      "ignore_merges": false,
      "merges": ["h e", "he l", "l o", "hel lo", "\" b", "\"b \"", "a \"b\""],
      "vocab": {
        "h": 0, "e": 1, "l": 2, "o": 3, "a": 4, "\"": 5, "b": 6, "\"b": 7, "\"b\"": 8,
        "he": 9, "hel": 10, "lo": 11, "hello": 12, "a\"b\"": 13, "\u00e9\uD83D\uDE00": 14
      }
    }
  })";
  const std::filesystem::path p1 = dir / "tok1.json";
  {
    std::ofstream out(p1, std::ios::binary);
    out.write(tok1.data(), static_cast<std::streamsize>(tok1.size()));
  }
  const Tokenizer streamed1 = Tokenizer::load(p1.string());
  const Tokenizer dom1 = Tokenizer::from_json(Json::parse(tok1));
  const std::string sample = "helloa\"b\"<|im_end|>";
  EXPECT(streamed1.encode(sample, true) == dom1.encode(sample, true));
  EXPECT(streamed1.decode(streamed1.encode(sample, true), false) == dom1.decode(dom1.encode(sample, true), false));
  EXPECT(streamed1.token_to_id("<|im_end|>") == 15);
  EXPECT(streamed1.token_to_id("\xC3\xA9\xF0\x9F\x98\x80") == 14);

  // Test 2: array-pair merges [["h","e"], ...].
  const std::string tok2 = R"({
    "model": {
      "type": "BPE",
      "vocab": {"h": 0, "e": 1, "he": 2, "l": 3, "o": 4, "lo": 5, "helo": 6},
      "merges": [["h", "e"], ["l", "o"], ["he", "lo"]]
    }
  })";
  const std::filesystem::path p2 = dir / "tok2.json";
  {
    std::ofstream out(p2, std::ios::binary);
    out.write(tok2.data(), static_cast<std::streamsize>(tok2.size()));
  }
  const Tokenizer streamed2 = Tokenizer::load(p2.string());
  const Tokenizer dom2 = Tokenizer::from_json(Json::parse(tok2));
  EXPECT(streamed2.encode("helo", false) == dom2.encode("helo", false));
  EXPECT(streamed2.encode("helo", false) == std::vector<int32_t>({6}));

  std::filesystem::remove_all(dir);
}

struct TestSafetensorSpec {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

void write_safetensors_with_mod16(const std::filesystem::path& path, const std::vector<TestSafetensorSpec>& specs,
                                  size_t want_payload_mod16) {
  std::string header = "{";
  size_t offset = 0;
  for (size_t i = 0; i < specs.size(); ++i) {
    const auto& s = specs[i];
    if (i) header += ",";
    header += "\"" + s.name + "\":{\"dtype\":\"" + s.dtype + "\",\"shape\":[";
    for (size_t d = 0; d < s.shape.size(); ++d) {
      if (d) header += ",";
      header += std::to_string(s.shape[d]);
    }
    header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + s.bytes.size()) + "]}";
    offset += s.bytes.size();
  }
  header += "}";
  // Pad header with trailing spaces so (8 + header.size()) % 16 == want_payload_mod16.
  while ((8 + header.size()) % 16 != want_payload_mod16) header.push_back(' ');
  const uint64_t hlen = static_cast<uint64_t>(header.size());
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(&hlen), 8);
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  for (const auto& s : specs) {
    out.write(reinterpret_cast<const char*>(s.bytes.data()), static_cast<std::streamsize>(s.bytes.size()));
  }
}

void append_quant_linear(std::vector<TestSafetensorSpec>& specs, const std::string& prefix, int rows, int cols,
                         int bits, int group, std::mt19937& rng, int experts = 0) {
  const int count = experts > 0 ? experts : 1;
  const int words_per_row = cols * bits / 32;
  const int groups_per_row = cols / group;
  std::uniform_int_distribution<uint32_t> udist(0, 0xFFFFFFFFu);
  std::uniform_real_distribution<float> sdist(0.005f, 0.02f);
  std::uniform_real_distribution<float> bdist(-0.05f, 0.05f);

  std::vector<uint8_t> wbytes(static_cast<size_t>(count) * rows * words_per_row * 4);
  std::vector<uint8_t> sbytes(static_cast<size_t>(count) * rows * groups_per_row * 2);
  std::vector<uint8_t> bbytes(static_cast<size_t>(count) * rows * groups_per_row * 2);
  auto* wp = reinterpret_cast<uint32_t*>(wbytes.data());
  auto* sp = reinterpret_cast<uint16_t*>(sbytes.data());
  auto* bp = reinterpret_cast<uint16_t*>(bbytes.data());
  for (size_t i = 0; i < wbytes.size() / 4; ++i) wp[i] = udist(rng);
  for (size_t i = 0; i < sbytes.size() / 2; ++i) {
    sp[i] = f32_to_bf16(sdist(rng));
    bp[i] = f32_to_bf16(bdist(rng));
  }
  std::vector<int64_t> wshape = experts > 0 ? std::vector<int64_t>{experts, rows, words_per_row}
                                            : std::vector<int64_t>{rows, words_per_row};
  std::vector<int64_t> sshape = experts > 0 ? std::vector<int64_t>{experts, rows, groups_per_row}
                                            : std::vector<int64_t>{rows, groups_per_row};
  specs.push_back({prefix + ".weight", "U32", wshape, std::move(wbytes)});
  specs.push_back({prefix + ".scales", "BF16", sshape, std::move(sbytes)});
  specs.push_back({prefix + ".biases", "BF16", sshape, std::move(bbytes)});
}

void append_norm_bf16(std::vector<TestSafetensorSpec>& specs, const std::string& name, int size, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(0.8f, 1.2f);
  std::vector<uint8_t> bytes(static_cast<size_t>(size) * 2);
  auto* p = reinterpret_cast<uint16_t*>(bytes.data());
  for (int i = 0; i < size; ++i) p[i] = f32_to_bf16(dist(rng));
  specs.push_back({name, "BF16", {size}, std::move(bytes)});
}

void append_dense_f32(std::vector<TestSafetensorSpec>& specs, const std::string& name, int rows, int cols,
                      std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-0.08f, 0.08f);
  std::vector<uint8_t> bytes(static_cast<size_t>(rows) * cols * 4);
  auto* p = reinterpret_cast<float*>(bytes.data());
  for (size_t i = 0; i < static_cast<size_t>(rows) * cols; ++i) p[i] = dist(rng);
  specs.push_back({name, "F32", {rows, cols}, std::move(bytes)});
}

double max_rel_error(const std::vector<float>& got, const std::vector<float>& want) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double d = static_cast<double>(got[i]) - static_cast<double>(want[i]);
    num += d * d;
    den += static_cast<double>(want[i]) * static_cast<double>(want[i]);
  }
  return std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
}

void write_minimal_tokenizer_and_template(const std::filesystem::path& dir, int vocab) {
  std::string t = "{\"version\":\"1.0\",\"model\":{\"type\":\"BPE\",\"vocab\":{";
  for (int i = 0; i < vocab; ++i) {
    if (i) t += ",";
    t += "\"t" + std::to_string(i) + "\":" + std::to_string(i);
  }
  t += "},\"merges\":[]}}";
  {
    std::ofstream out(dir / "tokenizer.json", std::ios::binary);
    out.write(t.data(), static_cast<std::streamsize>(t.size()));
  }
  const std::string tc = R"({"eos_token":"t2","bos_token":"t1","chat_template":"{% for m in messages %}{{ m.content }}{% endfor %}"})";
  {
    std::ofstream out(dir / "tokenizer_config.json", std::ios::binary);
    out.write(tc.data(), static_cast<std::streamsize>(tc.size()));
  }
}

void test_metal_zero_copy_alignment_and_moe_parity() {
#if defined(LOKAHI_WITH_METAL)
  if (!metal_available()) return;
  const std::filesystem::path base =
      std::filesystem::temp_directory_path() / ("lokahi_zc_test_" + std::to_string(::getpid()));
  std::filesystem::remove_all(base);
  const std::vector<int32_t> prompt = {1, 5, 11, 23, 37, 41};

  // Case 1 & 2: 4-bit and 8-bit quantized Llama with safetensors payload at 8 mod 16
  // (plus an intentionally misaligned 2-byte-shifted extra tensor) — old WeightArena
  // aborted zero-copy for the entire file; new WeightArena must zero-copy all matrices.
  for (int bits : {4, 8}) {
    const std::filesystem::path dir = base / ("llama_q" + std::to_string(bits));
    std::filesystem::create_directories(dir);
    std::mt19937 rng(1000u + static_cast<uint32_t>(bits));
    const int vocab = 128, hidden = 128, inter = 256, heads = 2, kv_heads = 2, head_dim = 64, group = 64;
    const std::string cfg =
        "{\"model_type\":\"llama\",\"vocab_size\":128,\"hidden_size\":128,\"intermediate_size\":256,"
        "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":2,\"head_dim\":64,"
        "\"rms_norm_eps\":1e-5,\"rope_theta\":10000.0,\"tie_word_embeddings\":true,"
        "\"quantization\":{\"bits\":" + std::to_string(bits) + ",\"group_size\":64,\"mode\":\"affine\"}}";
    { std::ofstream out(dir / "config.json"); out << cfg; }
    write_minimal_tokenizer_and_template(dir, vocab);
    std::vector<TestSafetensorSpec> specs;
    append_quant_linear(specs, "model.embed_tokens", vocab, hidden, bits, group, rng);
    append_norm_bf16(specs, "model.norm.weight", hidden, rng);
    append_norm_bf16(specs, "model.layers.0.input_layernorm.weight", hidden, rng);
    append_norm_bf16(specs, "model.layers.0.post_attention_layernorm.weight", hidden, rng);
    append_quant_linear(specs, "model.layers.0.self_attn.q_proj", heads * head_dim, hidden, bits, group, rng);
    append_quant_linear(specs, "model.layers.0.self_attn.k_proj", kv_heads * head_dim, hidden, bits, group, rng);
    append_quant_linear(specs, "model.layers.0.self_attn.v_proj", kv_heads * head_dim, hidden, bits, group, rng);
    append_quant_linear(specs, "model.layers.0.self_attn.o_proj", hidden, heads * head_dim, bits, group, rng);
    append_quant_linear(specs, "model.layers.0.mlp.gate_proj", inter, hidden, bits, group, rng);
    append_quant_linear(specs, "model.layers.0.mlp.up_proj", inter, hidden, bits, group, rng);
    append_quant_linear(specs, "model.layers.0.mlp.down_proj", hidden, inter, bits, group, rng);
    write_safetensors_with_mod16(dir / "model.safetensors", specs, /*want_payload_mod16=*/8);

    LoadOptions cpu_opts;
    cpu_opts.backend = "cpu";
    auto cpu = load_model(dir.string(), cpu_opts);
    const float* cpu_p = cpu->prefill(prompt.data(), static_cast<int>(prompt.size()));
    std::vector<float> want_prefill(cpu_p, cpu_p + vocab);
    const int32_t next_tok = argmax(want_prefill.data(), vocab);
    const float* cpu_d = cpu->decode(next_tok);
    std::vector<float> want_decode(cpu_d, cpu_d + vocab);

    for (const std::string& kv : {std::string("auto"), std::string("paged-f16")}) {
      LoadOptions metal_opts;
      metal_opts.backend = "metal";
      metal_opts.kv_cache = kv;
      auto gpu = load_model(dir.string(), metal_opts);
      const ModelLoadStats ls = gpu->load_stats();
      // Every quantized matrix must map zero-copy even with 8-mod-16 safetensors header!
      EXPECT(ls.zero_copy_weight_bytes >= gpu->weight_bytes());
      EXPECT(ls.copied_weight_bytes < gpu->weight_bytes() / 4);
      const float* gp = gpu->prefill(prompt.data(), static_cast<int>(prompt.size()));
      std::vector<float> got_prefill(gp, gp + vocab);
      EXPECT(max_rel_error(got_prefill, want_prefill) <= 2e-2);
      EXPECT(argmax(got_prefill.data(), vocab) == next_tok);
      const float* gd = gpu->decode(next_tok);
      std::vector<float> got_decode(gd, gd + vocab);
      EXPECT(max_rel_error(got_decode, want_decode) <= 2e-2);
      EXPECT(argmax(got_decode.data(), vocab) == argmax(want_decode.data(), vocab));
    }
  }

  // Case 3: Dense F32 Llama with 8-mod-16 safetensors payload (verifies float2-pair dense_mv).
  {
    const std::filesystem::path dir = base / "llama_dense_f32";
    std::filesystem::create_directories(dir);
    std::mt19937 rng(2026u);
    const int vocab = 64, hidden = 128, inter = 192;
    const std::string cfg =
        R"({"model_type":"llama","vocab_size":64,"hidden_size":128,"intermediate_size":192,
            "num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":64,
            "rms_norm_eps":1e-5,"rope_theta":10000.0,"tie_word_embeddings":true})";
    { std::ofstream out(dir / "config.json"); out << cfg; }
    std::vector<TestSafetensorSpec> specs;
    append_dense_f32(specs, "model.embed_tokens.weight", vocab, hidden, rng);
    append_norm_bf16(specs, "model.norm.weight", hidden, rng);
    append_norm_bf16(specs, "model.layers.0.input_layernorm.weight", hidden, rng);
    append_norm_bf16(specs, "model.layers.0.post_attention_layernorm.weight", hidden, rng);
    append_dense_f32(specs, "model.layers.0.self_attn.q_proj.weight", hidden, hidden, rng);
    append_dense_f32(specs, "model.layers.0.self_attn.k_proj.weight", hidden, hidden, rng);
    append_dense_f32(specs, "model.layers.0.self_attn.v_proj.weight", hidden, hidden, rng);
    append_dense_f32(specs, "model.layers.0.self_attn.o_proj.weight", hidden, hidden, rng);
    append_dense_f32(specs, "model.layers.0.mlp.gate_proj.weight", inter, hidden, rng);
    append_dense_f32(specs, "model.layers.0.mlp.up_proj.weight", inter, hidden, rng);
    append_dense_f32(specs, "model.layers.0.mlp.down_proj.weight", hidden, inter, rng);
    write_safetensors_with_mod16(dir / "model.safetensors", specs, /*want_payload_mod16=*/8);

    LoadOptions cpu_opts; cpu_opts.backend = "cpu";
    auto cpu = load_model(dir.string(), cpu_opts);
    const float* cp = cpu->prefill(prompt.data(), static_cast<int>(prompt.size()));
    std::vector<float> wp(cp, cp + vocab);
    const int32_t tok = argmax(wp.data(), vocab);
    const float* cd = cpu->decode(tok);
    std::vector<float> wd(cd, cd + vocab);

    LoadOptions gpu_opts; gpu_opts.backend = "metal"; gpu_opts.kv_cache = "paged-f16";
    auto gpu = load_model(dir.string(), gpu_opts);
    EXPECT(gpu->load_stats().zero_copy_weight_bytes >= gpu->weight_bytes());
    const float* gp = gpu->prefill(prompt.data(), static_cast<int>(prompt.size()));
    std::vector<float> got_p(gp, gp + vocab);
    EXPECT(max_rel_error(got_p, wp) <= 1e-3);
    EXPECT(argmax(got_p.data(), vocab) == tok);
    const float* gd = gpu->decode(tok);
    std::vector<float> got_d(gd, gd + vocab);
    EXPECT(max_rel_error(got_d, wd) <= 1e-3);
    EXPECT(argmax(got_d.data(), vocab) == argmax(wd.data(), vocab));
  }

  // Case 4: Contiguous stacked MoE (qwen3_moe) at 8-mod-16: add_experts must zero-copy!
  {
    const std::filesystem::path dir = base / "qwen3_moe_stacked";
    std::filesystem::create_directories(dir);
    std::mt19937 rng(3030u);
    const int vocab = 128, hidden = 128, moe_inter = 128, experts = 4, group = 64;
    const std::string cfg =
        R"({"model_type":"qwen3_moe","vocab_size":128,"hidden_size":128,"intermediate_size":128,
            "moe_intermediate_size":128,"num_experts":4,"num_experts_per_tok":2,"norm_topk_prob":true,
            "num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":64,
            "rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true,
            "quantization":{"bits":4,"group_size":64,"mode":"affine"}})";
    { std::ofstream out(dir / "config.json"); out << cfg; }
    std::vector<TestSafetensorSpec> specs;
    append_quant_linear(specs, "model.embed_tokens", vocab, hidden, 4, group, rng);
    append_norm_bf16(specs, "model.norm.weight", hidden, rng);
    append_norm_bf16(specs, "model.layers.0.input_layernorm.weight", hidden, rng);
    append_norm_bf16(specs, "model.layers.0.post_attention_layernorm.weight", hidden, rng);
    append_norm_bf16(specs, "model.layers.0.self_attn.q_norm.weight", 64, rng);
    append_norm_bf16(specs, "model.layers.0.self_attn.k_norm.weight", 64, rng);
    append_quant_linear(specs, "model.layers.0.self_attn.q_proj", 128, hidden, 4, group, rng);
    append_quant_linear(specs, "model.layers.0.self_attn.k_proj", 128, hidden, 4, group, rng);
    append_quant_linear(specs, "model.layers.0.self_attn.v_proj", 128, hidden, 4, group, rng);
    append_quant_linear(specs, "model.layers.0.self_attn.o_proj", hidden, 128, 4, group, rng);
    append_dense_f32(specs, "model.layers.0.mlp.gate.weight", experts, hidden, rng);
    append_quant_linear(specs, "model.layers.0.mlp.switch_mlp.gate_proj", moe_inter, hidden, 4, group, rng, experts);
    append_quant_linear(specs, "model.layers.0.mlp.switch_mlp.up_proj", moe_inter, hidden, 4, group, rng, experts);
    append_quant_linear(specs, "model.layers.0.mlp.switch_mlp.down_proj", hidden, moe_inter, 4, group, rng, experts);
    write_safetensors_with_mod16(dir / "model.safetensors", specs, /*want_payload_mod16=*/8);

    LoadOptions cpu_opts; cpu_opts.backend = "cpu";
    auto cpu = load_model(dir.string(), cpu_opts);
    const float* cp = cpu->prefill(prompt.data(), static_cast<int>(prompt.size()));
    std::vector<float> wp(cp, cp + vocab);
    const int32_t tok = argmax(wp.data(), vocab);
    const float* cd = cpu->decode(tok);
    std::vector<float> wd(cd, cd + vocab);

    LoadOptions gpu_opts; gpu_opts.backend = "metal"; gpu_opts.kv_cache = "paged-f16";
    auto gpu = load_model(dir.string(), gpu_opts);
    const ModelLoadStats ls = gpu->load_stats();
    // Stacked experts + attention + router all bind zero-copy with zero staging memcpy!
    EXPECT(ls.zero_copy_weight_bytes >= gpu->weight_bytes());
    const float* gp = gpu->prefill(prompt.data(), static_cast<int>(prompt.size()));
    std::vector<float> got_p(gp, gp + vocab);
    EXPECT(max_rel_error(got_p, wp) <= 2e-2);
    EXPECT(argmax(got_p.data(), vocab) == tok);
    const float* gd = gpu->decode(tok);
    std::vector<float> got_d(gd, gd + vocab);
    EXPECT(max_rel_error(got_d, wd) <= 2e-2);
    EXPECT(argmax(got_d.data(), vocab) == argmax(wd.data(), vocab));
  }

  // Case 5: Service parallel init + MTLBinaryArchive persistence + lokahi_service_get_load_stats_v1 C ABI.
  {
    const std::filesystem::path model_dir = base / "llama_q4";
    const std::filesystem::path cache_dir = base / "metal_cache";
    const std::string cfg =
        "{\"models\":[{\"id\":\"test-q4\",\"revision\":\"0000000000000000000000000000000000000000\","
        "\"artifact_digest\":\"sha256:0000000000000000000000000000000000000000000000000000000000000000\","
        "\"directory\":\"" + model_dir.string() + "\"}],"
        "\"backend\":\"metal\",\"kv_cache\":\"paged-f16\",\"max_context\":128,\"max_sequences\":1,"
        "\"metal_cache_dir\":\"" + cache_dir.string() + "\"}";
    lokahi_service* svc = nullptr;
    EXPECT(lokahi_service_create(cfg.data(), cfg.size(), &svc) == 0 && svc != nullptr);
    lokahi_service_load_stats_v1 st{};
    EXPECT(lokahi_service_get_load_stats_v1(svc, &st) == 0);
    EXPECT(st.total_seconds > 0.0);
    EXPECT(st.tokenizer_seconds >= 0.0);
    EXPECT(st.zero_copy_weight_bytes > 0);
    lokahi_service_free(svc);
    // Verify binary archive file was written into cache_dir.
    bool found_archive = false;
    for (const auto& entry : std::filesystem::directory_iterator(cache_dir)) {
      if (entry.path().extension() == ".metallib" && entry.file_size() > 0) found_archive = true;
    }
    EXPECT(found_archive);
  }

  std::filesystem::remove_all(base);
#endif
}

void test_expert_cache_anchors_waves_pack_and_resize() {
  // 1. Per-layer anchor slots protect each layer's hot expert from cross-layer LRU sweep.
  ExpertCache ec(/*num_layers=*/4, /*num_experts=*/16, /*capacity_slots=*/8, /*anchor_slots_per_layer=*/1);
  EXPECT(ec.anchor_slots() == 4);

  // Warm layer 0 with expert 3 -> lands in layer 0's protected anchor slot.
  const auto p0 = ec.plan_batch(0, std::array<int32_t, 2>{3, 7});
  EXPECT(p0.unique_misses == 2 && p0.unique_hits == 0);
  EXPECT(p0.warm_remapped_slots[0] == -1 && p0.warm_remapped_slots[1] == -1);
  EXPECT(p0.miss_remapped_slots[0] == p0.remapped_slots[0] && p0.miss_remapped_slots[1] == p0.remapped_slots[1]);

  // Sweep layers 1, 2, 3 with 18 distinct experts (> dynamic pool of 4 slots).
  for (int layer = 1; layer < 4; ++layer) {
    for (int e = 0; e < 6; ++e) {
      (void)ec.plan_batch(layer, std::array<int32_t, 1>{e});
    }
  }
  // Layer 0's anchor expert (3) must STILL be resident (1 hit, 0 misses), while cold expert 11 misses.
  const auto p_after = ec.plan_batch(0, std::array<int32_t, 2>{3, 11});
  EXPECT(p_after.unique_hits == 1 && p_after.unique_misses == 1);
  EXPECT(p_after.warm_remapped_slots[0] == p_after.remapped_slots[0] && p_after.warm_remapped_slots[1] == -1);
  EXPECT(p_after.miss_remapped_slots[0] == -1 && p_after.miss_remapped_slots[1] == p_after.remapped_slots[1]);

  // 2. Double-buffered A/B wave prefill: every pair covered once, adjacent waves use disjoint cache slots.
  ExpertCache wave_ec(/*num_layers=*/2, /*num_experts=*/12, /*capacity_slots=*/6, /*anchor_slots_per_layer=*/1);
  (void)wave_ec.plan_batch(0, std::array<int32_t, 1>{0});  // warm anchor expert 0
  std::vector<int32_t> chunk_experts;
  for (int t = 0; t < 16; ++t) {
    chunk_experts.push_back(t % 10);
    chunk_experts.push_back((t + 3) % 10);
  }
  const auto wp = wave_ec.plan_waves(/*layer=*/0, chunk_experts);
  EXPECT(!wp.warm_wave.experts.empty() && wp.miss_waves.size() >= 2);
  std::vector<int> pair_visits(chunk_experts.size(), 0);
  auto visit_wave = [&](const ExpertCache::Wave& w) {
    for (const auto& we : w.experts) {
      for (int32_t pair : we.pairs) {
        EXPECT(pair >= 0 && static_cast<size_t>(pair) < chunk_experts.size());
        ++pair_visits[static_cast<size_t>(pair)];
      }
    }
  };
  visit_wave(wp.warm_wave);
  for (const auto& w : wp.miss_waves) visit_wave(w);
  for (int v : pair_visits) EXPECT(v == 1);

  auto collect_slots = [](const ExpertCache::Wave& w) {
    std::vector<int32_t> s;
    for (const auto& we : w.experts) s.push_back(we.slot);
    for (const auto& m : w.misses) s.push_back(m.slot);
    return s;
  };
  if (wp.wave1_overlaps_warm && !wp.miss_waves.empty()) {
    const auto sw = collect_slots(wp.warm_wave);
    const auto s1 = collect_slots(wp.miss_waves.front());
    for (int32_t a : sw) {
      for (int32_t b : s1) EXPECT(a != b);
    }
  }
  for (size_t wi = 0; wi + 1 < wp.miss_waves.size(); ++wi) {
    const auto s_a = collect_slots(wp.miss_waves[wi]);
    const auto s_b = collect_slots(wp.miss_waves[wi + 1]);
    for (int32_t a : s_a) {
      for (int32_t b : s_b) EXPECT(a != b);
    }
  }

  // 3. Live ExpertCache::resize() preserves anchors & MRU entries on shrink and grow, fails closed below min_slots.
  ExpertCache rs_ec(/*num_layers=*/2, /*num_experts=*/8, /*capacity_slots=*/8, /*anchor_slots_per_layer=*/1);
  (void)rs_ec.plan_batch(0, std::array<int32_t, 2>{1, 2});
  (void)rs_ec.plan_batch(1, std::array<int32_t, 2>{4, 5});
  const auto bad_shrink = rs_ec.resize(/*new_capacity_slots=*/2, /*min_slots=*/4);
  EXPECT(!bad_shrink.has_value() && rs_ec.capacity_slots() == 8);
  const auto shrink = rs_ec.resize(/*new_capacity_slots=*/5, /*min_slots=*/4);
  EXPECT(shrink.has_value() && rs_ec.capacity_slots() == 5 && rs_ec.anchor_slots() == 2);
  // Both layer anchors (0,1) and (1,4) must remain hits after shrink!
  EXPECT(rs_ec.plan_batch(0, std::array<int32_t, 1>{1}).unique_hits == 1);
  EXPECT(rs_ec.plan_batch(1, std::array<int32_t, 1>{4}).unique_hits == 1);
  const auto grow = rs_ec.resize(/*new_capacity_slots=*/10, /*min_slots=*/4);
  EXPECT(grow.has_value() && rs_ec.capacity_slots() == 10);
  EXPECT(rs_ec.plan_batch(0, std::array<int32_t, 1>{1}).unique_hits == 1);
  EXPECT(rs_ec.plan_batch(1, std::array<int32_t, 1>{4}).unique_hits == 1);

  // 4. Canonical LOKAHIPK v1 writer (write_native_weight_pack): 4 KiB alignment, atomic write, guards.
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() / ("lokahi_pack_writer_test_" + std::to_string(::getpid()));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path pack_path = dir / "experts.pack";
  std::vector<std::byte> row0(5000), row1(4096);
  for (size_t i = 0; i < row0.size(); ++i) row0[i] = static_cast<std::byte>((i * 29 + 5) & 0xff);
  for (size_t i = 0; i < row1.size(); ++i) row1[i] = static_cast<std::byte>((i * 43 + 9) & 0xff);
  const std::vector<WeightPackWriteEntry> entries = {
      {"layer.0.expert.0", row0},
      {"layer.0.expert.1", row1},
  };
  write_native_weight_pack(pack_path, entries, /*alignment=*/4096, /*min_free_reserve_bytes=*/0);
  {
    NativeWeightPack pack(pack_path);
    EXPECT(pack.alignment() == 4096 && pack.tensors().size() == 2);
    const auto s0 = pack.tensor_slice("layer.0.expert.0", 0);
    const auto s1 = pack.tensor_slice("layer.0.expert.1", 0);
    EXPECT((s0.file_offset % 4096) == 0 && (s1.file_offset % 4096) == 0);
    EXPECT(pack.read_tensor("layer.0.expert.0") == row0);
    EXPECT(pack.read_tensor("layer.0.expert.1") == row1);
  }
  const std::vector<WeightPackWriteEntry> one_entry = {{"a", row0}};
  // Free-space reserve guard fails closed when reserve exceeds disk free space.
  EXPECT(throws([&] {
    write_native_weight_pack(dir / "blocked.pack", one_entry, 4096,
                             std::numeric_limits<uint64_t>::max());
  }));
  // Forbidden HDD paths fail closed.
  EXPECT(throws([&] {
    write_native_weight_pack("/Volumes/Tyler HDD 6TB/blocked.pack", one_entry, 4096, 0);
  }));
  std::filesystem::remove_all(dir);
}

void test_dynamic_governor_elastic_moe() {
  constexpr uint64_t kMiB = 1024ull * 1024ull;
  constexpr uint64_t kGiB = 1024ull * kMiB;
  SystemTelemetry norm;
  norm.memory_pressure = MemoryPressure::normal;
  norm.thermal_state = ThermalState::nominal;

  CapacitySnapshot snap;
  snap.pinned_backbone_bytes = 6 * kGiB;
  snap.expert_row_bytes = 256 * kMiB;
  snap.min_expert_slots = 16;   // 4 GiB minimum expert cache -> 10 GiB minimum total
  snap.max_expert_slots = 128;  // 32 GiB full experts -> 38 GiB total
  snap.current_expert_slots = 48;
  snap.weight_bytes = 6 * kGiB + 48 * 256 * kMiB;
  snap.total_expert_bytes = 32 * kGiB;
  snap.kv_bytes_per_token = 64 * 1024;
  snap.max_slots = 4;
  snap.active_chats = 1;
  snap.active_kv_bytes = 512 * kMiB;
  snap.warm_kv_bytes = 1 * kGiB;
  snap.measured_step_ms = 80.0;
  snap.avg_io_stall_ms = 4.0;  // 5% stall
  snap.supports_mtp = true;

  // 1. 24 GiB RAM budget (< 38 GiB full weights, > 10 GiB backbone+min): NO unload cliff!
  const auto p_speed = RuntimeGovernor::plan_capacity(
      LokahiPolicy::from_objective(PolicyObjective::max_speed, 24 * kGiB, 10 * kGiB), snap, norm);
  const auto p_stor = RuntimeGovernor::plan_capacity(
      LokahiPolicy::from_objective(PolicyObjective::min_storage, 24 * kGiB, 10 * kGiB), snap, norm);
  const auto p_bal = RuntimeGovernor::plan_capacity(
      LokahiPolicy::from_objective(PolicyObjective::balanced, 24 * kGiB, 10 * kGiB), snap, norm);
  const auto p_ram = RuntimeGovernor::plan_capacity(
      LokahiPolicy::from_objective(PolicyObjective::min_ram, 24 * kGiB, 10 * kGiB), snap, norm);
  EXPECT(!p_speed.unload_required && !p_bal.unload_required && !p_ram.unload_required);
  EXPECT(p_speed.target_expert_slots > p_stor.target_expert_slots);
  EXPECT(p_stor.target_expert_slots > p_bal.target_expert_slots);
  EXPECT(p_bal.target_expert_slots > p_ram.target_expert_slots);
  EXPECT(p_ram.target_expert_slots >= snap.min_expert_slots);
  EXPECT(p_speed.enable_mtp && !p_ram.enable_mtp);

  // 2. Phase-aware prefill workspace reserve: prefill uses fewer expert slots than decode on tight RAM.
  CapacitySnapshot prefill_snap = snap;
  prefill_snap.is_prefill_phase = true;
  const auto p_prefill = RuntimeGovernor::plan_capacity(
      LokahiPolicy::from_objective(PolicyObjective::balanced, 20 * kGiB, 10 * kGiB), prefill_snap, norm);
  const auto p_decode = RuntimeGovernor::plan_capacity(
      LokahiPolicy::from_objective(PolicyObjective::balanced, 20 * kGiB, 10 * kGiB), snap, norm);
  EXPECT(p_prefill.target_expert_slots < p_decode.target_expert_slots);

  // 3. High SSD stall ratio (> 30%) boosts ExpertCache priority and enables MTP when cool.
  CapacitySnapshot stalled = snap;
  stalled.measured_step_ms = 100.0;
  stalled.avg_io_stall_ms = 55.0;  // 55% SSD stall
  const auto p_stalled = RuntimeGovernor::plan_capacity(
      LokahiPolicy::from_objective(PolicyObjective::balanced, 24 * kGiB, 10 * kGiB), stalled, norm);
  EXPECT(p_stalled.target_expert_slots > p_bal.target_expert_slots);
  EXPECT(p_stalled.enable_mtp);

  // Serious thermal disables MTP even under SSD stalls.
  SystemTelemetry hot = norm;
  hot.thermal_state = ThermalState::serious;
  const auto p_hot = RuntimeGovernor::plan_capacity(
      LokahiPolicy::from_objective(PolicyObjective::balanced, 24 * kGiB, 10 * kGiB), stalled, hot);
  EXPECT(!p_hot.enable_mtp);

  // 4. Critical memory pressure shrinks to min_expert_slots and disables MTP.
  SystemTelemetry crit = norm;
  crit.memory_pressure = MemoryPressure::critical;
  const auto p_crit = RuntimeGovernor::plan_capacity(
      LokahiPolicy::from_objective(PolicyObjective::max_speed, 24 * kGiB, 10 * kGiB), snap, crit);
  EXPECT(p_crit.target_expert_slots == snap.min_expert_slots && !p_crit.enable_mtp);

  // 5. RAM budget below pinned backbone + min_expert_slots triggers unload_required.
  const auto p_tiny = RuntimeGovernor::plan_capacity(
      LokahiPolicy::from_objective(PolicyObjective::balanced, 8 * kGiB, 10 * kGiB), snap, norm);
  EXPECT(p_tiny.unload_required && !p_tiny.admit_now && p_tiny.target_expert_slots == snap.min_expert_slots);
}

void test_metal_streamed_moe_overlap_pack_waves_and_resize() {
#if defined(LOKAHI_WITH_METAL)
  if (!metal_available()) return;
  const std::filesystem::path base =
      std::filesystem::temp_directory_path() / ("lokahi_moe_tiered_test_" + std::to_string(::getpid()));
  std::filesystem::remove_all(base);
  const std::filesystem::path dir = base / "glm4_moe_2l_8e";
  std::filesystem::create_directories(dir);

  // Build a realistic 3-layer 8-expert K=2 glm4_moe checkpoint with resident shared_experts,
  // zero-centered embeddings (so 24 tokens route across all 8 experts!), and >= 2 KiB banks.
  std::mt19937 rng(4242u);
  const int vocab = 128, hidden = 256, moe_inter = 256, experts = 8, num_layers = 3, group = 64;
  const std::string cfg =
      R"({"model_type":"glm4_moe","vocab_size":128,"hidden_size":256,"intermediate_size":256,
          "moe_intermediate_size":256,"n_routed_experts":8,"num_experts_per_tok":2,
          "n_shared_experts":1,"norm_topk_prob":true,"n_group":1,"topk_group":1,
          "routed_scaling_factor":1.0,"scoring_func":"sigmoid","topk_method":"noaux_tc",
          "first_k_dense_replace":0,"num_hidden_layers":3,"num_attention_heads":4,
          "num_key_value_heads":2,"head_dim":64,"rms_norm_eps":1e-5,"rope_theta":10000.0,
          "tie_word_embeddings":true,"quantization":{"bits":4,"group_size":64,"mode":"affine"}})";
  { std::ofstream out(dir / "config.json"); out << cfg; }
  {
    // Single-char tokens 'a'..'z' at ids 10..35 so BPE with empty merges tokenizes "abcde" cleanly.
    std::string tok = "{\"version\":\"1.0\",\"model\":{\"type\":\"BPE\",\"vocab\":{";
    for (int i = 0; i < vocab; ++i) {
      if (i) tok += ",";
      if (i >= 10 && i < 36) {
        tok += std::string("\"") + static_cast<char>('a' + (i - 10)) + "\":" + std::to_string(i);
      } else {
        tok += "\"t" + std::to_string(i) + "\":" + std::to_string(i);
      }
    }
    tok += "},\"merges\":[]}}";
    std::ofstream out(dir / "tokenizer.json", std::ios::binary);
    out.write(tok.data(), static_cast<std::streamsize>(tok.size()));
    const std::string tc = R"({"eos_token":"t2","bos_token":"t1","chat_template":"{% for m in messages %}{{ m.content }}{% endfor %}"})";
    std::ofstream out2(dir / "tokenizer_config.json", std::ios::binary);
    out2.write(tc.data(), static_cast<std::streamsize>(tc.size()));
  }

  std::vector<TestSafetensorSpec> specs;
  // Zero-centered affine quantized embeddings (bias = -7.5 * scale) so tokens span all orthants.
  {
    const int words_per_row = hidden * 4 / 32;
    const int groups_per_row = hidden / group;
    std::uniform_int_distribution<uint32_t> udist(0, 0xFFFFFFFFu);
    std::uniform_real_distribution<float> sdist(0.01f, 0.03f);
    std::vector<uint8_t> wbytes(static_cast<size_t>(vocab) * words_per_row * 4);
    std::vector<uint8_t> sbytes(static_cast<size_t>(vocab) * groups_per_row * 2);
    std::vector<uint8_t> bbytes(static_cast<size_t>(vocab) * groups_per_row * 2);
    auto* wp = reinterpret_cast<uint32_t*>(wbytes.data());
    auto* sp = reinterpret_cast<uint16_t*>(sbytes.data());
    auto* bp = reinterpret_cast<uint16_t*>(bbytes.data());
    for (size_t i = 0; i < wbytes.size() / 4; ++i) wp[i] = udist(rng);
    for (size_t i = 0; i < sbytes.size() / 2; ++i) {
      const float s = sdist(rng);
      sp[i] = f32_to_bf16(s);
      bp[i] = f32_to_bf16(-7.5f * s);
    }
    specs.push_back({"model.embed_tokens.weight", "U32", {vocab, words_per_row}, std::move(wbytes)});
    specs.push_back({"model.embed_tokens.scales", "BF16", {vocab, groups_per_row}, std::move(sbytes)});
    specs.push_back({"model.embed_tokens.biases", "BF16", {vocab, groups_per_row}, std::move(bbytes)});
  }
  append_norm_bf16(specs, "model.norm.weight", hidden, rng);
  for (int l = 0; l < num_layers; ++l) {
    const std::string lp = "model.layers." + std::to_string(l);
    append_norm_bf16(specs, lp + ".input_layernorm.weight", hidden, rng);
    append_norm_bf16(specs, lp + ".post_attention_layernorm.weight", hidden, rng);
    append_quant_linear(specs, lp + ".self_attn.q_proj", 4 * 64, hidden, 4, group, rng);
    append_quant_linear(specs, lp + ".self_attn.k_proj", 2 * 64, hidden, 4, group, rng);
    append_quant_linear(specs, lp + ".self_attn.v_proj", 2 * 64, hidden, 4, group, rng);
    append_quant_linear(specs, lp + ".self_attn.o_proj", hidden, 4 * 64, 4, group, rng);
    {
      // Strong varied router weights + zero correction bias so 24 tokens spread across all 8 experts!
      std::uniform_real_distribution<float> rdist(-1.0f, 1.0f);
      std::vector<uint8_t> rbytes(static_cast<size_t>(experts) * hidden * 4);
      auto* rp = reinterpret_cast<float*>(rbytes.data());
      for (size_t i = 0; i < static_cast<size_t>(experts) * hidden; ++i) rp[i] = rdist(rng);
      specs.push_back({lp + ".mlp.gate.weight", "F32", {experts, hidden}, std::move(rbytes)});
      std::vector<uint8_t> corr(static_cast<size_t>(experts) * 4, 0u);
      specs.push_back({lp + ".mlp.gate.e_score_correction_bias", "F32", {experts}, std::move(corr)});
    }
    append_quant_linear(specs, lp + ".mlp.shared_experts.gate_proj", moe_inter, hidden, 4, group, rng);
    append_quant_linear(specs, lp + ".mlp.shared_experts.up_proj", moe_inter, hidden, 4, group, rng);
    append_quant_linear(specs, lp + ".mlp.shared_experts.down_proj", hidden, moe_inter, 4, group, rng);
    append_quant_linear(specs, lp + ".mlp.switch_mlp.gate_proj", moe_inter, hidden, 4, group, rng, experts);
    append_quant_linear(specs, lp + ".mlp.switch_mlp.up_proj", moe_inter, hidden, 4, group, rng, experts);
    append_quant_linear(specs, lp + ".mlp.switch_mlp.down_proj", hidden, moe_inter, 4, group, rng, experts);
  }
  write_safetensors_with_mod16(dir / "model.safetensors", specs, /*want_payload_mod16=*/8);

  // Long prompt (>= 24 tokens) forces grouped prefill AND activates > cache slots per layer for wave prefill!
  const std::vector<int32_t> long_prompt = {
      1, 5, 11, 23, 37, 41, 13, 17, 29, 31, 43, 47,
      53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103
  };
  const int decode_steps = 8;

  // Oracles: CPU float32 + full-resident Metal.
  LoadOptions cpu_opts;
  cpu_opts.backend = "cpu";
  auto cpu = load_model(dir.string(), cpu_opts);
  const float* cpu_pl = cpu->prefill(long_prompt.data(), static_cast<int>(long_prompt.size()));
  std::vector<float> cpu_prefill_logits(cpu_pl, cpu_pl + vocab);
  std::vector<int32_t> cpu_tokens = {argmax(cpu_prefill_logits.data(), vocab)};
  std::vector<float> cpu_last_logits = cpu_prefill_logits;
  for (int s = 1; s < decode_steps; ++s) {
    const float* dl = cpu->decode(cpu_tokens.back());
    cpu_last_logits.assign(dl, dl + vocab);
    cpu_tokens.push_back(argmax(dl, vocab));
  }

  LoadOptions full_opts;
  full_opts.backend = "metal";
  full_opts.kv_cache = "paged-f16";
  auto full_gpu = load_model(dir.string(), full_opts);
  const float* full_pl = full_gpu->prefill(long_prompt.data(), static_cast<int>(long_prompt.size()));
  std::vector<float> full_prefill_logits(full_pl, full_pl + vocab);
  std::vector<int32_t> full_tokens = {argmax(full_prefill_logits.data(), vocab)};
  std::vector<float> full_last_logits = full_prefill_logits;
  for (int s = 1; s < decode_steps; ++s) {
    const float* dl = full_gpu->decode(full_tokens.back());
    full_last_logits.assign(dl, dl + vocab);
    full_tokens.push_back(argmax(dl, vocab));
  }
  EXPECT(full_tokens == cpu_tokens);
  EXPECT(max_rel_error(full_prefill_logits, cpu_prefill_logits) <= 2e-2);

  // Pick a weight budget that forces ExpertCache streaming (~7 slots out of 24 experts, 3 anchors + 4 dynamic
  // -> Pool A = 2, Pool B = 2 -> 8 routed experts per layer splits into 4 double-buffered A/B waves!).
  const size_t full_bytes = full_gpu->weight_bytes();
  const size_t tight_budget = (full_bytes * 48) / 100;

  // Scenario A & C: Raw safetensors overlapped decode + per-layer anchors + double-buffered A/B wave prefill.
  {
    LoadOptions stream_opts;
    stream_opts.backend = "metal";
    stream_opts.kv_cache = "paged-f16";
    stream_opts.max_resident_weight_bytes = tight_budget;
    auto streamed = load_model(dir.string(), stream_opts);
    const auto ws0 = streamed->weight_stream_stats();
    EXPECT(ws0.has_value() && ws0->moe_expert_streaming);
    EXPECT(!ws0->expert_row_pack_active);
    EXPECT(ws0->expert_cache_slots < static_cast<size_t>(num_layers * experts));
    EXPECT(ws0->expert_anchor_slots == static_cast<size_t>(num_layers));

    const float* sp = streamed->prefill(long_prompt.data(), static_cast<int>(long_prompt.size()));
    std::vector<float> got_prefill(sp, sp + vocab);
    EXPECT(max_rel_error(got_prefill, full_prefill_logits) <= 2e-3);
    EXPECT(max_rel_error(got_prefill, cpu_prefill_logits) <= 2e-2);
    std::vector<int32_t> got_tokens = {argmax(got_prefill.data(), vocab)};
    std::vector<float> got_last = got_prefill;
    for (int s = 1; s < decode_steps; ++s) {
      const float* dl = streamed->decode(got_tokens.back());
      got_last.assign(dl, dl + vocab);
      got_tokens.push_back(argmax(dl, vocab));
    }
    EXPECT(got_tokens == full_tokens);
    EXPECT(max_rel_error(got_last, full_last_logits) <= 2e-3);
    const auto ws1 = streamed->weight_stream_stats();
    if (!ws1.has_value() || ws1->expert_misses == 0 || ws1->wave_prefill_waves < 2) {
      std::fprintf(stderr, "Scenario A diag: has=%d slots=%zu anchors=%zu hits=%llu misses=%llu waves=%llu\n",
                   ws1.has_value() ? 1 : 0, ws1 ? ws1->expert_cache_slots : 0, ws1 ? ws1->expert_anchor_slots : 0,
                   ws1 ? static_cast<unsigned long long>(ws1->expert_hits) : 0ull,
                   ws1 ? static_cast<unsigned long long>(ws1->expert_misses) : 0ull,
                   ws1 ? static_cast<unsigned long long>(ws1->wave_prefill_waves) : 0ull);
    }
    EXPECT(ws1.has_value() && ws1->expert_misses > 0 && ws1->wave_prefill_waves >= 2);
  }

  // Scenario B: Build 4 KiB-aligned LOKAHIPK expert-row pack, run parity, then reload verifying auto-detection!
  for (int pass = 0; pass < 2; ++pass) {
    LoadOptions pack_opts;
    pack_opts.backend = "metal";
    pack_opts.kv_cache = "paged-f16";
    pack_opts.max_resident_weight_bytes = tight_budget;
    pack_opts.build_expert_pack = (pass == 0);
    pack_opts.ssd_reserve_bytes = 0;
    auto packed = load_model(dir.string(), pack_opts);
    const auto ws0 = packed->weight_stream_stats();
    EXPECT(ws0.has_value() && ws0->moe_expert_streaming && ws0->expert_row_pack_active);
    EXPECT(std::filesystem::exists(dir / "lokahi_experts.pack"));

    const float* sp = packed->prefill(long_prompt.data(), static_cast<int>(long_prompt.size()));
    std::vector<float> got_prefill(sp, sp + vocab);
    EXPECT(max_rel_error(got_prefill, full_prefill_logits) <= 2e-3);
    std::vector<int32_t> got_tokens = {argmax(got_prefill.data(), vocab)};
    std::vector<float> got_last = got_prefill;
    for (int s = 1; s < decode_steps; ++s) {
      const float* dl = packed->decode(got_tokens.back());
      got_last.assign(dl, dl + vocab);
      got_tokens.push_back(argmax(dl, vocab));
    }
    EXPECT(got_tokens == full_tokens);
    EXPECT(max_rel_error(got_last, full_last_logits) <= 2e-3);
    const auto ws1 = packed->weight_stream_stats();
    if (!ws1.has_value() || ws1->expert_misses == 0 || ws1->wave_prefill_waves < 2) {
      std::fprintf(stderr, "Scenario B(pass=%d) diag: has=%d slots=%zu anchors=%zu hits=%llu misses=%llu waves=%llu\n",
                   pass, ws1.has_value() ? 1 : 0, ws1 ? ws1->expert_cache_slots : 0,
                   ws1 ? ws1->expert_anchor_slots : 0,
                   ws1 ? static_cast<unsigned long long>(ws1->expert_hits) : 0ull,
                   ws1 ? static_cast<unsigned long long>(ws1->expert_misses) : 0ull,
                   ws1 ? static_cast<unsigned long long>(ws1->wave_prefill_waves) : 0ull);
    }
    EXPECT(ws1.has_value() && ws1->expert_misses > 0 && ws1->wave_prefill_waves >= 2);
  }

  // Scenario D: Live resize_expert_cache shrink & grow mid-generation preserves exact token parity!
  {
    LoadOptions rs_opts;
    rs_opts.backend = "metal";
    rs_opts.kv_cache = "paged-f16";
    rs_opts.max_resident_weight_bytes = tight_budget;
    auto model = load_model(dir.string(), rs_opts);
    const size_t min_s = model->min_expert_cache_slots();
    const size_t max_s = model->max_expert_cache_slots();
    EXPECT(min_s > 0 && max_s > min_s);

    const float* sp = model->prefill(long_prompt.data(), static_cast<int>(long_prompt.size()));
    std::vector<int32_t> got_tokens = {argmax(sp, vocab)};
    std::vector<float> got_last(sp, sp + vocab);
    for (int s = 1; s < decode_steps; ++s) {
      if (s == 2) {
        EXPECT(model->resize_expert_cache(min_s));
        EXPECT(model->expert_cache_slots() == min_s);
      } else if (s == 5) {
        EXPECT(model->resize_expert_cache(max_s));
        EXPECT(model->expert_cache_slots() == max_s);
      }
      const float* dl = model->decode(got_tokens.back());
      got_last.assign(dl, dl + vocab);
      got_tokens.push_back(argmax(dl, vocab));
    }
    EXPECT(got_tokens == full_tokens);
    EXPECT(max_rel_error(got_last, full_last_logits) <= 2e-3);
  }

  // Scenario E: Service + live lokahi_service_set_policy_v1 + lokahi_service_get_stream_stats_v1 C ABI.
  {
    const std::string svc_cfg =
        "{\"models\":[{\"id\":\"test-moe\",\"revision\":\"0000000000000000000000000000000000000000\","
        "\"artifact_digest\":\"sha256:0000000000000000000000000000000000000000000000000000000000000000\","
        "\"directory\":\"" + dir.string() + "\"}],"
        "\"backend\":\"metal\",\"kv_cache\":\"paged-f16\",\"max_context\":128,\"max_sequences\":1,"
        "\"max_resident_weight_bytes\":" + std::to_string(tight_budget) + "}";
    lokahi_service* svc = nullptr;
    EXPECT(lokahi_service_create(svc_cfg.data(), svc_cfg.size(), &svc) == 0 && svc != nullptr);

    lokahi_service_stream_stats_v1 st0{};
    EXPECT(lokahi_service_get_stream_stats_v1(svc, &st0) == 0);
    EXPECT(st0.active == 1 && st0.expert_row_pack_active == 1);
    EXPECT(st0.expert_cache_slots > 0 && st0.expert_anchor_slots == static_cast<uint64_t>(num_layers));
    EXPECT(st0.resident_weight_bytes < st0.total_weight_bytes);

    // Lowering RAM budget below full weights (but well above pinned+min) must NOT require unload!
    const uint64_t runtime_mem_cap = std::max<uint64_t>(512ull * 1024ull * 1024ull, full_bytes * 8);
    lokahi_policy_v1 mid_pol{};
    mid_pol.ram_budget_bytes = runtime_mem_cap;
    mid_pol.ssd_budget_bytes = 0;
    mid_pol.objective = LOKAHI_OBJECTIVE_BALANCED;
    int32_t unload_req = -1;
    EXPECT(lokahi_service_set_policy_v1(svc, &mid_pol, &unload_req) == 0 && unload_req == 0);

    // Run a wire v1 chat completion end-to-end through the streamed MoE service.
    struct SinkState {
      std::mutex m;
      std::condition_variable cv;
      bool done = false;
      std::string receipt;
    } state;
    auto sink = [](void* ctx, const char* env, size_t len) {
      auto* s = static_cast<SinkState*>(ctx);
      std::string doc(env, len);
      if (doc.find("\"message_type\":\"receipt\"") != std::string::npos) {
        std::lock_guard<std::mutex> lock(s->m);
        s->receipt = std::move(doc);
        s->done = true;
        s->cv.notify_all();
      }
    };
    const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::system_clock::now().time_since_epoch())
                               .count();
    const std::string req =
        "{\"schema_version\":1,\"message_type\":\"start\",\"request_id\":\"req-moe-1\","
        "\"task_id\":\"task-moe-1\",\"operation\":\"llm.generate\","
        "\"runtime_revision\":\"0000000000000000000000000000000000000000000000000000000000000000\","
        "\"created_at_unix_ms\":" + std::to_string(now_ms) + ","
        "\"deadline_unix_ms\":" + std::to_string(now_ms + 60000) + ","
        "\"model\":{\"id\":\"test-moe\",\"revision\":\"0000000000000000000000000000000000000000\","
        "\"artifact_digest\":\"sha256:0000000000000000000000000000000000000000000000000000000000000000\","
        "\"adapter_id\":\"glm4_moe\",\"quantization\":\"mlx-4bit-group64\"},"
        "\"messages\":[{\"role\":\"user\",\"content\":\"abcde\"}],"
        "\"sampling\":{\"temperature\":0,\"top_p\":1,\"seed\":0,\"stop\":[]},"
        "\"objective\":{\"workload_class\":\"interactive\",\"context_tokens\":128,\"max_output_tokens\":6,"
        "\"batch_size\":1,\"target_ttft_ms\":1000,\"min_decode_tokens_per_second\":1},"
        "\"memory\":{\"max_runtime_memory_bytes\":" + std::to_string(runtime_mem_cap) + ","
        "\"max_resident_weight_bytes\":" + std::to_string(tight_budget) + ",\"ssd_offload\":\"disabled\"},"
        "\"deployment_mode\":\"supported\"}";
    const int start_rc = lokahi_service_start(svc, req.data(), req.size(), sink, &state);
    if (start_rc != 0) {
      std::fprintf(stderr, "Scenario E start error: %s\n", lokahi_last_error());
    }
    EXPECT(start_rc == 0);
    if (start_rc == 0) {
      std::unique_lock<std::mutex> lock(state.m);
      state.cv.wait(lock, [&] { return state.done; });
      if (state.receipt.find("\"status\":\"completed\"") == std::string::npos) {
        std::fprintf(stderr, "Scenario E receipt: %s\n", state.receipt.c_str());
      }
      EXPECT(state.receipt.find("\"status\":\"completed\"") != std::string::npos);
    }

    lokahi_service_stream_stats_v1 st1{};
    EXPECT(lokahi_service_get_stream_stats_v1(svc, &st1) == 0);
    EXPECT(st1.active == 1 && st1.bytes_loaded > 0 && st1.expert_misses > 0);

    // Lowering RAM budget below minimum pinned backbone + min expert slots MUST report unload_required == 1.
    lokahi_policy_v1 tiny_pol{};
    tiny_pol.ram_budget_bytes = 64 * 1024;
    tiny_pol.ssd_budget_bytes = 0;
    tiny_pol.objective = LOKAHI_OBJECTIVE_MIN_RAM;
    EXPECT(lokahi_service_set_policy_v1(svc, &tiny_pol, &unload_req) == 0 && unload_req == 1);

    lokahi_service_free(svc);
  }

  // Scenario F: Unlink-safety — streamed MoE (both raw safetensors and packed LOKAHIPK)
  // eagerly opens MTLIOFileHandle + F_NOCACHE fds at load time so unlinking the
  // materialized directory immediately after load_model() still produces exact parity!
  for (bool use_pack : {false, true}) {
    const std::filesystem::path udir = base / (use_pack ? "unlink_packed" : "unlink_raw");
    std::filesystem::remove_all(udir);
    std::filesystem::create_directories(udir);
    std::filesystem::copy_file(dir / "config.json", udir / "config.json");
    std::filesystem::copy_file(dir / "model.safetensors", udir / "model.safetensors");
    if (use_pack) {
      std::filesystem::copy_file(dir / "lokahi_experts.pack", udir / "lokahi_experts.pack");
    }
    LoadOptions uopts;
    uopts.backend = "metal";
    uopts.kv_cache = "paged-f16";
    uopts.max_resident_weight_bytes = tight_budget;
    auto umodel = load_model(udir.string(), uopts);
    // Delete the entire backing directory before running any inference!
    std::filesystem::remove_all(udir);
    EXPECT(!std::filesystem::exists(udir));

    const float* up = umodel->prefill(long_prompt.data(), static_cast<int>(long_prompt.size()));
    std::vector<int32_t> utokens = {argmax(up, vocab)};
    for (int s = 1; s < decode_steps; ++s) {
      const float* dl = umodel->decode(utokens.back());
      utokens.push_back(argmax(dl, vocab));
    }
    EXPECT(utokens == full_tokens);
    const auto uws = umodel->weight_stream_stats();
    EXPECT(uws.has_value() && uws->bytes_loaded > 0 && uws->expert_misses > 0);
    EXPECT(uws->expert_row_pack_active == use_pack);
  }

  std::filesystem::remove_all(base);
#endif
}

int main() {
  test_json();
  test_half();
  test_quant_kernels();
  test_quant_config();
  test_mxfp4_kernels();
  test_safetensors();
  test_thread_pool();
  test_unicode();
  test_regex();
  test_tokenizer_stable_prefix();
  test_byte_level_stable_prefix();
  test_sampling();
  test_gemma3_config();
  test_gemma4_config();
  test_gpt_oss_config();
  test_glm_config();
  test_deepseek_configs();
  test_qwen3_5_configs();
  test_muse_glimmer_config();
  test_kv_cache_option();
  test_prompt_lookup_drafter();
  test_draft_budget();
  test_mrope_injection_plan();
  test_timed_video_plan();
  test_qwen3_vl_config();
  test_qwen2_5_vl_config();
  test_qwen2_vl_config();
  test_qwen2_5_vl_window_order();
  test_qwen3_5_vision_config();
  test_dynamic_governor();
  test_conversation_cache_and_encrypted_spill();
  test_weight_streamer_and_expert_cache();
  test_streaming_tokenizer_parity();
  test_metal_zero_copy_alignment_and_moe_parity();
  test_expert_cache_anchors_waves_pack_and_resize();
  test_dynamic_governor_elastic_moe();
  test_metal_streamed_moe_overlap_pack_waves_and_resize();
  if (g_failures) {
    std::fprintf(stderr, "%d expectation(s) failed\n", g_failures);
    return 1;
  }
  std::printf("lokahi_engine_tests: all passed\n");
  return 0;
}
