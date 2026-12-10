#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>

#include "channel_rounding_fixture.h"
#include "half.h"
#include "kv_paged.h"
#include "metal/metal_paged_kv.h"
#include "turboquant.h"

using namespace lokahi;

namespace {

std::array<KvPageView, 3> make_fixture() {
  const std::array layers = {PagedKvLayer{2, 64}};
  PagedKvCache cache(layers, {.fp16_tail = 32, .max_staged = 160, .scalar_bits = 3});
  auto seq = cache.lookup({});
  std::vector<uint16_t> row(cache.row_half_elements());
  for (int32_t token = 0; token < 132; ++token) {
    for (size_t i = 0; i < row.size(); ++i) row[i] = f32_to_f16(static_cast<float>((i + token) % 211) / 64);
    seq.stage(token, row);
  }
  seq.accept(132);
  return {seq.page(0), seq.page(1), seq.page(2)};
}

bool check_page(id<MTLDevice> device, id<MTLCommandQueue> queue, const KvPageView& page) {
  constexpr auto options = MTLResourceStorageModeShared;
  // The fixture holds the page lease until the GPU blit completes.
  void* bytes = const_cast<std::byte*>(page.bytes.get());
  id<MTLBuffer> source = [device newBufferWithBytesNoCopy:bytes length:page.allocation_bytes
                                                   options:options deallocator:nil];
  id<MTLBuffer> output = [device newBufferWithLength:page.allocation_bytes options:options];
  id<MTLCommandBuffer> commands = [queue commandBuffer];
  id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
  if (!source || !output || !blit || source.contents != bytes) return false;
  [blit copyFromBuffer:source sourceOffset:0 toBuffer:output destinationOffset:0 size:page.allocation_bytes];
  [blit endEncoding];
  [commands commit];
  [commands waitUntilCompleted];
  return commands.status == MTLCommandBufferStatusCompleted &&
         std::memcmp(output.contents, bytes, page.allocation_bytes) == 0;
}

// Same generated dyadic FP16 inputs as the native and NumPy fixtures.
float fixture(size_t column, size_t position, size_t salt) {
  const size_t code = (17 * (position + 1) * (column + 3) + 29 * column * column + 31 * salt +
                       7 * (position + 3) * salt) % 211;
  return (static_cast<int>(code) - 105) / 64.0f;
}

void emit_hex(std::span<const std::byte> bytes) {
  constexpr char digits[] = "0123456789abcdef";
  std::cout << '"';
  for (std::byte byte : bytes) {
    const unsigned value = std::to_integer<unsigned>(byte);
    std::cout << digits[value >> 4] << digits[value & 15];
  }
  std::cout << '"';
}

bool checks_channel_rounding(id<MTLDevice> device, id<MTLCommandQueue> queue) {
  constexpr size_t width = 64, tokens = 101;
  const std::array layers = {PagedKvLayer{1, width}};
  for (const auto& fixture : test::channel_rounding_cases) {
    MetalPagedKv pager(device, queue, layers, fixture.options(), false);
    pager.prepare(0, tokens);
    std::array<int32_t, tokens> ids{};
    auto* words = static_cast<uint16_t*>(pager.scratch().contents);
    std::fill_n(words, tokens * 2 * width, 0);
    for (size_t t = 0; t < tokens; ++t) {
      ids[t] = static_cast<int32_t>(t);
      words[t * 2 * width] = fixture.first_key(ids[t]);
    }
    pager.publish(ids);
    if (!fixture.matches(pager.page(1))) return false;
  }
  return true;
}

bool packs_zero_and_layer_aliases(id<MTLDevice> device, id<MTLCommandQueue> queue) {
  constexpr size_t width = 64;
  constexpr size_t tokens = 100;
  const std::array layers = {PagedKvLayer{1, width, -1, true}, PagedKvLayer{1, width, 0, true}};
  MetalPagedKv pager(device, queue, layers, {.fp16_tail = 32, .max_staged = tokens, .scalar_bits = 3}, false);
  std::array<int32_t, tokens> ids{};
  pager.prepare(0, tokens);
  auto* values = static_cast<uint16_t*>([pager.scratch() contents]);
  std::fill_n(values, tokens * width, 0);
  values[PagedKvCache::sink_tokens * width] = f32_to_f16(std::numeric_limits<float>::infinity());
  try {
    pager.stage(ids);
    return false;
  } catch (const std::exception& error) {
    if (std::string_view(error.what()).find("requires finite FP16 inputs") == std::string_view::npos) return false;
  }
  // The failed staging attempt leaves the sequence ready to retry.
  pager.prepare(0, tokens);
  std::fill_n(static_cast<uint16_t*>([pager.scratch() contents]), tokens * width, 0);
  pager.stage(ids);
  pager.accept(tokens);
  const auto packed = pager.page(1);
  const size_t scalar_bytes = width * 3 / 8;
  const auto* data = packed.bytes.get();
  const std::array<std::byte, 4> zero{};
  return packed.compressed && packed.tokens == 64 &&
         std::memcmp(data, zero.data(), zero.size()) == 0 &&
         std::memcmp(data + 4 + scalar_bytes, zero.data(), zero.size()) == 0 &&
         data[8 + scalar_bytes] == std::byte{0xff};
}

bool checks_sparse_value_corrections(id<MTLDevice> device, id<MTLCommandQueue> queue, int bits, size_t width, int gqa = 2) {
  constexpr size_t tokens = 100;
  const std::array<size_t, 5> counts{0, 1, 3, 47, 64};
  const std::array layers{PagedKvLayer{counts.size(), width}};
  const PagedKvOptions options{.fp16_tail = 32, .max_staged = tokens, .scalar_bits = bits,
                               .center_keys = true, .channel_keys = true, .correct_page_values = true};
  MetalPagedKv gpu(device, queue, layers, options, false, false, false, true);
  PagedKvCache cpu(layers, options);
  auto reference = cpu.lookup({});
  gpu.prepare(0, tokens);
  auto* rows = static_cast<uint16_t*>(gpu.scratch().contents);
  std::array<int32_t, tokens> ids{};
  for (size_t t = 0; t < tokens; ++t) {
    ids[t] = static_cast<int32_t>(t);
    auto row = std::span(rows + t * cpu.row_half_elements(), cpu.row_half_elements());
    for (size_t head = 0; head < counts.size(); ++head) {
      for (size_t d = 0; d < width; ++d) {
        row[(2 * head) * width + d] = f32_to_f16(fixture(d, t, 1));
        const bool active = t >= 4 && t - 4 < counts[head];
        row[(2 * head + 1) * width + d] = active ? f32_to_f16(fixture(d, t, 2)) : 0;
      }
    }
    reference.stage(ids[t], row);
  }
  reference.accept(tokens);
  gpu.publish(ids);
  const size_t offset = cpu.layer_value_correction_offset(0);
  if (!offset || std::memcmp(reference.page(1).bytes.get() + offset, gpu.page(1).bytes.get() + offset,
                             counts.size() * width * sizeof(uint16_t)) != 0) return false;

  gpu.prepare(tokens, 1);
  auto* last = static_cast<uint16_t*>(gpu.scratch().contents) + gpu.scratch_base() * cpu.row_half_elements();
  std::fill_n(last, cpu.row_half_elements(), 0);
  reference.stage(tokens, {last, cpu.row_half_elements()});
  const int heads = gqa * static_cast<int>(counts.size());
  std::vector<float> queries(heads * width);
  for (int h = 0; h < heads; ++h)
    for (size_t i = 0; i < width; ++i) queries[h * width + i] = fixture(i, h + 1, 3);
  const size_t bytes = queries.size() * sizeof(float);
  id<MTLBuffer> q = [device newBufferWithBytes:queries.data() length:bytes options:MTLResourceStorageModeShared];
  id<MTLBuffer> out = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (!q || !out) return false;
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  gpu.attend(enc, q, out, 0, heads, 1, tokens, tokens + 1, 1.0f / std::sqrt(float(width)), 0, q, 0, false);
  [enc endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted ||
      gpu.paired_head_dispatches() != size_t(device.argumentBuffersSupport == MTLArgumentBuffersTier2)) return false;
  const auto* result = static_cast<const float*>(out.contents);
  for (int h = 0; h < heads; ++h) {
    const auto expected = reference.attend(0, h / gqa, std::span(queries).subspan(h * width, width), 0, tokens + 1);
    for (size_t i = 0; i < width; ++i)
      if (!(std::abs(result[h * width + i] - expected[i]) < 2e-4f)) return false;
  }
  return true;
}

// Exercise the decoder's scratch offsets using CPU writes to real shared
// Metal buffers. Each pass writes new values even when it retries a position.
bool checks_private_scratch(id<MTLDevice> device) {
  constexpr size_t width = 64;
  const std::array layers = {PagedKvLayer{1, width}};
  MetalPagedKv pager(device, nil, layers, {.max_context = 512, .max_staged = 128}, true);
  std::vector<int32_t> committed;
  int32_t next_id = 0;
  auto word = [](int32_t id, size_t d) { return static_cast<uint16_t>((id + 13 * d) % 16001); };
  auto pass = [&](size_t proposed, size_t kept) {
    pager.prepare(committed.size(), proposed);
    auto* rows = static_cast<uint16_t*>([pager.scratch() contents]);
    const size_t partial = committed.size() < 4 ? committed.size() : (committed.size() - 4) % 64;
    if (pager.scratch_base() != partial) return false;
    constexpr size_t stride = width * 2;
    for (size_t t = 0; t < partial; ++t) {
      const int32_t id = committed[committed.size() - partial + t];
      for (size_t d = 0; d < stride; ++d) if (rows[t * stride + d] != word(id, d)) return false;
    }
    std::vector<int32_t> ids(proposed);
    for (size_t t = 0; t < proposed; ++t) {
      ids[t] = next_id++;
      for (size_t d = 0; d < stride; ++d) rows[(partial + t) * stride + d] = word(ids[t], d);
    }
    pager.stage(ids);
    pager.accept(kept);
    committed.insert(committed.end(), ids.begin(), ids.begin() + kept);
    return true;
  };
  if (!pass(3, 2) || !pass(1, 1) || !pass(9, 7) || !pass(16, 0) || !pass(2, 1)) return false;
  if (!pass(80, 65) || !pass(1, 1) || !pass(115, 97)) return false;
  for (int t = 0; t < 160; ++t) if (!pass(1, 1)) return false;
  pager.reset();
  const size_t reused = pager.reuse_prefix(std::span(committed).first(84));
  // The sink and first page are shared. The next 16 matching FP16 rows
  // resume privately; pass() verifies their exact bits in scratch.
  if (reused != 84) return false;
  committed.resize(reused);
  if (!pass(12, 7) || !pass(1, 1)) return false;
  pager.reset();
  committed.clear();
  return pass(12, 7) && pass(1, 1);
}

// At 132 committed tokens the third page seals. At 133 the second page
// changes address and precision while the number of sealed pages stays fixed.
bool checks_page_graduation(id<MTLDevice> device, id<MTLCommandQueue> queue, int bits = 3,
                            bool channel_words = false, bool correct_values = false) {
  constexpr size_t width = 64;
  const std::array layers = {PagedKvLayer{1, width}};
  const PagedKvOptions options{.fp16_tail = 65, .max_staged = 132, .scalar_bits = bits,
                               .seed = 19, .center_keys = true, .channel_keys = channel_words,
                               .correct_page_values = correct_values};
  MetalPagedKv pager(device, queue, layers, options, false, false, channel_words);
  PagedKvCache reference(layers, options);
  auto seq = reference.lookup({});
  std::array<float, width> query{};
  for (size_t d = 0; d < width; ++d) query[d] = fixture(d, 5, 3);
  constexpr auto shared = MTLResourceStorageModeShared;
  id<MTLBuffer> q = [device newBufferWithBytes:query.data() length:sizeof(query) options:shared];
  std::array<id<MTLBuffer>, 3> outputs;
  for (auto& out : outputs) {
    out = [device newBufferWithLength:sizeof(query) options:shared];
    if (!out) return false;
  }
  if (!q) return false;
  for (size_t pos = 0; pos < 136;) {
    const size_t count = pos == 0 ? 132 : 1;
    pager.prepare(pos, count);
    auto* dst = static_cast<uint16_t*>([pager.scratch() contents]) + pager.scratch_base() * width * 2;
    std::vector<int32_t> ids(count);
    for (size_t t = 0; t < count; ++t) {
      ids[t] = static_cast<int32_t>(pos + t);
      for (size_t d = 0; d < width; ++d) {
        dst[d] = f32_to_f16(fixture(d, pos + t, 1));
        dst[width + d] = f32_to_f16(fixture(d, pos + t, 2));
      }
      seq.stage(ids[t], {dst, width * 2});
      dst += width * 2;
    }
    if (pos > 0) {
      // First widen visibility on one encoder, then start a fresh encoder
      // on the same table, as profiling does between layers.
      for (const std::array<size_t, 3>& windows :
           {std::array<size_t, 3>{32, pos + 1, 32}, std::array<size_t, 3>{pos + 1, 32, pos + 1}}) {
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [commands computeCommandEncoder];
        for (size_t i = 0; i < windows.size(); ++i) {
          const size_t before = pager.channel_word_dispatches();
          pager.attend(enc, q, outputs[i], 0, 1, 1, static_cast<int>(pos), static_cast<int>(windows[i]),
                       1.0f / std::sqrt(static_cast<float>(width)), 0, q, 0, false);
          const bool eligible = channel_words && windows[i] > 32 && pager.quantized_pages() > 0 &&
                                device.argumentBuffersSupport == MTLArgumentBuffersTier2;
          if (pager.channel_word_dispatches() != before + size_t(eligible)) return false;
        }
        [enc endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted) return false;
        for (size_t i = 0; i < windows.size(); ++i) {
          const auto expected = seq.attend(0, 0, query, pos + 1 - windows[i], pos + 1);
          const auto* result = static_cast<const float*>([outputs[i] contents]);
          for (size_t d = 0; d < width; ++d)
            if (!(std::abs(result[d] - expected[d]) < 2e-4f)) return false;
        }
      }
    }
    pager.stage(ids);
    pager.accept(count);
    seq.accept(count);
    pos += count;
  }
  return true;
}

bool checks_long_split_mask(id<MTLDevice> device, id<MTLCommandQueue> queue, int bits, bool matrix) {
  constexpr size_t width = 64;
  constexpr size_t committed = 8300;  // More pages than the split reduction has slots.
  constexpr size_t tail = 100;
  constexpr size_t first_cold = PagedKvCache::sink_tokens;
  constexpr size_t first_hot = first_cold +
      ((committed - tail - first_cold) / PagedKvCache::page_tokens) * PagedKvCache::page_tokens;
  const int heads = matrix ? 5 : 1;
  const std::array layers = {PagedKvLayer{1, width}};
  MetalPagedKv pager(device, queue, layers, {.fp16_tail = tail, .max_staged = committed, .scalar_bits = bits}, false, matrix);
  const std::vector<int32_t> ids(committed);
  pager.prepare(0, committed);
  auto* prompt = static_cast<uint16_t*>([pager.scratch() contents]);
  std::fill_n(prompt, committed * width * 2, 0);
  // At this shape the first split mixes the sink and a packed page and
  // another mixes the last packed page and the first hot page.
  std::array<uint16_t, width> value{};
  for (size_t d = 0; d < width; ++d) value[d] = f32_to_f16(fixture(d, 9, 2));
  for (size_t t : {first_cold, first_hot - 1}) std::copy(value.begin(), value.end(), prompt + (2 * t + 1) * width);
  std::fill_n(prompt + width, width, f32_to_f16(0.5f));
  std::fill_n(prompt + (2 * first_hot + 1) * width, width, f32_to_f16(-0.75f));
  TurboQuant codec(width, bits, 0);
  std::vector<std::byte> encoded(codec.value_bytes());
  std::array<float, width> cold{};
  codec.pack(value, false, encoded);
  codec.decode_value(encoded, cold);
  pager.stage(ids);
  pager.accept(ids.size());
  pager.prepare(committed, 2);
  auto* rows = static_cast<uint16_t*>([pager.scratch() contents]) + pager.scratch_base() * width * 2;
  std::fill_n(rows, width * 4, 0);
  std::fill_n(rows + width, width, f32_to_f16(1.0f));
  std::fill_n(rows + 3 * width, width, f32_to_f16(2.0f));
  const std::vector<float> query(2 * heads * width);
  std::vector<float> sink(heads);
  for (int h = 0; h < heads; ++h) sink[h] = std::log(3.0f + h);
  constexpr auto options = MTLResourceStorageModeShared;
  id<MTLBuffer> q = [device newBufferWithBytes:query.data() length:query.size() * sizeof(float) options:options];
  id<MTLBuffer> out = [device newBufferWithLength:query.size() * sizeof(float) options:options];
  id<MTLBuffer> sinks = [device newBufferWithBytes:sink.data() length:sink.size() * sizeof(float) options:options];
  if (!q || !out || !sinks) return false;
  for (int window : {70, 105, 106, static_cast<int>(committed + 2)}) {
    id<MTLCommandBuffer> commands = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [commands computeCommandEncoder];
    pager.attend(enc, q, out, 0, heads, 2, committed, window, 1.0f, 0.0f, sinks, 0, true);
    [enc endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted) return false;
    const auto* values = static_cast<const float*>(out.contents);
    for (size_t row = 0; row < 2; ++row) {
      // All keys are zero. Every visible token has weight one and the
      // learned attention sink has weight 3 + head.
      const size_t end = committed + row + 1;
      const size_t visible = std::min<size_t>(window, end), first = end - visible;
      const size_t cold_count = (first <= first_cold) + (first < first_hot);
      const float raw = (row == 0 ? 1.0f : 3.0f) + (first == 0 ? 0.5f : 0.0f) -
                        (first <= first_hot ? 0.75f : 0.0f);
      for (int h = 0; h < heads; ++h) {
        for (size_t d = 0; d < width; ++d) {
          const float expected = (raw + cold_count * cold[d]) / (3.0f + h + visible);
          if (!(std::abs(values[(row * heads + h) * width + d] - expected) < 2e-8f)) return false;
        }
      }
    }
  }
  return (pager.matrix_dispatches().second > 0) == matrix;
}

bool emit_attention(id<MTLDevice> device, id<MTLCommandQueue> queue, size_t width, int bits, bool centered = false, bool orthogonal = false) {
  const std::array layers = {PagedKvLayer{1, width}};
  MetalPagedKv pager(device, queue, layers, {.fp16_tail = 32, .max_staged = 160, .scalar_bits = bits, .seed = 19, .center_keys = centered, .orthogonal_sketch = orthogonal},
                     false);
  auto write = [&](size_t start, size_t count) {
    pager.prepare(start, count);
    auto* output = static_cast<uint16_t*>([pager.scratch() contents]) + pager.scratch_base() * width * 2;
    for (size_t pos = start; pos < start + count; ++pos) {
      for (size_t salt : {1, 2}) {
        for (size_t column = 0; column < width; ++column) *output++ = f32_to_f16(fixture(column, pos, salt));
      }
    }
  };
  write(0, 150);
  std::array<int32_t, 150> ids{};
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int32_t>(i);
  pager.stage(ids);
  pager.accept(ids.size());
  write(150, 1);

  const auto options = MTLResourceStorageModeShared;
  id<MTLBuffer> query = [device newBufferWithLength:width * sizeof(float) options:options];
  id<MTLBuffer> out = [device newBufferWithLength:width * sizeof(float) options:options];
  if (!query || !out) return false;
  auto* q = static_cast<float*>(query.contents);
  for (size_t i = 0; i < width; ++i) q[i] = fixture(i, 5, 3);
  id<MTLCommandBuffer> commands = [queue commandBuffer];
  id<MTLComputeCommandEncoder> enc = [commands computeCommandEncoder];
  pager.attend(enc, query, out, 0, 1, 1, 150, 150, 1.0f / std::sqrt(static_cast<float>(width)),
               0.0f, query, 0, false);
  [enc endEncoding];
  [commands commit];
  [commands waitUntilCompleted];
  if (commands.status != MTLCommandBufferStatusCompleted) return false;
  const auto* result = static_cast<const float*>(out.contents);
  std::cout << std::setprecision(17) << "{\"width\":" << width << ",\"bits\":" << bits << ",\"attention\":[";
  for (size_t i = 0; i < width; ++i) std::cout << (i == 0 ? "" : ",") << result[i];
  std::cout << ']';
  if (bits != 0) {
    const auto page = pager.page(1);
    if (!page.compressed) return false;
    const size_t value_bytes = 4 + width * bits / 8;
    const size_t key_bytes = value_bytes + 4 + width / 8;
    const size_t stride = key_bytes + value_bytes;
    if (centered) {
      if (page.payload_bytes != page.tokens * stride + width * sizeof(uint16_t)) return false;
      std::cout << ",\"mean\":";
      emit_hex({page.bytes.get() + page.tokens * stride, width * sizeof(uint16_t)});
    }
    std::cout << ",\"key\":";
    emit_hex({page.bytes.get() + (7 - PagedKvCache::sink_tokens) * stride, key_bytes});
    std::cout << ",\"value\":";
    emit_hex({page.bytes.get() + (9 - PagedKvCache::sink_tokens) * stride + key_bytes, value_bytes});
  }
  std::cout << '}';
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device || !device.hasUnifiedMemory) return 77;
    if (!checks_private_scratch(device)) {
      std::fputs("Metal shared scratch lost committed KV rows\n", stderr);
      return 1;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--scratch-fixture") return 0;
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (argc == 2 && (std::string_view(argv[1]) == "--attention-fixture" || std::string_view(argv[1]) == "--centered-fixture" ||
                      std::string_view(argv[1]) == "--orthogonal-fixture")) {
      const bool orthogonal = std::string_view(argv[1]) == "--orthogonal-fixture";
      const bool centered = orthogonal || std::string_view(argv[1]) == "--centered-fixture";
      std::cout << '[';
      if (!emit_attention(device, queue, 64, 0)) return 1;
      for (size_t width : {64, 128, 256, 512}) {
        for (int bits : {2, 3, 4}) {
          if (bits == 4 && !centered) continue;  // Four bits exercises the generic split kernel.
          std::cout << ',';
          if (!emit_attention(device, queue, width, bits, centered, orthogonal)) return 1;
        }
      }
      std::cout << "]\n";
      return 0;
    }
    const auto pages = make_fixture();
    if (!checks_channel_rounding(device, queue)) {
      std::fputs("incorrect Metal channel code at the stochastic rounding threshold\n", stderr);
      return 1;
    }
    if (pages[0].compressed || !pages[1].compressed || pages[2].compressed) return 1;
    for (const auto& page : pages) {
      if (!check_page(device, queue, page)) {
        std::fputs("Metal failed to map and read back an aligned KV page\n", stderr);
        return 1;
      }
    }
    if (!packs_zero_and_layer_aliases(device, queue)) {
      std::fputs("Metal paged KV failed the zero and layer alias fixture\n", stderr);
      return 1;
    }
    if (!checks_page_graduation(device, queue)) {
      std::fputs("Metal KV page table disagreed with CPU across a tier transition\n", stderr);
      return 1;
    }
    for (int bits : {2, 3}) {
      for (size_t width : {64, 128, 256, 512}) {
        if (!checks_sparse_value_corrections(device, queue, bits, width, 2) ||
            (width <= 256 && !checks_sparse_value_corrections(device, queue, bits, width, 4))) {
          std::fprintf(stderr, "Metal sparse value correction or attention differs from CPU at width %zu, %d bits\n", width, bits);
          return 1;
        }
      }
      for (bool corrected : {false, true}) {
        if (!checks_page_graduation(device, queue, bits, true, corrected)) {
          std::fprintf(stderr, "Metal channel-word page transition failed at %d bits, corrected=%d\n", bits, corrected);
          return 1;
        }
      }
      if (!checks_long_split_mask(device, queue, bits, false) ||
          (device.argumentBuffersSupport == MTLArgumentBuffersTier2 && !checks_long_split_mask(device, queue, bits, true))) {
        std::fprintf(stderr, "Metal paged KV failed the split/window/sink fixture at %d scalar bits\n", bits);
        return 1;
      }
    }
    std::puts("Metal shared-buffer readback passed for the FP16 sink, packed block and FP16 tail");
  }
}
