// Replay a single transformer layer's projected FP16 KV rows through the CPU pager.
#include <array>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

#include "common.h"
#include "json.h"
#include "kv_paged.h"
#include "kv_spill.h"

namespace {
using namespace lokahi;
namespace fs = std::filesystem;
constexpr size_t width = 128, queries_per_head = 4;

size_t number(std::string_view text, size_t limit) {
  size_t value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  LK_CHECK(error == std::errc{} && end == text.data() + text.size() && value && value <= limit,
           "invalid positive replay dimension");
  return value;
}

void run(int argc, char** argv) {
  LK_CHECK(argc == 11, "usage: lokahi_kv_checkpoint_attention ROWS_F16 IDS QUERIES_F32 BITS CUT KV_HEADS STORE save|direct|resume PARENT_OR_DASH OUTPUT_OR_DASH");
  const size_t bits = number(argv[4], 3), cut = number(argv[5], 131072), heads = number(argv[6], 64);
  const std::string_view action = argv[8], parent = argv[9];
  LK_CHECK(bits >= 2 && cut >= 196 && (cut - 4) % 64 == 0, "expected corrected packed mode and a sealed prefix");
  LK_CHECK(action == "save" || action == "direct" || action == "resume", "invalid replay action");
  LK_CHECK((action == "resume") == (parent != "-") && (action == "save") == (std::string_view(argv[10]) == "-"),
           "invalid replay handle or output");
  std::ifstream input(argv[2]);
  std::vector<int32_t> ids;
  int32_t token;
  while (input >> token) {
    LK_CHECK(token >= 0 && ids.size() < 131072, "invalid replay token or context");
    ids.push_back(token);
  }
  const size_t n = ids.size(), stride = heads * 2 * width;
  LK_CHECK(input.eof() && cut < n && fs::file_size(argv[1]) == n * stride * sizeof(uint16_t) &&
               fs::file_size(argv[3]) == heads * queries_per_head * width * sizeof(float), "misaligned replay inputs");
  std::ifstream rows(argv[1], std::ios::binary), queries(argv[3], std::ios::binary);
  const std::array layers{PagedKvLayer{heads, width}};
  PagedKvCache cache(layers, {.max_context = n, .fp16_tail = 128, .max_staged = 64, .scalar_bits = static_cast<int>(bits),
                              .center_keys = true, .channel_keys = true, .correct_page_values = true});
  KvSpillStore store(argv[7]);
  auto sequence = cache.lookup({});
  const auto prefix = KvSpillStore::content_digest(std::as_bytes(std::span(ids).first(cut)));
  size_t start = 0;
  if (action == "resume") {
    const auto bytes = store.read_bounded(parent, 1024 * 1024);
    const Json manifest = Json::parse({reinterpret_cast<const char*>(bytes.data()), bytes.size()});
    LK_CHECK(manifest.at("version").as_int() == 1 && manifest.at("bits").as_int() == static_cast<int64_t>(bits) &&
                 manifest.at("heads").as_int() == static_cast<int64_t>(heads) && manifest.at("prefix").as_string() == prefix,
             "first-layer checkpoint identity mismatch");
    std::vector<std::string> pages;
    for (const auto& digest : manifest.at("pages").as_array()) pages.push_back(digest.as_string());
    sequence = cache.load_sealed_pages(cut, pages, store);
    start = cut;
  }
  rows.seekg(static_cast<std::streamoff>(start * stride * sizeof(uint16_t)));
  std::vector<uint16_t> block(64 * stride);
  const size_t end = action == "save" ? cut : n;
  for (size_t pos = start; pos < end;) {
    size_t count = std::min<size_t>(64, end - pos);
    rows.read(reinterpret_cast<char*>(block.data()), count * stride * sizeof(uint16_t));
    LK_CHECK(rows, "short KV input");
    sequence.append(std::span(ids).subspan(pos, count), std::span(block).first(count * stride));
    pos += count;
  }
  std::string handle;
  if (action == "save") {
    const auto pages = sequence.sealed_text_pages();
    std::vector<std::span<const std::byte>> payloads;
    std::ostringstream descriptor;
    descriptor << "{\"version\":1,\"bits\":" << bits << ",\"heads\":" << heads << ",\"prefix\":\"" << prefix
               << "\",\"pages\":[";
    for (const auto& view : pages) {
      if (!payloads.empty()) descriptor << ',';
      payloads.emplace_back(view.bytes.get(), view.payload_bytes);
      descriptor << '"' << KvSpillStore::content_digest(payloads.back()) << '"';
    }
    descriptor << "]}";
    const auto text = descriptor.str();
    payloads.push_back(std::as_bytes(std::span(text)));
    handle = store.write_pages(payloads).back();
  } else {
    std::ofstream output(argv[10], std::ios::binary);
    std::array<float, width> query;
    for (size_t h = 0; h < heads; ++h) {
      for (size_t g = 0; g < queries_per_head; ++g) {
        queries.read(reinterpret_cast<char*>(query.data()), sizeof(query));
        LK_CHECK(queries, "short final query");
        const auto values = sequence.attend(0, h, query, 0, n);
        output.write(reinterpret_cast<const char*>(values.data()), width * sizeof(float));
      }
    }
    output.close();
    LK_CHECK(output, "cannot write attention output");
  }
  std::cout << "{\"checkpoint\":\"" << handle << "\",\"tokens\":" << sequence.committed()
            << ",\"packed_pages\":" << sequence.quantized_pages() << ",\"store_read_bytes\":" << store.bytes_read() << "}\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
