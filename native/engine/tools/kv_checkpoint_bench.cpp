// Offline, restartable text prefill with the corrected packed KV layout.
#include <CommonCrypto/CommonDigest.h>
#include <mach-o/dyld.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <climits>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

#include "common.h"
#include "json.h"
#include "kv_spill.h"
#include "model.h"
#include "paged_memory_report.h"

using namespace lokahi;
namespace fs = std::filesystem;

namespace {

int positive_int(std::string_view text) {
  int value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  LK_CHECK(error == std::errc{} && end == text.data() + text.size() && value > 0, "expected a positive integer");
  return value;
}

std::string file_digest(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  LK_CHECK(input.is_open(), "cannot open checkpoint identity input: " + path.filename().string());
  CC_SHA256_CTX ctx;
  CC_SHA256_Init(&ctx);
  std::array<char, 65536> bytes;
  while (input.read(bytes.data(), bytes.size()) || input.gcount()) {
    CC_SHA256_Update(&ctx, bytes.data(), static_cast<CC_LONG>(input.gcount()));
  }
  LK_CHECK(input.eof() && !input.bad(), "cannot hash checkpoint identity input");
  unsigned char result[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256_Final(result, &ctx);
  constexpr char hex[] = "0123456789abcdef";
  std::string text;
  for (auto b : result) { text += hex[b >> 4]; text += hex[b & 15]; }
  return text;
}

std::string host_value(const char* key) {
  size_t size = 0;
  LK_CHECK(sysctlbyname(key, nullptr, &size, nullptr, 0) == 0 && size, "unavailable checkpoint host identity");
  std::string data(size, '\0');
  LK_CHECK(sysctlbyname(key, data.data(), &size, nullptr, 0) == 0, "cannot read checkpoint host identity");
  return data;
}

std::string identity(const fs::path& directory, const LoadOptions& opts, const Model& model) {
  uint32_t size = 0;
  _NSGetExecutablePath(nullptr, &size);
  std::vector<char> exe(size);
  LK_CHECK(size && _NSGetExecutablePath(exe.data(), &size) == 0, "cannot locate checkpoint worker");
  std::ostringstream fields;
  auto add = [&](const std::string& value) { fields << value.size() << ':' << value; };
  add("lokahi-sealed-text-v2");
  add(file_digest(exe.data()));
  add(host_value("kern.osversion"));
  add(host_value("machdep.cpu.brand_string"));
  add(opts.backend);
  add(std::to_string(opts.cpu_threads));
  add(model.device());
  add(opts.kv_cache);
  add(std::to_string(opts.max_context));
  std::vector<fs::path> assets{directory / "config.json"};
  for (const auto& entry : fs::directory_iterator(directory)) {
    const auto name = entry.path().filename().string();
    if (entry.path().extension() == ".safetensors" || name.ends_with(".safetensors.index.json") ||
        name == "generation_config.json" || name == "tokenizer.json" || name == "tokenizer_config.json")
      assets.push_back(entry.path());
  }
  std::sort(assets.begin(), assets.end());
  LK_CHECK(assets.size() > 1, "expected local safetensors checkpoint");
  for (const auto& asset : assets) {
    add(asset.filename().string());
    add(file_digest(asset));
  }
  const auto encoded = fields.str();
  return KvSpillStore::content_digest(std::as_bytes(std::span(encoded)));
}

std::string prefix_digest(std::span<const int32_t> tokens) {
  return KvSpillStore::content_digest(std::as_bytes(tokens));
}

std::string save(const Model& model, const KvSpillStore& store, const std::string& binding,
                 std::span<const int32_t> prefix) {
  const auto snapshot = model.sealed_text_prefix();
  std::vector<std::span<const std::byte>> payloads;
  std::ostringstream manifest;
  manifest << "{\"version\":2,\"identity\":\"" << binding << "\",\"tokens\":" << prefix.size()
           << ",\"prefix\":\"" << prefix_digest(prefix) << "\",\"pages\":[";
  for (const auto& page : snapshot.pages) {
    if (!payloads.empty()) manifest << ',';
    payloads.emplace_back(page.bytes.get(), page.payload_bytes);
    manifest << '"' << KvSpillStore::content_digest(payloads.back()) << '"';
  }
  manifest << "],\"recurrent\":[";
  for (size_t i = 0; i < snapshot.recurrent.size(); ++i) {
    if (i) manifest << ',';
    payloads.push_back(snapshot.recurrent[i]);
    manifest << '"' << KvSpillStore::content_digest(payloads.back()) << '"';
  }
  manifest << "]}";
  const std::string descriptor = manifest.str();
  payloads.push_back(std::as_bytes(std::span(descriptor)));
  // Budget all missing pages and the descriptor together. The descriptor
  // is published last and its digest is the only external resume handle.
  return store.write_pages(payloads).back();
}

size_t restore(Model& model, const KvSpillStore& store, const std::string& handle,
               const std::string& binding, std::span<const int32_t> tokens, int end) {
  const auto data = store.read_bounded(handle, 1024 * 1024);
  const Json doc = Json::parse({reinterpret_cast<const char*>(data.data()), data.size()});
  LK_CHECK(doc.at("version").as_int() == 2 && doc.at("identity").as_string() == binding, "checkpoint execution identity mismatch");
  const int64_t start = doc.at("tokens").as_int();
  LK_CHECK(start > 0 && start < end && static_cast<size_t>(start) < tokens.size(), "checkpoint must precede requested end");
  LK_CHECK(doc.at("prefix").as_string() == prefix_digest(tokens.first(start)), "checkpoint prompt prefix mismatch");
  std::vector<std::string> pages, recurrent;
  for (const auto& digest : doc.at("pages").as_array()) pages.push_back(digest.as_string());
  for (const auto& digest : doc.at("recurrent").as_array()) recurrent.push_back(digest.as_string());
  model.load_text_prefix(start, pages, recurrent, store);
  return static_cast<size_t>(start);
}

void run(int argc, char** argv) {
  LK_CHECK(argc == 10 || argc == 11, "usage: lokahi_kv_checkpoint_bench MODEL PRIVATE_SSD_DIR TOKEN_FILE cpu|metal tq2_5|tq3_5 save|finish END PARENT_DIGEST|- LOGITS_FILE|- [CPU_THREADS]");
  const fs::path directory(argv[1]);
  KvSpillStore store(argv[2]);
  std::ifstream input(argv[3]);
  std::vector<int32_t> ids;
  int32_t token;
  while (input >> token) {
    LK_CHECK(ids.size() < 131072, "checkpoint benchmark accepts at most 131072 prompt tokens");
    ids.push_back(token);
  }
  LK_CHECK(input.eof() && !ids.empty(), "invalid prompt ID file");
  const std::string action = argv[6], parent = argv[8];
  const int end = positive_int(argv[7]);
  LK_CHECK(static_cast<size_t>(end) <= ids.size(), "end exceeds prompt length");
  LoadOptions opts;
  opts.backend = argv[4];
  opts.kv_cache = argv[5];
  LK_CHECK((opts.backend == "cpu" || opts.backend == "metal") && (opts.kv_cache == "tq2_5" || opts.kv_cache == "tq3_5"),
           "expected CPU or Metal with corrected packed KV");
  opts.max_context = static_cast<int>(ids.size()) + 16;
  opts.prefill_chunk = 512;
  opts.cpu_threads = argc == 11 ? static_cast<unsigned>(positive_int(argv[10])) : 1;
  LK_CHECK(argc == 10 || (opts.backend == "cpu" && opts.cpu_threads <= 256), "CPU thread count must be 1 to 256 on CPU");
  opts.kv_fp16_tail = 128;
  opts.kv_page_layout = "channel-keys-corrected-values";
  opts.tuning.prefill_passes_per_buffer = 1;
  // At 196 tokens the first page graduates and each subsequent 64-token
  // boundary is also a natural prefill pass boundary for these options.
  LK_CHECK((action == "finish" && static_cast<size_t>(end) == ids.size()) ||
               (action == "save" && end >= 196 && (end - 196) % 64 == 0 && static_cast<size_t>(end) < ids.size()),
           "save at 196 + 64*n tokens before the prompt end, or finish at full length");
  auto model = load_model(directory.string(), opts);
  const std::string_view architecture = model->architecture();
  const bool hybrid_cpu = opts.backend == "cpu" && (architecture == "qwen3_5" || architecture == "qwen3_5_moe" ||
                                                      architecture == "qwen3_next");
  LK_CHECK(hybrid_cpu || architecture == "qwen3" || architecture == "llama" ||
               architecture == "gemma3" || architecture == "gemma3_text",
           "checkpoint benchmark requires a supported text model and backend");
  for (int32_t id : ids) LK_CHECK(id >= 0 && id < model->vocab_size(), "prompt token outside model vocabulary");
  const std::string binding = identity(directory, opts, *model);
  const size_t start = parent == "-" ? 0 : restore(*model, store, parent, binding, ids, end);
  const std::vector<int32_t> suffix(ids.begin() + start, ids.begin() + end);
  const auto begin = now_seconds();
  std::ostringstream result;
  result << "{\"start\":" << start << ",\"end\":" << end << ",\"identity\":\"" << binding
         << "\",\"prompt_ids_sha256\":\"" << prefix_digest(ids) << '"';
  if (action == "save") {
    LK_CHECK(std::string_view(argv[9]) == "-", "save takes no logits output path");
    model->prefill(suffix.data(), static_cast<int>(suffix.size()));
    LK_CHECK(model->position() == end, "checkpoint prefill position mismatch");
    result << ",\"checkpoint\":\"" << save(*model, store, binding, std::span(ids).first(end)) << '"';
  } else {
    std::vector<float> logits;
    const auto generated = model->generate(suffix, 16, {}, true, nullptr, {}, &logits);
    LK_CHECK(!generated.empty() && logits.size() == static_cast<size_t>(model->vocab_size()), "incomplete checkpoint output");
    if (std::string_view(argv[9]) != "-") {
      std::ofstream output(argv[9], std::ios::binary);
      output.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
      output.close();
      LK_CHECK(output, "cannot write first-token logits");
    }
    result << ",\"first_logits_sha256\":\"" << KvSpillStore::content_digest(std::as_bytes(std::span(logits)))
           << "\",\"tokens\":[";
    for (size_t i = 0; i < generated.size(); ++i) result << (i ? "," : "") << generated[i];
    result << ']';
    result << paged_memory_field(*model);
  }
  result << ",\"segment_seconds\":" << now_seconds() - begin << "}";
  std::cout << result.str() << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  try {
    run(argc, argv);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
