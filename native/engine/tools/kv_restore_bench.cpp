// One fresh-process arm of the two-request, internal-SSD restore experiment.
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "common.h"
#include "kv_spill.h"
#include "model.h"

using namespace lokahi;

namespace {

using Clock = std::chrono::steady_clock;
constexpr int peer_steps = 4;

double seconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double>(end - begin).count();
}

int32_t record(const float* logits, int vocab, std::vector<float>& output) {
  output.insert(output.end(), logits, logits + vocab);
  return static_cast<int32_t>(std::max_element(logits, logits + vocab) - logits);
}

void run(const std::string& model_path, const std::filesystem::path& store_dir,
         const std::filesystem::path& prompt_path, const std::string& arm, const std::filesystem::path& out,
         int arrival_after) {
  LK_CHECK(arm == "resident" || arm == "sync" || arm == "prefetch", "expected resident, sync or prefetch");
  std::ifstream input(prompt_path);
  std::vector<int32_t> prompt;
  int32_t token;
  while (input >> token) prompt.push_back(token);
  LK_CHECK(input.eof() && prompt.size() >= 132 && prompt.size() <= 32768, "expected 132 to 32768 prompt IDs");
  LoadOptions options;
  options.backend = "metal";
  options.max_sequences = 2;
  options.max_context = static_cast<int>(prompt.size()) + 8;
  options.kv_cache = "tq2_5";
  options.kv_fp16_tail = 32;
  options.kv_page_layout = "channel-keys-corrected-values";
  options.kv_page_budget_bytes = 192 * 1024 * 1024;
  options.prefill_f32_inputs = true;
  auto model = load_model(model_path, options);
  const int vocab = model->vocab_size();
  LK_CHECK(std::all_of(prompt.begin(), prompt.end(), [vocab](auto id) { return id >= 0 && id < vocab; }),
           "prompt ID outside vocabulary");
  auto store = std::make_shared<KvSpillStore>(store_dir);
  std::vector<float> output;
  std::vector<int32_t> peer(prompt.rbegin(), prompt.rbegin() + 32);
  model->select_sequence(1);
  int32_t peer_token = record(model->prefill(peer.data(), static_cast<int>(peer.size())), vocab, output);
  model->select_sequence(0);
  const int32_t returning = record(model->prefill(prompt.data(), static_cast<int>(prompt.size())), vocab, output);
  const size_t before = model->paged_kv_memory().value().cache_live_page_bytes;
  size_t pages = 0;
  if (arm != "resident") {
    pages = model->spill_cold_prefix(store);
    LK_CHECK(pages > 0, "prompt did not park a packed page");
  }
  const auto parked = model->paged_kv_memory().value();
  const size_t reads_before = store->bytes_read();
  double wait_seconds = 0;
  // An arrival occurs at a peer decode boundary. Both lanes have the same
  // token history and generate the same number of outputs in each schedule.
  auto serve_peer = [&](int steps) {
    if (!steps) return 0.0;
    model->select_sequence(1);
    const auto start = Clock::now();
    for (int i = 0; i < steps; ++i)
      peer_token = record(model->decode(peer_token), vocab, output);
    return seconds(start, Clock::now());
  };
  const double earlier_peer_seconds = serve_peer(arrival_after);
  const auto arrival = Clock::now();
  if (arrival_after) model->select_sequence(0);
  const auto submit_start = Clock::now();
  if (arm == "prefetch")
    LK_CHECK(model->try_prefetch_spilled_prefix(), "background reader refused the prefix");
  const double submit_seconds = arm == "prefetch" ? seconds(submit_start, Clock::now()) : 0;
  const double remaining_peer_seconds = serve_peer(peer_steps - arrival_after);
  if (arrival_after < peer_steps) model->select_sequence(0);
  if (arm != "resident") {
    const auto start = Clock::now();
    model->restore_spilled_prefix();
    wait_seconds = seconds(start, Clock::now());
  }
  const int32_t first_token = record(model->decode(returning), vocab, output);
  const auto first = Clock::now();
  const size_t bytes = store->bytes_read() - reads_before;
  LK_CHECK(bytes == parked.spilled_payload_bytes, "restore read count differs from parked payload");
  const auto final = model->paged_kv_memory().value();
  LK_CHECK(final.spilled_payload_bytes == 0, "restore left pages on disk");
  struct rusage usage {};
  LK_CHECK(getrusage(RUSAGE_SELF, &usage) == 0, "cannot read process peak RSS");
  std::ofstream result(out, std::ios::binary);
  result.write(reinterpret_cast<const char*>(output.data()), static_cast<std::streamsize>(output.size() * sizeof(float)));
  result.close();
  LK_CHECK(result, "cannot save logits");
  std::cout << std::setprecision(12)
            << "{\"arm\":\"" << arm << "\",\"vocab\":" << vocab << ",\"tokens\":" << prompt.size()
            << ",\"pages\":" << pages << ",\"bytes_read\":" << bytes << ",\"first_token\":" << first_token
            << ",\"page_bytes_before\":" << before << ",\"page_bytes_parked\":" << parked.cache_live_page_bytes
            << ",\"page_budget_bytes\":" << *options.kv_page_budget_bytes
            << ",\"peak_page_bytes\":" << final.cache_peak_page_bytes << ",\"peak_rss_bytes\":" << usage.ru_maxrss
            << ",\"peer_steps\":" << peer_steps << ",\"arrival_after_peer_steps\":" << arrival_after
            << ",\"peer_seconds\":" << earlier_peer_seconds + remaining_peer_seconds
            << ",\"peer_after_arrival_seconds\":" << remaining_peer_seconds << ",\"submit_seconds\":" << submit_seconds
            << ",\"restore_wait_seconds\":" << wait_seconds << ",\"ttft_seconds\":" << seconds(arrival, first) << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    LK_CHECK(argc == 6 || argc == 7,
             "usage: kv_restore_bench MODEL PRIVATE_SSD_DIR TOKEN_FILE resident|sync|prefetch LOGITS_FILE [ARRIVAL_AFTER_PEER_STEPS]");
    int arrival_after = 0;
    if (argc == 7) {
      const std::string value(argv[6]);
      LK_CHECK(value.size() == 1 && value[0] >= '0' && value[0] <= '0' + peer_steps,
               "arrival must follow 0 to 4 peer steps");
      arrival_after = value[0] - '0';
    }
    run(argv[1], argv[2], argv[3], argv[4], argv[5], arrival_after);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
