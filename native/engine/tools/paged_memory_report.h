#pragma once

#include <sstream>
#include <string>

#include "model.h"

namespace lokahi {

inline std::string paged_dispatch_field(const Model& model) {
  const auto [single, multi] = model.paged_matrix_dispatches();
  std::ostringstream out;
  if (single || multi)
    out << R"(,"paged_matrix_dispatches":{"single_row":)" << single << R"(,"multi_row":)" << multi << "}";
  if (const size_t flash = model.paged_flash_dispatches()) out << R"(,"paged_flash_dispatches":)" << flash;
  if (const size_t words = model.paged_channel_word_dispatches()) out << R"(,"paged_channel_word_dispatches":)" << words;
  if (const size_t pairs = model.paged_paired_head_dispatches()) out << R"(,"paged_paired_head_dispatches":)" << pairs;
  return out.str();
}

inline std::string paged_memory_field(const Model& model) {
  const auto memory = model.paged_kv_memory();
  if (!memory) return {};
  std::ostringstream out;
  out << paged_dispatch_field(model);
  if (memory->layer_major) out << R"(,"paged_layer_major":true)";
  if (memory->channel_keys) {
    out << R"(,"experimental_channel_keys":true,"kv_page_layout":")"
        << (memory->correct_page_values ? "channel-keys-corrected-values" : "channel-keys") << '"';
  }
  if (memory->orthogonal_sketch) out << R"(,"kv_orthogonal_sketch":true)";
  const size_t pages = model.last_prefill_packed_pages();
  const size_t begin = pages ? PagedKvCache::sink_tokens : 0;
  out << R"(,"last_prefill_packed_token_range":[)" << begin << "," << begin + pages * PagedKvCache::page_tokens << "]";
  out << R"(,"paged_kv_memory":{"fp16_equivalent_bytes":)" << memory->fp16_equivalent_bytes
      << R"(,"quantized_kv_layers":)" << memory->quantized_kv_layers
      << R"(,"fp16_kv_layers":)" << memory->fp16_kv_layers
      << R"(,"resident_page_payload_bytes":)" << memory->resident_page_payload_bytes
      << R"(,"resident_page_allocation_bytes":)" << memory->resident_page_allocation_bytes
      << R"(,"mapped_fp16_page_bytes":)" << memory->mapped_fp16_page_bytes
      << R"(,"resident_code_bytes":)" << memory->resident_code_bytes
      << R"(,"resident_norm_bytes":)" << memory->resident_norm_bytes
      << R"(,"resident_key_center_bytes":)" << memory->resident_key_center_bytes
      << R"(,"resident_fp16_row_bytes":)" << memory->resident_fp16_row_bytes
      << R"(,"private_row_allocation_bytes":)" << memory->private_row_allocation_bytes
      << R"(,"cache_live_private_row_bytes":)" << memory->cache_live_private_row_bytes
      << R"(,"cache_peak_private_row_bytes":)" << memory->cache_peak_private_row_bytes
      << R"(,"spilled_payload_bytes":)" << memory->spilled_payload_bytes
      << R"(,"cache_live_page_bytes":)" << memory->cache_live_page_bytes
      << R"(,"cache_peak_page_bytes":)" << memory->cache_peak_page_bytes;
  if (memory->correct_page_values)
    out << R"(,"resident_value_correction_bytes":)" << memory->resident_value_correction_bytes;
  if (memory->checkpoint_recurrent_bytes)
    out << R"(,"checkpoint_recurrent_bytes":)" << memory->checkpoint_recurrent_bytes
        << R"(,"checkpoint_token_bytes":)" << memory->checkpoint_token_bytes
        << R"(,"checkpoint_private_row_bytes":)" << memory->checkpoint_private_row_bytes;
  out << "}";
  return out.str();
}

}  // namespace lokahi
