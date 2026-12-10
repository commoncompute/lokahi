#pragma once

#include <array>
#include <cstdint>

#include "half.h"
#include "kv_paged.h"

namespace lokahi::test {

struct ChannelRoundingCase {
  int scalar_bits;
  uint64_t seed;
  int maximum;
  unsigned expected;

  PagedKvOptions options() const {
    return {.fp16_tail = 32, .max_staged = 101, .scalar_bits = scalar_bits, .seed = seed,
            .center_keys = true, .channel_keys = true};
  }

  // Token five is the second row of the cold page. Its first key coordinate
  // lies between adjacent codes. All other coordinates and all values are zero.
  uint16_t first_key(int token) const {
    if (token == 5) return f32_to_f16(1);
    return token == 6 ? f32_to_f16(static_cast<float>(maximum)) : 0;
  }

  bool matches(const KvPageView& page) const {
    const size_t key_bytes = 64 * (scalar_bits + 1) / 8;
    const size_t value_bytes = 4 + 64 * scalar_bits / 8;
    const unsigned mask = (1u << (scalar_bits + 1)) - 1;
    return page.compressed && (std::to_integer<unsigned>(page.bytes[key_bytes + value_bytes]) & mask) == expected;
  }
};

inline constexpr std::array channel_rounding_cases = {
    ChannelRoundingCase{2, 0x97461671e87040acULL, 3, 2}, ChannelRoundingCase{3, 0x3b6a293723d25defULL, 7, 3}};

}  // namespace lokahi::test
