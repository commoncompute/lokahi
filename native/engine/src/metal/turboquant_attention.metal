#include <metal_stdlib>
using namespace metal;

#ifndef LOKAHI_PACKED_HEAD_WIDTH
#define LOKAHI_PACKED_HEAD_WIDTH 256
#endif

#ifndef LOKAHI_INSTANCE_ATTRS
#define LOKAHI_INSTANCE_ATTRS(name) [[host_name(name)]] [[kernel]]
#endif

// Keep the existing query and projection layout. A page stores all
// physical layers' K/V rows for a token, with K and V interleaved by head.
struct PageAttention {
  uint heads, kv_heads, width, query_pos;
  uint first_key, keys, row_stride, layer_offset;
  uint window, initialize, has_sinks;
  float scale, cap;
  uint mixed, value_alias, bits, key_bytes, head_bytes, has_last_key;
  ulong center_offset, value_correction_offset;
};

inline float2 paged_step(float s, thread float2& stats) {
  const float peak = max(stats.x, s);
  const float prior = stats.y == 0.0f ? 0.0f : precise::exp(stats.x - peak);
  const float weight = precise::exp(s - peak);
  stats = float2(peak, stats.y * prior + weight);
  return float2(prior, weight);
}

template <uint DPL = 0>
inline float accumulate_fp16(const device half* page, const device float* q, constant PageAttention& p,
                             uint head, uint lane, uint lo, uint hi, thread float2& stats,
                             thread float* sum, uint first_key, uint row_stride, uint layer_offset) {
  const uint count = DPL == 0 ? p.width / 32 : DPL;
  float rotated_scale = 1.0f;
  for (uint token = lo; token < hi; ++token) {
    const device half* k = page + (token - first_key) * size_t(row_stride) +
                           layer_offset + (p.value_alias != 0 ? 1 : 2) * head * p.width;
    const device half* value = k + (p.value_alias != 0 ? 0 : p.width);
    float dot = 0.0f;
    for (uint i = 0; i < count; ++i) {
      const uint d = DPL == 0 ? 32 * i + lane : DPL * lane + i;
      dot += q[d] * float(k[d]);
    }
    float s = simd_sum(dot) * p.scale;
    if (p.cap > 0.0f) s = precise::tanh(s / p.cap) * p.cap;
    const float2 step = paged_step(s, stats);
    for (uint i = 0; i < count; ++i) {
      const uint d = DPL == 0 ? 32 * i + lane : DPL * lane + i;
      sum[i] = sum[i] * step.x + step.y * float(value[d]);
    }
    rotated_scale *= step.x;
  }
  return rotated_scale;
}

kernel void paged_fp16_attention(
    const device float* query [[buffer(0)]], const device half* page [[buffer(1)]],
    device float* sums [[buffer(2)]], device float2* moments [[buffer(3)]],
    const device float* sinks [[buffer(4)]], constant PageAttention& p [[buffer(5)]],
    device float* rotated_sums [[buffer(6)]], const device int* last_key [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint item = group.y * p.heads + group.x;
  const uint pos = p.query_pos + group.y;
  const uint head = group.x / (p.heads / p.kv_heads);
  const uint count = p.width / 32;
  const device float* q = query + item * p.width;
  device float* accum = sums + item * p.width;
  device float* rotated = rotated_sums + item * p.width;
  float2 stats = p.initialize != 0
      ? (p.has_sinks != 0 ? float2(sinks[group.x], 1.0f) : float2(-INFINITY, 0.0f))
      : moments[item];
  float sum[16];
  for (uint i = 0; i < count; ++i) sum[i] = p.initialize != 0 ? 0.0f : accum[32 * i + lane];
  const uint lo = max(p.first_key, pos + 1 > p.window ? pos + 1 - p.window : 0u);
  const uint last = p.has_last_key != 0 ? uint(last_key[group.y]) : pos;
  const uint hi = min(p.first_key + p.keys, last + 1);
  const float rotated_scale = accumulate_fp16(page, q, p, head, lane, lo, hi, stats, sum,
                                              p.first_key, p.row_stride, p.layer_offset);
  for (uint i = 0; i < count; ++i) accum[32 * i + lane] = sum[i];
  if (p.mixed != 0) {
    for (uint i = 0; i < count; ++i) {
      const uint d = 32 * i + lane;
      rotated[d] = p.initialize != 0 ? 0.0f : rotated[d] * rotated_scale;
    }
  }
  if (lane == 0) moments[item] = stats;
}

kernel void paged_attention_finish(
    const device float* sums [[buffer(0)]], const device float2* moments [[buffer(1)]],
    device float* out [[buffer(2)]], constant uint& width [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]) {
  const uint row = at.y, d = at.x;
  if (d < width) out[row * width + d] = sums[row * width + d] / moments[row].y;
}

inline float paged_hadamard(float x, threadgroup float* scratch, uint d, uint width) {
  for (ushort stride = 1; stride < 32; stride *= 2) {
    const float other = simd_shuffle_xor(x, stride);
    x = (d & stride) != 0 ? other - x : x + other;
  }
  for (uint stride = 32; stride < width; stride *= 2) {
    scratch[d] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float other = scratch[d ^ stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    x = (d & stride) != 0 ? other - x : x + other;
  }
  return x * precise::rsqrt(float(width));
}

struct PagedQuery { uint width, bits; };

struct PackPage {
  uint width, bits, half_stride, half_offset;
  uint packed_stride, packed_offset, key_bytes, head_bytes, values_per_head, tokens;
  ulong center_offset, seed, first_token, value_correction_offset;
};

// Each coordinate has one writer. Serial dispatch makes the rounded FP16
// means visible to the following pack kernel before publishing the page.
kernel void paged_key_mean(const device half* input [[buffer(0)]], device uchar* output [[buffer(1)]],
                           constant PackPage& p [[buffer(3)]], uint head [[threadgroup_position_in_grid]],
                           uint d [[thread_position_in_threadgroup]]) {
  const size_t column = p.half_offset + head * p.values_per_head * p.width + d;
#ifdef LOKAHI_CHANNEL_KEYS
  half low = input[column], high = low;
  for (uint t = 1; t < p.tokens; ++t) {
    const half v = input[t * size_t(p.half_stride) + column];
    low = min(low, v); high = max(high, v);
  }
  device half* bounds = reinterpret_cast<device half*>(output + p.center_offset) + 2 * head * p.width;
  bounds[d] = low; bounds[p.width + d] = high;
#else
  float sum = 0;
  for (uint t = 0; t < p.tokens; ++t) sum += float(input[t * size_t(p.half_stride) + column]);
  reinterpret_cast<device half*>(output + p.center_offset)[head * p.width + d] = half(sum / float(p.tokens));
#endif
}

inline float pack_norm(float x, threadgroup float* sums, uint d, uint width) {
  const float lane_sum = simd_sum(x * x);
  if (d % 32 == 0) sums[d / 32] = lane_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint g = 0; g < width / 32; ++g) total += sums[g];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return precise::sqrt(total);
}

inline void store_scale(device uchar* out, float scale) {
  const uint word = as_type<uint>(scale);
  for (uint i = 0; i < 4; ++i) out[i] = uchar(word >> (8 * i));
}

#ifdef LOKAHI_CHANNEL_KEYS
// FP16 inputs and endpoints are integers in units of the smallest FP16
// subnormal. Compare the 53-bit random fraction to the exact remainder.
inline long channel_units(ushort word) {
  const uint exponent = (word >> 10) & 31u;
  const long fraction = word & 1023u;
  const long magnitude = exponent ? (1024l + fraction) << (exponent - 1) : fraction;
  return word & 0x8000u ? -magnitude : magnitude;
}

inline bool channel_round_up(ulong random53, ulong range, ulong remainder) {
  // random53 * range < remainder * 2^53. Both factors fit in 53 bits.
  const ulong al = uint(random53), ah = random53 >> 32;
  const ulong bl = uint(range), bh = range >> 32;
  const ulong carry = (al * bl) >> 32;
  const ulong middle = ah * bl + al * bh + carry;
  const ulong high = ah * bh + (middle >> 32);
  const ulong target_high = remainder >> 11;
  return high < target_high || (high == target_high && random53 * range < (remainder << 53));
}

struct WideProduct { ulong low, high; };

inline WideProduct wide_multiply(ulong a, ulong b) {
  const ulong al = uint(a), ah = a >> 32, bl = uint(b), bh = b >> 32;
  const ulong p00 = al * bl, p01 = al * bh, p10 = ah * bl;
  const ulong middle = (p00 >> 32) + uint(p01) + uint(p10);
  return { (middle << 32) | uint(p00), ah * bh + (p01 >> 32) + (p10 >> 32) + (middle >> 32) };
}

// Compare |sum|^2 * 2^60 to sum_squares * (width * cutoff^2 * 2^60).
// Finite FP16 data in units of 2^-24 and widths <= 512 fit in three limbs.
inline int compare_squared(ulong magnitude, WideProduct squares, ulong cutoff) {
  const WideProduct n = wide_multiply(magnitude, magnitude);
  const ulong nl = n.low << 60, nm = (n.high << 60) | (n.low >> 4), nh = n.high >> 4;
  const WideProduct a = wide_multiply(squares.low, cutoff), b = wide_multiply(squares.high, cutoff);
  const ulong dm = a.high + b.low, dh = b.high + ulong(dm < a.high);
  if (nh != dh) return nh > dh ? 1 : -1;
  if (nm != dm) return nm > dm ? 1 : -1;
  return nl == a.low ? 0 : (nl > a.low ? 1 : -1);
}

inline bool refined_value_cut(const device ushort* row, const device float* signs,
                              uint d, uint width, ulong cutoff, bool negative) {
  long sum = 0;
  WideProduct squares = {0, 0};
  for (uint i = 0; i < width; ++i) {
    const long x = channel_units(row[i]);
    const bool reverse = (signs[i] < 0.0f) != bool(popcount(i & d) & 1u);
    sum += reverse ? -x : x;
    if (cutoff) {
      const ulong magnitude = ulong(x < 0 ? -x : x);
      const WideProduct sq = wide_multiply(magnitude, magnitude);
      const ulong prev = squares.low;
      squares.low += sq.low;
      squares.high += sq.high + ulong(squares.low < prev);
    }
  }
  if (!cutoff) return sum > 0;
  if (negative && sum >= 0) return true;
  if (!negative && sum <= 0) return false;
  const int cmp = compare_squared(ulong(sum < 0 ? -sum : sum), squares, cutoff);
  return negative ? cmp < 0 : cmp > 0;
}

inline ulong mix_channel_word(ulong x) {
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ul;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebul;
  return x ^ (x >> 31);
}
#endif

// One group packs one FP16 key or value. Each output byte has a single writer.
kernel void paged_turboquant_pack(
    const device half* input [[buffer(0)]], device uchar* output [[buffer(1)]],
    const device float* centers [[buffer(2)]], constant PackPage& p [[buffer(3)]],
    device atomic_int* invalid [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]], uint3 thread_pos [[thread_position_in_threadgroup]]) {
  const uint d = thread_pos.x;
  const bool key = group.z == 0;
  const device half* row = input + group.y * size_t(p.half_stride) + p.half_offset +
                           (group.x * p.values_per_head + (p.values_per_head == 1 ? 0 : group.z)) * p.width;
  device uchar* encoded = output + group.y * size_t(p.packed_stride) + p.packed_offset +
                          group.x * p.head_bytes + group.z * p.key_bytes;
  if (p.bits == 0) {  // Copy the FP16 encoding without converting it.
    reinterpret_cast<device ushort*>(encoded)[d] = reinterpret_cast<const device ushort*>(row)[d];
    return;
  }
  float original = float(row[d]);
#ifndef LOKAHI_CHANNEL_KEYS
  if (key && p.center_offset) {
    original -= float(reinterpret_cast<const device half*>(output + p.center_offset)[group.x * p.width + d]);
  }
#endif
  // Inspect the exponent directly so Metal fast math cannot elide this check.
  if ((as_type<uint>(original) & 0x7f800000u) == 0x7f800000u) {
    atomic_store_explicit(invalid, 1, memory_order_relaxed);
  }
  threadgroup float work[LOKAHI_PACKED_HEAD_WIDTH];
  threadgroup uint codes[LOKAHI_PACKED_HEAD_WIDTH];
#ifdef LOKAHI_CHANNEL_KEYS
  if (key) {
    const device half* bounds = reinterpret_cast<const device half*>(output + p.center_offset) + 2 * group.x * p.width;
    const long lo = channel_units(as_type<ushort>(bounds[d]));
    const long hi = channel_units(as_type<ushort>(bounds[p.width + d]));
    const uint bits = p.bits + 1, levels = (1u << bits) - 1;
    const ulong range = ulong(hi - lo);
    const ulong numerator = ulong(channel_units(as_type<ushort>(row[d])) - lo) * levels;
    const ulong base = range ? numerator / range : 0;
    const ulong stream = mix_channel_word(p.seed ^ mix_channel_word(ulong(group.x) + 0x517cc1b727220a95ul));
    const ulong word = mix_channel_word((p.first_token + group.y) * p.width + d + stream + 0x9e3779b97f4a7c15ul);
    codes[d] = uint(base) + uint(channel_round_up(word >> 11, range, numerator - base * range));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < p.width * bits / 8) {
      const uint first = d * 8 / bits;
      uint code = codes[first];
      for (uint c = first + 1; c < p.width && c * bits < (d + 1) * 8; ++c) code |= codes[c] << ((c-first)*bits);
      encoded[d] = uchar(code >> (d * 8 % bits));
    }
    return;
  }
#endif
  const uint count = 1u << p.bits;
  const device float* rotation = centers + count;
  const float scale = pack_norm(original, work, d, p.width);
  const float rotated = paged_hadamard(original * rotation[d], work, d, p.width);
  const float unit = scale == 0.0f ? 0.0f : rotated / scale;
  uint code = 0;
  for (uint c = 1; c < count; ++c) {
    const float cut = (centers[c - 1] + centers[c]) * 0.5f;
    bool above = unit > cut;
#ifdef LOKAHI_CHANNEL_KEYS
    // Most values are far from a boundary. Only recompute ambiguous decisions.
    if (scale != 0.0f && abs(unit - cut) <= 0x1p-18f) {
      const device ulong* cuts = reinterpret_cast<const device ulong*>(rotation + p.width);
      above = refined_value_cut(reinterpret_cast<const device ushort*>(row), rotation, d, p.width, cuts[c-1], cut < 0.0f);
    }
#endif
    code += above;
  }
  codes[d] = code;
  if (d == 0) store_scale(encoded, scale);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint scalar_bytes = p.width * p.bits / 8;
  if (d < scalar_bytes) {
    const uint first = d * 8 / p.bits;
    uint word = codes[first];
    for (uint c = first + 1; c < p.width && c * p.bits < (d + 1) * 8; ++c) {
      word |= codes[c] << ((c - first) * p.bits);
    }
    encoded[4 + d] = uchar(word >> (d * 8 % p.bits));
  }
  if (!key) return;

  const float reconstructed = paged_hadamard(centers[code] * scale, work, d, p.width) * rotation[d];
  const float residual = original - reconstructed;
  const float residual_scale = pack_norm(residual, work, d, p.width);
  if (d == 0) store_scale(encoded + 4 + scalar_bytes, residual_scale);
  work[d] = residual;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const device float* gaussian = rotation + p.width;
  float projection = 0.0f;
  for (uint i = 0; i < p.width; ++i) projection += work[i] * gaussian[i * p.width + d];
  codes[d] = projection >= 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (d < p.width / 8) {
    uint flags = 0;
    for (uint i = 0; i < 8; ++i) flags |= codes[d * 8 + i] << i;
    encoded[8 + scalar_bytes + d] = uchar(flags);
  }
}

kernel void paged_turboquant_query(
    const device float* query [[buffer(0)]], const device float* tables [[buffer(1)]],
    device float* prepared [[buffer(2)]], constant PagedQuery& p [[buffer(3)]],
    uint item [[threadgroup_position_in_grid]], uint d [[thread_position_in_threadgroup]]) {
  threadgroup float scratch[LOKAHI_PACKED_HEAD_WIDTH];
  const device float* q = query + item * p.width;
  const device float* signs = tables + (1u << p.bits);
  const device float* gaussian = signs + p.width;
  float projection = 0.0f;
  for (uint i = 0; i < p.width; ++i) projection += gaussian[i * p.width + d] * q[i];
  device float* output = prepared + item * 2 * p.width;
  output[d] = paged_hadamard(q[d] * signs[d], scratch, d, p.width);
  output[p.width + d] = projection;
}

inline float packed_scale(const device uchar* bytes) {
  return as_type<float>(uint(bytes[0]) | (uint(bytes[1]) << 8) | (uint(bytes[2]) << 16) | (uint(bytes[3]) << 24));
}

inline uint packed_code(const device uchar* codes, uint d, uint bits) {
  const uint bit = d * bits;
  uint word = codes[bit / 8];
  if (bit % 8 + bits > 8) word |= uint(codes[bit / 8 + 1]) << 8;
  return (word >> (bit % 8)) & ((1u << bits) - 1);
}

#ifdef LOKAHI_VALUE_CORRECTION
struct FloatPair { float high, low; };

inline FloatPair pair_sum(float a, float b) {
  const float sum = a+b, part = sum-a;
  return {sum, (a-(sum-part))+(b-part)};
}
inline FloatPair pair_add(FloatPair a, FloatPair b) {
  const FloatPair lead = pair_sum(a.high,b.high);
  return pair_sum(lead.high, (a.low+b.low)+lead.low);
}
inline FloatPair pair_neg(FloatPair a) { return {-a.high,-a.low}; }
inline FloatPair pair_mul(FloatPair a, FloatPair b) {
  const float product = a.high*b.high;
  const float residual = precise::fma(a.high,b.high,-product) + a.low*b.high + a.high*b.low;
  return pair_sum(product, residual);
}
inline FloatPair pair_scale(FloatPair a,float scale) {
  return {a.high*scale,a.low*scale};
}

// A low component can break a tie when the high component is an FP16 midpoint.
inline ushort round_page_half(FloatPair x) {
  if (x.high >= 65504.0f) return 0x7bffu;
  if (x.high <= -65504.0f) return 0xfbffu;
  const ushort base = as_type<ushort>(half(x.high));
  const float center = float(as_type<half>(base));
  if (x.low == 0.0f || x.high == center) return base;
  const bool above = x.high > center;
  const ushort next = ushort(int(base) + ((above != bool(base & 0x8000u)) ? 1 : -1));
  const float neighbor = float(as_type<half>(next));
  if (x.high == (center+neighbor)*0.5f && above == (x.low > 0.0f)) return next;
  return base;
}

// Linearity permits one inverse transform per head after summing all 64 code vectors.
kernel void paged_value_mean(
    const device half* input [[buffer(0)]], device uchar* packed [[buffer(1)]],
    const device float* centers [[buffer(2)]], constant PackPage& p [[buffer(3)]],
    uint head [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
  const device half* input_values = input + p.half_offset +
      (head * p.values_per_head + (p.values_per_head - 1)) * p.width;
  const device uchar* values = packed + p.packed_offset + head * p.head_bytes + p.key_bytes;
  const device float* signs = centers + (1u << p.bits);
  const uint count = 1u << p.bits;
  const device float* low = signs + p.width + 2*(count-1);
  const FloatPair inverse = {low[count],low[count+1]};
  FloatPair raw_sum = {0,0}, code_sum = {0,0};
  uint nonzero = 0;
  for (uint t = 0; t < p.tokens; ++t) {
    const device uchar* v = values + t * size_t(p.packed_stride);
    const float norm = packed_scale(v);
    if (norm == 0) continue;
    ++nonzero;
    raw_sum = pair_add(raw_sum,{float(input_values[t * size_t(p.half_stride) + d]),0});
    const uint code = packed_code(v+4,d,p.bits);
    code_sum = pair_add(code_sum,pair_mul({centers[code],low[code]}, {norm,0}));
  }
  threadgroup FloatPair scratch[LOKAHI_PACKED_HEAD_WIDTH];
  for (uint step = 1; step < p.width; step *= 2) {
    scratch[d] = code_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const FloatPair other = scratch[d ^ step];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    code_sum = pair_add(other, d & step ? pair_neg(code_sum) : code_sum);
  }
  const FloatPair reconstructed = pair_scale(pair_mul(code_sum,inverse),signs[d]);
  const FloatPair error = pair_add(raw_sum,pair_neg(reconstructed));
  const float divisor = float(max(nonzero, 1u));
  const float quotient = error.high / divisor;
  const float remainder = precise::fma(-quotient,divisor,error.high) + error.low;
  const FloatPair mean = pair_sum(quotient,remainder / divisor);
  device ushort* correction = reinterpret_cast<device ushort*>(packed + p.value_correction_offset) + head * p.width;
  correction[d] = round_page_half(mean);
}

// SIMD lanes own consecutive columns within each 32-coordinate block. Fold a
// pure packed split's unrotated page corrections into its existing rotated slot.
template <typename T>
inline void fold_value_correction(thread T* raw, thread T* rotated, const device float* signs,
                                  uint lane, uint width) {
  const uint blocks = width / 32;
  for (uint block = 0; block < blocks; ++block) {
    T x = raw[block] * signs[32 * block + lane];
    for (ushort step = 1; step < 32; step *= 2) {
      const T other = simd_shuffle_xor(x, step);
      x = (lane & step) ? other - x : x + other;
    }
    raw[block] = x;
  }
  for (uint step = 1; step < blocks; step *= 2) {
    for (uint first = 0; first < blocks; first += 2 * step) {
      for (uint j = 0; j < step; ++j) {
        const T a = raw[first+j], b = raw[first+j+step];
        raw[first+j] = a+b;
        raw[first+j+step] = a-b;
      }
    }
  }
  const float scale = precise::rsqrt(float(width));
  for (uint block = 0; block < blocks; ++block) rotated[block] += raw[block] * scale;
}
#endif

inline float page_key_bias(const device uchar* page, const device float* query, constant PageAttention& p,
                           uint head, uint lane) {
  if (!p.center_offset) return 0;
  const device half* mean = reinterpret_cast<const device half*>(page + p.center_offset) + head * p.width;
#ifdef LOKAHI_CHANNEL_KEYS
  mean += head * p.width;
#endif
  float dot = 0;
  for (uint d = lane; d < p.width; d += 32) dot += query[d] * float(mean[d]);
  return simd_sum(dot);
}

// A block of 32 codes occupies exactly Bits words. The first Bits lanes
// fetch them once, then broadcast the word containing each lane's code.
template <uint Bits>
inline uint channel_block_code(const device uchar* codes, uint block, uint lane) {
  static_assert(Bits >= 2 && Bits <= 4, "unsupported channel code width");
  const device uint* words = reinterpret_cast<const device uint*>(codes) + block * Bits;
  const uint local = lane < Bits ? words[lane] : 0u;
  const uint bit = lane * Bits;
  const ushort index = ushort(bit / 32);
  const uint shift = bit % 32;
  uint code = simd_shuffle(local, index) >> shift;
  if (Bits == 3) {
    // Lanes 10 and 21 straddle a word. Keep the shuffle converged and
    // select a valid source even when the last code ends at the page edge.
    const uint next = simd_shuffle(local, ushort(min(uint(index) + 1, Bits - 1)));
    if (shift + Bits > 32) code |= next << ((32 - shift) & 31);
  }
  return code & ((1u << Bits) - 1);
}

template <uint Bits>
inline uint read_split_code(const device uchar* codes, uint block, uint lane, uint) {
  return channel_block_code<Bits>(codes, block, lane);
}
template <>
inline uint read_split_code<0>(const device uchar* codes, uint block, uint lane, uint runtime_bits) {
  return packed_code(codes, 32 * block + lane, runtime_bits);
}

template <uint WordBits = 0>
inline float accumulate_packed(const device uchar* page, const device float* q, const device float* centers,
                               constant PageAttention& p, uint head, uint lane, uint lo, uint hi,
                               thread float2& stats, thread float* sum, uint first_key, uint row_stride,
                               uint layer_offset, float bias, thread float& page_mass) {
  const uint count = p.width / 32;
#ifdef LOKAHI_CHANNEL_KEYS
  const uint key_bits = p.bits + 1;
  const float top = float((1u << key_bits) - 1);
  const device half* low = reinterpret_cast<const device half*>(page + p.center_offset) + 2 * head * p.width;
  float scaled_q[LOKAHI_PACKED_HEAD_WIDTH / 32];
  for (uint i = 0; i < count; ++i) {
    const uint d = 32 * i + lane;
    scaled_q[i] = q[d] * ((float(low[p.width + d]) - float(low[d])) / top);
  }
#else
  const uint value_bytes = 4 + p.width * p.bits / 8;
  const device float* projected = q + p.width;
  const float center = centers[lane & ((1u << p.bits) - 1u)];
#endif
  float raw_scale = 1.0f;
  for (uint token = lo; token < hi; ++token) {
    const device uchar* k = page + (token - first_key) * size_t(row_stride) +
                            layer_offset + head * p.head_bytes;
    const device uchar* v = k + (p.head_bytes == p.key_bytes ? 0 : p.key_bytes);
#ifdef LOKAHI_CHANNEL_KEYS
    float dot = 0;
    for (uint i = 0; i < count; ++i) {
      const uint code = read_split_code<(WordBits ? WordBits + 1 : 0)>(k, i, lane, key_bits);
      dot += scaled_q[i] * float(code);
    }
    float s = (simd_sum(dot) + bias) * p.scale;
#else
    const device uchar* signs = k + value_bytes + 4;
    float base = 0.0f, correction = 0.0f;
    for (uint i = 0; i < count; ++i) {
      const uint d = 32 * i + lane;
      base += q[d] * simd_shuffle(center, ushort(packed_code(k + 4, d, p.bits)));
      correction += ((signs[d / 8] >> (d % 8)) & 1) ? projected[d] : -projected[d];
    }
    const float qjl_scale = 1.2533141373155003f / float(p.width);
    float s = (simd_sum(base) * packed_scale(k) +
               simd_sum(correction) * packed_scale(k + value_bytes) * qjl_scale + bias) * p.scale;
#endif
    if (p.cap > 0.0f) s = precise::tanh(s / p.cap) * p.cap;
    const float2 step = paged_step(s, stats);
    const float value_scale = packed_scale(v);
#ifdef LOKAHI_VALUE_CORRECTION
    // A zero-norm row is exact and receives no share of the page correction.
    page_mass = page_mass * step.x + (value_scale != 0 ? step.y : 0.0f);
#endif
    for (uint i = 0; i < count; ++i) {
      const uint code = read_split_code<WordBits>(v + 4, i, lane, p.bits);
      sum[i] = sum[i] * step.x + step.y * value_scale * centers[code];
    }
    raw_scale *= step.x;
  }
  return raw_scale;
}

// Consecutive coordinates share one byte window. Do not read the next byte
// when the lane's final code ends on the last byte of the record.
template <uint Bits, uint DPL>
inline uint packed_lane(const device uchar* in, uint lane) {
  const uint bit = lane * DPL * Bits;
  const uint shift = bit % 8;
  in += bit / 8;
  uint word = in[0];
  if (shift + DPL * Bits > 8) word |= uint(in[1]) << 8;
  if (shift + DPL * Bits > 16) word |= uint(in[2]) << 16;
  return word >> shift;
}

template <uint DPL, uint Bits>
inline float accumulate_packed_lanes(const device uchar* page, const device float* query,
                                    const device float* centers, constant PageAttention& p,
                                    uint head, uint lane, uint lo, uint hi, thread float2& stats,
                                    thread float* sum, uint first_key, uint row_stride, uint layer_offset, float bias) {
  constexpr uint width = 32 * DPL;
  constexpr uint code_mask = (1u << Bits) - 1;
  constexpr uint value_bytes = 4 + width * Bits / 8;
  constexpr float qjl_scale = 1.2533141373155003f / float(width);
  const float center = centers[lane & code_mask];
  float q[DPL], projected[DPL];
  for (uint i = 0; i < DPL; ++i) {
    q[i] = query[lane * DPL + i];
    projected[i] = query[width + lane * DPL + i];
  }
  float raw_scale = 1.0f;
  const device uchar* key = page + (lo - first_key) * size_t(row_stride) + layer_offset + head * p.head_bytes;
  const uint value_offset = p.head_bytes == p.key_bytes ? 0 : p.key_bytes;
  for (uint token = lo; token < hi; ++token, key += row_stride) {
    const device uchar* value = key + value_offset;
    const uint key_codes = packed_lane<Bits, DPL>(key + 4, lane);
    const uint value_codes = packed_lane<Bits, DPL>(value + 4, lane);
    const uint signs = packed_lane<1, DPL>(key + value_bytes + 4, lane);
    float base = 0.0f, correction = 0.0f;
    for (uint i = 0; i < DPL; ++i) {
      const uint code = (key_codes >> (Bits * i)) & code_mask;
      base += q[i] * simd_shuffle(center, ushort(code));
      correction += ((signs >> i) & 1) ? projected[i] : -projected[i];
    }
    // Every scale is naturally aligned in the packed 64/128/256-wide layout.
    const float key_scale = *reinterpret_cast<const device float*>(key);
    const float residual = *reinterpret_cast<const device float*>(key + value_bytes);
    const float value_scale = *reinterpret_cast<const device float*>(value);
    float score = (simd_sum(base) * key_scale + simd_sum(correction) * residual * qjl_scale + bias) * p.scale;
    if (p.cap > 0.0f) score = precise::tanh(score / p.cap) * p.cap;
    // Only the smaller term needs an exponential. Keep moments in natural
    // log units for the shared FP16 pass and the split reduction.
    const float peak = max(stats.x, score);
    const float factor = fast::exp2((min(stats.x, score) - peak) * M_LOG2E_F);
    const float previous = score > stats.x ? factor : 1.0f;
    const float weight = score > stats.x ? 1.0f : factor;
    stats = float2(peak, stats.y * previous + weight);
    const float scaled_weight = weight * value_scale;
    for (uint i = 0; i < DPL; ++i) {
      const uint code = (value_codes >> (Bits * i)) & code_mask;
      sum[i] = sum[i] * previous + scaled_weight * simd_shuffle(center, ushort(code));
    }
    raw_scale *= previous;
  }
  return raw_scale;
}

kernel void paged_turboquant_attention(
    const device float* prepared [[buffer(0)]], const device uchar* page [[buffer(1)]],
    device float* sums [[buffer(2)]], device float2* moments [[buffer(3)]],
    const device float* sinks [[buffer(4)]], constant PageAttention& p [[buffer(5)]],
    device float* rotated_sums [[buffer(6)]], const device float* centers [[buffer(7)]],
    const device float* query [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint item = group.y * p.heads + group.x;
  const uint pos = p.query_pos + group.y;
  const uint head = group.x / (p.heads / p.kv_heads);
  const uint count = p.width / 32;
#ifdef LOKAHI_CHANNEL_KEYS
  const device float* q = query + item * p.width;
#else
  const device float* q = prepared + item * 2 * p.width;
#endif
  device float* accum = sums + item * p.width;
  device float* rotated = rotated_sums + item * p.width;
  float2 stats = p.initialize != 0
      ? (p.has_sinks != 0 ? float2(sinks[group.x], 1.0f) : float2(-INFINITY, 0.0f))
      : moments[item];
  float sum[LOKAHI_PACKED_HEAD_WIDTH / 32];
  for (uint i = 0; i < count; ++i) sum[i] = p.initialize != 0 ? 0.0f : rotated[32 * i + lane];
  const uint lo = max(p.first_key, pos + 1 > p.window ? pos + 1 - p.window : 0u);
  const uint hi = min(p.first_key + p.keys, pos + 1);
  const float bias = page_key_bias(page, query + item * p.width, p, head, lane);
  float page_mass = 0.0f;
  const float raw_scale = accumulate_packed(page, q, centers, p, head, lane, lo, hi, stats, sum,
                                            p.first_key, p.row_stride, p.layer_offset, bias, page_mass);
  for (uint i = 0; i < count; ++i) {
    const uint d = 32 * i + lane;
    rotated[d] = sum[i];
    accum[d] = p.initialize != 0 ? 0.0f : accum[d] * raw_scale;
#ifdef LOKAHI_VALUE_CORRECTION
    const device half* correction = reinterpret_cast<const device half*>(page + p.value_correction_offset);
    accum[d] += page_mass * float(correction[head * p.width + d]);
#endif
  }
  if (lane == 0) moments[item] = stats;
}

kernel void paged_turboquant_finish(
    const device float* sums [[buffer(0)]], const device float2* moments [[buffer(1)]],
    device float* out [[buffer(2)]], constant PagedQuery& p [[buffer(3)]],
    const device float* rotated [[buffer(4)]], const device float* tables [[buffer(5)]],
    uint item [[threadgroup_position_in_grid]], uint d [[thread_position_in_threadgroup]]) {
  threadgroup float scratch[LOKAHI_PACKED_HEAD_WIDTH];
  const uint offset = item * p.width + d;
  const device float* signs = tables + (1u << p.bits);
  const float value = paged_hadamard(rotated[offset], scratch, d, p.width) * signs[d];
  out[offset] = (sums[offset] + value) / moments[item].y;
}

// The host encodes shared-buffer GPU addresses and declares every resource
// referenced by this table before dispatch.
struct AttentionPage {
  const device uchar* data;
  uint first, tokens, compressed, padding;
};

struct SplitAttention {
  PageAttention attention;
  uint first_page, page_end, pages_per_split, splits;
  uint half_stride, half_offset, packed_stride, packed_offset;
  uint packed_page_end, value_vectors;
  uint matrix_begin, matrix_count, rows;
};

struct SplitValues {
  bool raw, packed;
  uint packed_slot;
};

// Pages are ordered as FP16 sink, contiguous packed prefix, then FP16 tail.
// A split containing both writes its raw sum at s and its rotated sum after
// the ordinary slots. The sink and tail can meet in the same split.
inline SplitValues split_values(constant SplitAttention& p, uint s) {
  const uint begin = p.first_page + s * p.pages_per_split;
  const uint end = min(p.page_end, begin + p.pages_per_split);
  const bool packed = begin < p.packed_page_end && end > 1;
  const bool raw = begin == 0 || end > p.packed_page_end;
  const uint packed_slot = raw && packed ? (s == 0 ? p.splits : p.value_vectors - 1) : s;
  return {raw, packed, packed_slot};
}

template <uint DPL, uint Bits>
[[kernel]] void paged_attention_split(
    const device float* query [[buffer(0)]], const device AttentionPage* pages [[buffer(1)]],
    device float* sums [[buffer(2)]], device float2* moments [[buffer(3)]],
    const device float* sinks [[buffer(4)]], constant SplitAttention& split [[buffer(5)]],
    const device float* centers [[buffer(7)]],
    const device float* prepared_query [[buffer(8)]], const device int* last_key [[buffer(9)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  uint split_id = group.z;
#if defined(LOKAHI_PAGED_MATRIX) || defined(LOKAHI_PAIRED_HEADS)
  if (split_id >= split.matrix_begin) split_id += split.matrix_count;
#endif
  constant PageAttention& p = split.attention;
  const uint item = group.y * p.heads + group.x;
  const uint pos = p.query_pos + group.y;
  const uint head = group.x / (p.heads / p.kv_heads);
  const uint count = DPL == 0 ? p.width / 32 : DPL;
  const device float* q = query + item * p.width;
#ifdef LOKAHI_CHANNEL_KEYS
  const device float* prepared = q;
#else
  const device float* prepared = prepared_query + (p.mixed != 0 ? item * 2 * p.width : 0);
#endif
  float sum[DPL == 0 ? 16 : DPL] = {};
  float rotated[DPL == 0 ? LOKAHI_PACKED_HEAD_WIDTH / 32 : DPL] = {};
  float2 stats = split_id == 0 && p.has_sinks != 0
      ? float2(sinks[group.x], 1.0f) : float2(-INFINITY, 0.0f);
  const uint first_visible = pos + 1 > p.window ? pos + 1 - p.window : 0;
  const uint last = p.has_last_key != 0 ? uint(last_key[group.y]) : pos;
  const uint begin = split.first_page + split_id * split.pages_per_split;
  const uint end = min(split.page_end, begin + split.pages_per_split);
  for (uint page = begin; page < end; ++page) {
    const AttentionPage tile = pages[page];
    const uint lo = max(tile.first, first_visible);
    const uint hi = min(tile.first + tile.tokens, last + 1);
    if (lo >= hi) continue;
    if (tile.compressed != 0 && p.mixed != 0) {
      const float bias = page_key_bias(tile.data, q, p, head, lane);
      float page_mass = 0.0f;
      const float factor = DPL == 0
          ? accumulate_packed<(DPL == 0 ? Bits : 0)>(tile.data, prepared, centers, p, head, lane, lo, hi, stats, rotated,
                              tile.first, split.packed_stride, split.packed_offset, bias, page_mass)
          : accumulate_packed_lanes<(DPL == 0 ? 2 : DPL), (Bits == 0 ? 2 : Bits)>(
                tile.data, prepared, centers, p, head, lane, lo, hi, stats, rotated,
                tile.first, split.packed_stride, split.packed_offset, bias);
      for (uint i = 0; i < count; ++i) {
        sum[i] *= factor;
#ifdef LOKAHI_VALUE_CORRECTION
        const device half* correction = reinterpret_cast<const device half*>(tile.data + p.value_correction_offset);
        sum[i] += page_mass * float(correction[head * p.width + 32*i + lane]);
#endif
      }
    } else {
      const device half* half_page = reinterpret_cast<const device half*>(tile.data);
      const uint stride = tile.compressed != 0 ? split.packed_stride / sizeof(half) : split.half_stride;
      const uint offset = tile.compressed != 0 ? split.packed_offset / sizeof(half) : split.half_offset;
      const float factor = accumulate_fp16<DPL>(half_page, q, p, head, lane, lo, hi, stats, sum,
                                                tile.first, stride, offset);
      if (p.mixed != 0) {
        for (uint i = 0; i < count; ++i) rotated[i] *= factor;
      }
    }
  }
  const SplitValues values = split_values(split, split_id);
#ifdef LOKAHI_VALUE_CORRECTION
  if (DPL == 0 && values.packed && !values.raw)
    fold_value_correction(sum, rotated, centers + (1u << p.bits), lane, p.width);
#endif
  const size_t first = item * size_t(split.value_vectors);
  for (uint i = 0; i < count; ++i) {
    const uint column = DPL == 0 ? 32 * i + lane : DPL * lane + i;
    if (values.raw) sums[(first + split_id) * p.width + column] = sum[i];
    if (values.packed) sums[(first + values.packed_slot) * p.width + column] = rotated[i];
  }
  if (lane == 0) moments[item * size_t(split.splits) + split_id] = stats;
}

#define LOKAHI_SPLIT(DPL, BITS, name) \
  template LOKAHI_INSTANCE_ATTRS(name) \
  decltype(paged_attention_split<DPL, BITS>) paged_attention_split<DPL, BITS>;
LOKAHI_SPLIT(0, 0, "paged_attention_split")
#ifdef LOKAHI_CHANNEL_WORDS
LOKAHI_SPLIT(0, 2, "paged_channel_words_2")
LOKAHI_SPLIT(0, 3, "paged_channel_words_3")
#endif
LOKAHI_SPLIT(2, 2, "paged_attention_split_tq2_d2")
LOKAHI_SPLIT(4, 2, "paged_attention_split_tq2_d4")
LOKAHI_SPLIT(8, 2, "paged_attention_split_tq2_d8")
LOKAHI_SPLIT(2, 3, "paged_attention_split_tq3_d2")
LOKAHI_SPLIT(4, 3, "paged_attention_split_tq3_d4")
LOKAHI_SPLIT(8, 3, "paged_attention_split_tq3_d8")
#undef LOKAHI_SPLIT

// Fast register-resident, vectorized FP16 paged attention (no rotated buffer,
// Q cached once in registers, coalesced half2/half4 loads). When split.splits
// == 1, writes normalized output directly to buffer(2) and skips combine.
template <uint DPL>
[[kernel]] void paged_fp16_fast(
    const device float* query [[buffer(0)]], const device AttentionPage* pages [[buffer(1)]],
    device float* out_or_sums [[buffer(2)]], device float2* moments [[buffer(3)]],
    const device float* sinks [[buffer(4)]], constant SplitAttention& split [[buffer(5)]],
    const device int* last_key [[buffer(9)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  constant PageAttention& p = split.attention;
  const uint split_id = group.z;
  const uint item = group.y * p.heads + group.x;
  const uint pos = p.query_pos + group.y;
  const uint head = group.x / (p.heads / p.kv_heads);
  const uint base = DPL * lane;
  const device float* q = query + item * p.width + base;
  float qr[DPL];
  for (uint i = 0; i < DPL; ++i) qr[i] = q[i];
  float sum[DPL];
  for (uint i = 0; i < DPL; ++i) sum[i] = 0.0f;
  float2 stats = float2(-INFINITY, 0.0f);
  const uint first_visible = pos + 1 > p.window ? pos + 1 - p.window : 0;
  const uint last = p.has_last_key != 0 ? uint(last_key[group.y]) : pos;
  const uint begin = split.first_page + split_id * split.pages_per_split;
  const uint end = min(split.page_end, begin + split.pages_per_split);
  const uint kv_head_off = (p.value_alias != 0 ? 1u : 2u) * head * p.width;
  const uint v_delta = p.value_alias != 0 ? 0u : p.width;
  for (uint page = begin; page < end; ++page) {
    const AttentionPage tile = pages[page];
    const uint lo = max(tile.first, first_visible);
    const uint hi = min(tile.first + tile.tokens, last + 1);
    if (lo >= hi) continue;
    const device half* half_page = reinterpret_cast<const device half*>(tile.data);
    const uint stride = tile.compressed != 0 ? split.packed_stride / sizeof(half) : split.half_stride;
    const uint offset = (tile.compressed != 0 ? split.packed_offset / sizeof(half) : split.half_offset) + kv_head_off + base;
    const bool aligned_vec = (tile.compressed == 0) || ((offset & 3u) == 0 && (stride & 3u) == 0);
    for (uint token = lo; token < hi; ++token) {
      const device half* k = half_page + (token - tile.first) * size_t(stride) + offset;
      const device half* v = k + v_delta;
      float dot = 0.0f;
      if (DPL == 2 && aligned_vec) {
        const half2 kv = *reinterpret_cast<const device half2*>(k);
        dot = qr[0] * float(kv.x) + qr[1] * float(kv.y);
      } else if (DPL >= 4 && aligned_vec) {
        for (uint g = 0; g < DPL; g += 4) {
          const half4 kv = *reinterpret_cast<const device half4*>(k + g);
          dot += qr[g] * float(kv.x) + qr[g + 1] * float(kv.y) +
                 qr[g + 2] * float(kv.z) + qr[g + 3] * float(kv.w);
        }
      } else {
        for (uint g = 0; g < DPL; ++g) dot += qr[g] * float(k[g]);
      }
      float s = simd_sum(dot) * p.scale;
      if (p.cap > 0.0f) s = precise::tanh(s / p.cap) * p.cap;
      const float2 step = paged_step(s, stats);
      if (DPL == 2 && aligned_vec) {
        const half2 vv = *reinterpret_cast<const device half2*>(v);
        sum[0] = sum[0] * step.x + step.y * float(vv.x);
        sum[1] = sum[1] * step.x + step.y * float(vv.y);
      } else if (DPL >= 4 && aligned_vec) {
        for (uint g = 0; g < DPL; g += 4) {
          const half4 vv = *reinterpret_cast<const device half4*>(v + g);
          sum[g]     = sum[g]     * step.x + step.y * float(vv.x);
          sum[g + 1] = sum[g + 1] * step.x + step.y * float(vv.y);
          sum[g + 2] = sum[g + 2] * step.x + step.y * float(vv.z);
          sum[g + 3] = sum[g + 3] * step.x + step.y * float(vv.w);
        }
      } else {
        for (uint g = 0; g < DPL; ++g) sum[g] = sum[g] * step.x + step.y * float(v[g]);
      }
    }
  }
  if (split_id == 0 && p.has_sinks != 0) {
    const float2 step = paged_step(sinks[group.x], stats);
    for (uint i = 0; i < DPL; ++i) sum[i] *= step.x;
  }
  if (split.splits == 1) {
    device float* dst = out_or_sums + item * size_t(p.width) + base;
    for (uint i = 0; i < DPL; ++i) dst[i] = sum[i] / stats.y;
  } else {
    const size_t first = item * size_t(split.value_vectors);
    device float* dst = out_or_sums + (first + split_id) * p.width + base;
    for (uint i = 0; i < DPL; ++i) dst[i] = sum[i];
    if (lane == 0) moments[item * size_t(split.splits) + split_id] = stats;
  }
}

#define LOKAHI_FP16_FAST(DPL, name) \
  template LOKAHI_INSTANCE_ATTRS(name) \
  decltype(paged_fp16_fast<DPL>) paged_fp16_fast<DPL>;
LOKAHI_FP16_FAST(2, "paged_fp16_fast_d2")
LOKAHI_FP16_FAST(4, "paged_fp16_fast_d4")
LOKAHI_FP16_FAST(8, "paged_fp16_fast_d8")
LOKAHI_FP16_FAST(16, "paged_fp16_fast_d16")
#undef LOKAHI_FP16_FAST

// Rebase the independent softmax states to one shared maximum and then
// apply the inverse rotation to the combined packed contribution.
kernel void paged_attention_combine(
    const device float* sums [[buffer(0)]], const device float2* moments [[buffer(1)]],
    device float* out [[buffer(2)]], constant SplitAttention& split [[buffer(3)]],
    const device float* tables [[buffer(5)]],
    uint item [[threadgroup_position_in_grid]], uint d [[thread_position_in_threadgroup]]) {
  constant PageAttention& p = split.attention;
  moments += item * size_t(split.splits);
  threadgroup float peak;
  threadgroup float factors[128];
  if (d == 0) {
    float m = -INFINITY;
    for (uint s = 0; s < split.splits; ++s) {
      if (moments[s].y != 0.0f) m = max(m, moments[s].x);
    }
    peak = m;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = d; s < split.splits; s += p.width) {
    factors[s] = moments[s].y == 0.0f ? 0.0f : precise::exp(moments[s].x - peak);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum = 0.0f, packed = 0.0f, denominator = 0.0f;
  sums += item * size_t(split.value_vectors) * p.width;
  for (uint s = 0; s < split.splits; ++s) {
    const SplitValues values = split_values(split, s);
    const float factor = factors[s];
    if (values.raw) sum += factor * sums[s * p.width + d];
    if (values.packed) packed += factor * sums[values.packed_slot * p.width + d];
    denominator += factor * moments[s].y;
  }
  if (p.mixed != 0) {
    threadgroup float scratch[LOKAHI_PACKED_HEAD_WIDTH];
    const device float* signs = tables + (1u << p.bits);
    sum += paged_hadamard(packed, scratch, d, p.width) * signs[d];
  }
  out[item * size_t(p.width) + d] = sum / denominator;
}

#ifdef LOKAHI_PAGED_MATRIX
#include <metal_simdgroup_matrix>
// Only complete splits of cold pages enter this pass. The complementary
// split dispatch keeps the sink, hot tail and private scratch in their
// original basis. Eight queries reuse each decoded key/value fragment.
#define PAGES_ELEMS(m) reinterpret_cast<thread float2&>((m).thread_elements())
inline float matrix_row_sum(float x) {
  x += simd_shuffle_xor(x, ushort(1));
  return x + simd_shuffle_xor(x, ushort(8));
}
inline float matrix_row_max(float x) {
  x = max(x, simd_shuffle_xor(x, ushort(1)));
  return max(x, simd_shuffle_xor(x, ushort(8)));
}

template <uint Width, uint Bits>
[[kernel]] void paged_cold_matrix(
    const device float* query [[buffer(0)]], const device AttentionPage* pages [[buffer(1)]],
    device float* sums [[buffer(2)]], device float2* moments [[buffer(3)]],
    const device float* sinks [[buffer(4)]], constant SplitAttention& split [[buffer(5)]],
    const device float* centers [[buffer(7)]],
    const device float* prepared [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  constant PageAttention& p = split.attention;
  constexpr uint fragments = Width / 8;
  constexpr uint value_bytes = 4 + Width * Bits / 8;
  const uint fm = ((lane / 4) & 4) + (lane / 2) % 4;
  const uint fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
  const uint repeats = p.heads / p.kv_heads;
  const uint head = group.x;
  const uint within = group.y * 8 + fm;
  const uint count = split.rows * repeats;
  // Pad the final matrix with a valid query. All lanes must participate
  // in each matrix instruction. Only real rows publish partial results.
  const uint valid = min(within, count - 1);
  const uint row = valid / repeats;
  const uint query_head = head * repeats + valid % repeats;
  const uint item = row * p.heads + query_head;
  const uint split_id = split.matrix_begin + group.z;
  const uint pos = p.query_pos + row;
  const uint lo = pos + 1 > p.window ? pos + 1 - p.window : 0;
  prepared += size_t(item) * 2 * Width;
  query += size_t(item) * Width;
  simdgroup_float8x8 q[fragments], projected[fragments], output[fragments];
  for (uint d = 0; d < fragments; ++d) {
    PAGES_ELEMS(q[d]) = *reinterpret_cast<const device float2*>(prepared + 8*d + fn);
    PAGES_ELEMS(projected[d]) = *reinterpret_cast<const device float2*>(prepared + Width + 8*d + fn);
    output[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
  const bool sink = split_id == 0 && p.has_sinks != 0;
  float peak = sink ? sinks[query_head] : -INFINITY, denom = sink ? 1.0f : 0.0f;
  const uint begin = split.first_page + split_id * split.pages_per_split;
  const uint end = min(split.page_end, begin + split.pages_per_split);
  for (uint page = begin; page < end; ++page) {
    const AttentionPage tile = pages[page];
    float bias = 0;
    if (p.center_offset) {
      const device half* mean = reinterpret_cast<const device half*>(tile.data + p.center_offset) + head * Width;
      for (uint d = fn; d < Width; d += 8) bias += query[d]*float(mean[d]) + query[d+1]*float(mean[d+1]);
      bias = matrix_row_sum(bias);
    }
    const device uchar* data = tile.data + split.packed_offset + head * p.head_bytes;
    for (uint offset = 0; offset < tile.tokens; offset += 8) {
      // K^T contains one dimension (fm) for keys fn and fn+1.
      const device uchar* k0 = data + size_t(offset + fn) * split.packed_stride;
      const device uchar* k1 = k0 + split.packed_stride;
      const float2 norm(packed_scale(k0), packed_scale(k1));
      const float2 residual = float2(packed_scale(k0 + value_bytes), packed_scale(k1 + value_bytes)) *
                              (1.2533141373155003f / float(Width));
      simdgroup_float8x8 base = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      simdgroup_float8x8 correction = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      for (uint d = 0; d < fragments; ++d) {
        const uint c = d * 8 + fm;
        simdgroup_float8x8 key, signs;
        PAGES_ELEMS(key) = float2(centers[packed_code(k0+4,c,Bits)], centers[packed_code(k1+4,c,Bits)]);
        PAGES_ELEMS(signs) = float2(packed_code(k0+value_bytes+4,c,1) ? 1.0f : -1.0f,
                                    packed_code(k1+value_bytes+4,c,1) ? 1.0f : -1.0f);
        simdgroup_multiply_accumulate(base, q[d], key, base);
        simdgroup_multiply_accumulate(correction, projected[d], signs, correction);
      }
      thread float2& scores = PAGES_ELEMS(base);
      scores = (scores * norm + PAGES_ELEMS(correction) * residual + bias) * p.scale;
      if (p.cap > 0) scores = precise::tanh(scores / p.cap) * p.cap;
      const uint keypos = tile.first + offset + fn;
      if (keypos < lo || keypos > pos) scores.x = -INFINITY;
      if (keypos+1 < lo || keypos+1 > pos) scores.y = -INFINITY;
      const float next = max(peak, matrix_row_max(max(scores.x, scores.y)));
      const float ref = next == -INFINITY ? 0.0f : next;
      const float factor = fast::exp2((peak - ref) * M_LOG2E_F);
      scores = fast::exp2((scores - ref) * M_LOG2E_F);
      denom = denom * factor + matrix_row_sum(scores.x + scores.y);
      peak = next;
      // V is a keys-by-dimensions fragment. Its row fm and columns fn
      // and fn+1 are distinct from the two K records read above.
      const device uchar* v = data + size_t(offset + fm) * split.packed_stride +
                              (p.head_bytes == p.key_bytes ? 0 : p.key_bytes);
      const float vn = packed_scale(v);
      for (uint d = 0; d < fragments; ++d) {
        const uint c = d * 8 + fn;
        simdgroup_float8x8 val;
        PAGES_ELEMS(val) = vn * float2(centers[packed_code(v+4,c,Bits)], centers[packed_code(v+4,c+1,Bits)]);
        PAGES_ELEMS(output[d]) *= factor;
        simdgroup_multiply_accumulate(output[d], base, val, output[d]);
      }
    }
  }
  if (within >= count) return;
  const size_t slot = size_t(item) * split.value_vectors + split_id;
  for (uint d = 0; d < fragments; ++d) {
    const size_t index = slot * Width + d * 8 + fn;
    *reinterpret_cast<device float2*>(sums + index) = PAGES_ELEMS(output[d]);
  }
  if (fn == 0) moments[size_t(item) * split.splits + split_id] = float2(peak, denom);
}
#define MATRIX_INSTANCE(W,B,N) template LOKAHI_INSTANCE_ATTRS(N) decltype(paged_cold_matrix<W,B>) paged_cold_matrix<W,B>;
MATRIX_INSTANCE(64,2,"paged_cold_matrix_64_2")
MATRIX_INSTANCE(64,3,"paged_cold_matrix_64_3")
MATRIX_INSTANCE(128,2,"paged_cold_matrix_128_2")
MATRIX_INSTANCE(128,3,"paged_cold_matrix_128_3")
MATRIX_INSTANCE(256,2,"paged_cold_matrix_256_2")
MATRIX_INSTANCE(256,3,"paged_cold_matrix_256_3")
#undef MATRIX_INSTANCE
#undef PAGES_ELEMS
#endif

#ifdef LOKAHI_PAIRED_HEADS
struct PairedQuery {
  uint head;
  size_t item;
  uint position;
};
inline PairedQuery paired_query(constant SplitAttention& split, uint3 group) {
  constant PageAttention& p = split.attention;
  const uint repeats = p.heads / p.kv_heads;
  const uint pairs = repeats / 2;
  const uint row = split.rows == 1 ? 0u : group.y / pairs;
  const uint head = group.x * repeats + 2 * (group.y - row * pairs);
  return {head, size_t(row) * p.heads + head, p.query_pos + row};
}
#ifndef LOKAHI_CHANNEL_KEYS
// Two query heads sharing a KV head read and unpack each cold record once.
// Each component carries its own online softmax; mixed splits use the scalar kernel.
template <uint Width, uint Bits>
[[kernel]] void paged_cold_pair(
    const device float* query [[buffer(0)]], const device AttentionPage* pages [[buffer(1)]],
    device float* sums [[buffer(2)]], device float2* moments [[buffer(3)]],
    const device float* sinks [[buffer(4)]], constant SplitAttention& split [[buffer(5)]],
    const device float* centers [[buffer(7)]], const device float* prepared [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  constant PageAttention& p = split.attention;
  constexpr uint coords = Width / 32, mask = (1u << Bits) - 1;
  constexpr uint value_bytes = 4 + Width * Bits / 8;
  constexpr float residual_scale = 1.2533141373155003f / float(Width);
  const uint kv_head = group.x;
  const PairedQuery pair = paired_query(split, group);
  const uint s = split.matrix_begin + group.z;
  const uint first_visible = pair.position + 1 > p.window ? pair.position + 1 - p.window : 0;
  const float center = centers[lane & mask];
  query += pair.item * Width;
  prepared += pair.item * 2 * Width;
  float2 q[coords], projected[coords], acc[coords];
  for (uint i = 0; i < coords; ++i) {
    const uint d = lane * coords + i;
    q[i] = float2(prepared[d], prepared[2 * Width + d]);
    projected[i] = float2(prepared[Width + d], prepared[3 * Width + d]);
    acc[i] = 0.0f;
  }
  const bool sink = s == 0 && p.has_sinks != 0;
  float2 peak = sink ? float2(sinks[pair.head], sinks[pair.head + 1]) : float2(-INFINITY);
  float2 denom = sink ? 1.0f : 0.0f;
  const uint begin = split.first_page + s * split.pages_per_split;
  const uint end = min(split.page_end, begin + split.pages_per_split);
  for (uint page = begin; page < end; ++page) {
    const AttentionPage tile = pages[page];
    const uint lo = max(first_visible, tile.first), hi = min(pair.position + 1, tile.first + tile.tokens);
    if (lo >= hi) continue;
    float2 bias(0.0f);
    if (p.center_offset) {
      const device half* mean = reinterpret_cast<const device half*>(tile.data + p.center_offset) + kv_head * Width;
      for (uint d = lane; d < Width; d += 32) bias += float(mean[d]) * float2(query[d], query[Width + d]);
      bias = float2(simd_sum(bias.x), simd_sum(bias.y));
    }
    const device uchar* key = tile.data + size_t(lo - tile.first) * split.packed_stride + split.packed_offset +
                              kv_head * p.head_bytes;
    for (uint j = lo; j < hi; ++j, key += split.packed_stride) {
      const device uchar* value = key + (p.head_bytes == p.key_bytes ? 0 : p.key_bytes);
      const uint keys = packed_lane<Bits, coords>(key + 4, lane);
      const uint values = packed_lane<Bits, coords>(value + 4, lane);
      const uint signs = packed_lane<1, coords>(key + value_bytes + 4, lane);
      float2 base(0.0f), residual(0.0f);
      for (uint i = 0; i < coords; ++i) {
        base += q[i] * simd_shuffle(center, ushort((keys >> (Bits * i)) & mask));
        residual += (signs & (1u << i)) ? projected[i] : -projected[i];
      }
      base = float2(simd_sum(base.x), simd_sum(base.y));
      residual = float2(simd_sum(residual.x), simd_sum(residual.y));
      float2 score = (base * packed_scale(key) + residual * packed_scale(key+value_bytes) * residual_scale + bias) * p.scale;
      if (p.cap > 0) score = precise::tanh(score / p.cap) * p.cap;
      const float2 next = max(peak, score);
      const float2 factor = fast::exp2((min(peak, score) - next) * M_LOG2E_F);
      const float2 previous = select(float2(1), factor, score > peak);
      const float2 weight = select(factor, float2(1), score > peak);
      peak = next;
      denom = denom * previous + weight;
      const float2 scaled = weight * packed_scale(value);
      for (uint i = 0; i < coords; ++i) {
        const float v = simd_shuffle(center, ushort((values >> (i * Bits)) & mask));
        acc[i] = acc[i] * previous + scaled * v;
      }
    }
  }
  for (uint member = 0; member < 2; ++member) {
    const size_t item = pair.item + member, slot = item * split.value_vectors + s;
    for (uint i = 0; i < coords; ++i) sums[slot * Width + lane * coords + i] = acc[i][member];
    if (lane == 0) moments[item * split.splits + s] = float2(peak[member], denom[member]);
  }
}
#else
// Coalesced word-level bit extraction for contiguous-lane channel keys/values.
// Each lane owns Width/32 consecutive coordinates; all 32 lanes cooperate to
// load the packed uint32 words in a single coalesced transaction.
template <uint Width, uint Bits>
inline uint load_lane_bits(const device uint* words, uint lane) {
  constexpr uint total_words = Width * Bits / 32u;
  constexpr uint lane_bits = (Width / 32u) * Bits;
  static_assert(total_words <= 32u && lane_bits <= 32u, "unsupported packed lane width");
  const uint local = lane < total_words ? words[lane] : 0u;
  const uint bit = lane * lane_bits;
  const ushort w0 = ushort(bit >> 5);
  const uint shift = bit & 31u;
  uint val = simd_shuffle(local, w0) >> shift;
  if ((32u % lane_bits) != 0u) {
    const uint next = simd_shuffle(local, ushort(min(uint(w0) + 1u, total_words - 1u)));
    if (shift + lane_bits > 32u) val |= next << (32u - shift);
  }
  return val;
}

#ifdef LOKAHI_VALUE_CORRECTION
// Contiguous-lane Walsh-Hadamard fold matching fold_value_correction.
// For Width <= 256, lane owns [lane*dpl .. lane*dpl + dpl - 1].
// For Width == 512, lane owns two 256-wide halves: [h*256 + lane*8 + i].
template <uint Width, typename T>
inline void fold_value_correction_contiguous(thread T* raw, thread T* rotated,
                                             const device float* signs, uint lane) {
  constexpr uint half_w = Width == 512u ? 256u : Width;
  constexpr uint halves = Width / half_w;
  constexpr uint dpl = half_w / 32u;
  for (uint h = 0; h < halves; ++h) {
    const uint base_i = h * dpl;
    const uint base_d = h * half_w + lane * dpl;
    for (uint i = 0; i < dpl; ++i) raw[base_i + i] *= signs[base_d + i];
    for (uint step = 1; step < dpl; step *= 2) {
      for (uint first = 0; first < dpl; first += 2 * step) {
        for (uint j = 0; j < step; ++j) {
          const T a = raw[base_i + first + j], b = raw[base_i + first + j + step];
          raw[base_i + first + j] = a + b;
          raw[base_i + first + j + step] = a - b;
        }
      }
    }
    for (uint i = 0; i < dpl; ++i) {
      T x = raw[base_i + i];
      for (ushort step = 1; step < 32; step *= 2) {
        const T other = simd_shuffle_xor(x, step);
        x = (lane & step) ? other - x : x + other;
      }
      raw[base_i + i] = x;
    }
  }
  if (halves == 2u) {
    for (uint i = 0; i < dpl; ++i) {
      const T a = raw[i], b = raw[dpl + i];
      raw[i] = a + b;
      raw[dpl + i] = a - b;
    }
  }
  const float scale = precise::rsqrt(float(Width));
  for (uint i = 0; i < halves * dpl; ++i) rotated[i] += raw[i] * scale;
}
#endif

// Fast register-resident centroid lookup (zero device loads, zero dynamic simd_shuffle).
template <uint Bits>
inline float lookup_center(uint code, thread const float* c) {
  if (Bits == 2u) {
    return (code & 2u) ? ((code & 1u) ? c[3] : c[2]) : ((code & 1u) ? c[1] : c[0]);
  } else {
    const float lo = (code & 2u) ? ((code & 1u) ? c[3] : c[2]) : ((code & 1u) ? c[1] : c[0]);
    const float hi = (code & 2u) ? ((code & 1u) ? c[7] : c[6]) : ((code & 1u) ? c[5] : c[4]);
    return (code & 4u) ? hi : lo;
  }
}

// A channel-key page stores per-coordinate bounds and one packed value per
// row. Share coalesced word reads and register centroids across two queries.
template <uint Width, uint Bits>
[[kernel]] void paged_cold_pair(
    const device float* query [[buffer(0)]], const device AttentionPage* pages [[buffer(1)]],
    device float* sums [[buffer(2)]], device float2* moments [[buffer(3)]],
    const device float* sinks [[buffer(4)]], constant SplitAttention& split [[buffer(5)]],
    const device float* centers [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  constant PageAttention& p = split.attention;
  constexpr uint half_w = Width == 512u ? 256u : Width;
  constexpr uint halves = Width / half_w;
  constexpr uint dpl = half_w / 32u;
  constexpr uint coords = Width / 32u;
  constexpr uint key_bits = Bits + 1u;
  constexpr uint key_mask = (1u << key_bits) - 1u;
  constexpr uint val_mask = (1u << Bits) - 1u;
  constexpr float inv_levels = 1.0f / float(key_mask);
  const uint kv = group.x;
  const PairedQuery pair = paired_query(split, group);
  const uint s = split.matrix_begin + group.z;
  const uint first_visible = pair.position + 1 > p.window ? pair.position + 1 - p.window : 0;
  const bool sink = s == 0 && p.has_sinks != 0;
  float2 peak = sink ? float2(sinks[pair.head], sinks[pair.head + 1]) : float2(-INFINITY);
  float2 denom = sink ? float2(1.0f) : float2(0.0f);
  float c_lut[1u << Bits];
  for (uint c = 0; c < (1u << Bits); ++c) c_lut[c] = centers[c];
  float2 rotated[coords] = {};
#ifdef LOKAHI_VALUE_CORRECTION
  float2 raw[coords] = {};
#endif
  query += pair.item * Width;
  const uint begin = split.first_page + s * split.pages_per_split;
  const uint end = min(split.page_end, begin + split.pages_per_split);
  if (split.rows > 1) {
    // Keep multi-row prefill bit-identical to scalar accumulate_packed.
    constexpr uint blocks = Width / 32u, levels = (1u << (Bits + 1u)) - 1u;
    float2 left = sink ? float2(sinks[pair.head], 1) : float2(-INFINITY, 0);
    float2 right = sink ? float2(sinks[pair.head + 1], 1) : float2(-INFINITY, 0);
    for (uint page = begin; page < end; ++page) {
      const AttentionPage tile = pages[page];
      const uint lo = max(first_visible, tile.first);
      const uint hi = min(pair.position + 1, tile.first + tile.tokens);
      if (lo >= hi) continue;
      const device half* low = reinterpret_cast<const device half*>(tile.data + p.center_offset) + 2 * kv * Width;
      float2 bias(0), scaled_q[blocks];
      for (uint i = 0; i < blocks; ++i) {
        const uint d = 32 * i + lane;
        const float2 q(query[d], query[Width + d]);
        bias += q * float(low[d]);
        scaled_q[i] = q * ((float(low[Width + d]) - float(low[d])) / float(levels));
      }
      bias = float2(simd_sum(bias.x), simd_sum(bias.y));
#ifdef LOKAHI_VALUE_CORRECTION
      float2 previous_pages(1), page_mass(0);
#endif
      const device uchar* key = tile.data + size_t(lo - tile.first) * split.packed_stride +
                                split.packed_offset + kv * p.head_bytes;
      for (uint j = lo; j < hi; ++j, key += split.packed_stride) {
        float2 dot(0);
        for (uint i = 0; i < blocks; ++i)
          dot += scaled_q[i] * float(packed_code(key, 32 * i + lane, Bits + 1));
        float2 score = (float2(simd_sum(dot.x), simd_sum(dot.y)) + bias) * p.scale;
        if (p.cap > 0) score = precise::tanh(score / p.cap) * p.cap;
        const float2 a = paged_step(score.x, left), b = paged_step(score.y, right);
        const float2 prior(a.x, b.x), weight(a.y, b.y);
        const device uchar* value = key + p.key_bytes;
        const float norm = packed_scale(value);
#ifdef LOKAHI_VALUE_CORRECTION
        previous_pages *= prior;
        page_mass = page_mass * prior + (norm != 0 ? weight : float2(0));
#endif
        const float2 scaled_weight = weight * norm;
        for (uint i = 0; i < blocks; ++i) {
          const uint code = packed_code(value + 4, 32 * i + lane, Bits);
          rotated[i] = rotated[i] * prior + scaled_weight * centers[code];
        }
      }
#ifdef LOKAHI_VALUE_CORRECTION
      const device half* correction = reinterpret_cast<const device half*>(tile.data + p.value_correction_offset) + kv * Width;
      for (uint i = 0; i < blocks; ++i) {
        raw[i] *= previous_pages;
        raw[i] += page_mass * float(correction[32 * i + lane]);
      }
#endif
    }
#ifdef LOKAHI_VALUE_CORRECTION
    fold_value_correction(raw, rotated, centers + (1u << Bits), lane, Width);
#endif
    for (uint member = 0; member < 2; ++member) {
      const size_t item = pair.item + member, slot = item * split.value_vectors + s;
      for (uint i = 0; i < blocks; ++i) sums[slot * Width + 32 * i + lane] = rotated[i][member];
      if (lane == 0) moments[item * split.splits + s] = member == 0 ? left : right;
    }
    return;
  }
  for (uint page = begin; page < end; ++page) {
    const AttentionPage tile = pages[page];
    const uint lo = max(first_visible, tile.first);
    const uint hi = min(pair.position + 1, tile.first + tile.tokens);
    if (lo >= hi) continue;
    const device half* low = reinterpret_cast<const device half*>(tile.data + p.center_offset) + 2 * kv * Width;
    float2 bias(0.0f), scaled_q[coords];
    for (uint h = 0; h < halves; ++h) {
      for (uint i = 0; i < dpl; ++i) {
        const uint d = h * half_w + lane * dpl + i;
        const float2 q(query[d], query[Width + d]);
        const float lo_v = float(low[d]);
        bias += q * lo_v;
        scaled_q[h * dpl + i] = q * ((float(low[Width + d]) - lo_v) * inv_levels);
      }
    }
    bias = float2(simd_sum(bias.x), simd_sum(bias.y));
#ifdef LOKAHI_VALUE_CORRECTION
    float2 previous_pages(1.0f), page_mass(0.0f);
#endif
    const device uchar* key = tile.data + size_t(lo - tile.first) * split.packed_stride +
                              split.packed_offset + kv * p.head_bytes;
    for (uint j = lo; j < hi; ++j, key += split.packed_stride) {
      const device uchar* value = key + p.key_bytes;
      const device uint* kwords = reinterpret_cast<const device uint*>(key);
      const device uint* vwords = reinterpret_cast<const device uint*>(value + 4);
      float2 dot(0.0f);
      for (uint h = 0; h < halves; ++h) {
        const uint kbits = load_lane_bits<half_w, key_bits>(kwords + h * (half_w * key_bits / 32u), lane);
        for (uint i = 0; i < dpl; ++i) {
          dot += scaled_q[h * dpl + i] * float((kbits >> (key_bits * i)) & key_mask);
        }
      }
      float2 score = (float2(simd_sum(dot.x), simd_sum(dot.y)) + bias) * p.scale;
      if (p.cap > 0.0f) score = precise::tanh(score / p.cap) * p.cap;
      const float norm = *reinterpret_cast<const device float*>(value);
      if (!any(score > peak)) {
        const float2 weight = fast::exp2((score - peak) * M_LOG2E_F);
        denom += weight;
#ifdef LOKAHI_VALUE_CORRECTION
        if (norm != 0.0f) page_mass += weight;
#endif
        const float2 scaled_weight = weight * norm;
        for (uint h = 0; h < halves; ++h) {
          const uint vbits = (half_w == 256u && Bits == 2u)
              ? uint(reinterpret_cast<const device ushort*>(vwords + h * 16u)[lane])
              : load_lane_bits<half_w, Bits>(vwords + h * (half_w * Bits / 32u), lane);
          for (uint i = 0; i < dpl; ++i) {
            const float v = lookup_center<Bits>((vbits >> (Bits * i)) & val_mask, c_lut);
            rotated[h * dpl + i] += scaled_weight * v;
          }
        }
      } else {
        const float2 next = max(peak, score);
        const float2 factor = fast::exp2((min(peak, score) - next) * M_LOG2E_F);
        const float2 prior = select(float2(1.0f), factor, score > peak);
        const float2 weight = select(factor, float2(1.0f), score > peak);
        peak = next;
        denom = denom * prior + weight;
#ifdef LOKAHI_VALUE_CORRECTION
        previous_pages *= prior;
        page_mass = page_mass * prior + (norm != 0.0f ? weight : float2(0.0f));
#endif
        const float2 scaled_weight = weight * norm;
        for (uint h = 0; h < halves; ++h) {
          const uint vbits = (half_w == 256u && Bits == 2u)
              ? uint(reinterpret_cast<const device ushort*>(vwords + h * 16u)[lane])
              : load_lane_bits<half_w, Bits>(vwords + h * (half_w * Bits / 32u), lane);
          for (uint i = 0; i < dpl; ++i) {
            const float v = lookup_center<Bits>((vbits >> (Bits * i)) & val_mask, c_lut);
            rotated[h * dpl + i] = rotated[h * dpl + i] * prior + scaled_weight * v;
          }
        }
      }
    }
#ifdef LOKAHI_VALUE_CORRECTION
    const device half* correction = reinterpret_cast<const device half*>(tile.data + p.value_correction_offset) + kv * Width;
    for (uint h = 0; h < halves; ++h) {
      for (uint i = 0; i < dpl; ++i) {
        const uint d = h * half_w + lane * dpl + i;
        if (split.rows > 1) {
          raw[h * dpl + i] *= previous_pages;
          raw[h * dpl + i] += page_mass * float(correction[d]);
        } else {
          raw[h * dpl + i] = raw[h * dpl + i] * previous_pages + page_mass * float(correction[d]);
        }
      }
    }
#endif
  }
#ifdef LOKAHI_VALUE_CORRECTION
  fold_value_correction_contiguous<Width>(raw, rotated, centers + (1u << Bits), lane);
#endif
  for (uint member = 0; member < 2; ++member) {
    const size_t item = pair.item + member, slot = item * split.value_vectors + s;
    for (uint h = 0; h < halves; ++h) {
      for (uint i = 0; i < dpl; ++i) {
        sums[slot * Width + h * half_w + lane * dpl + i] = rotated[h * dpl + i][member];
      }
    }
    if (lane == 0) moments[item * split.splits + s] = float2(peak[member], denom[member]);
  }
}

inline PairedQuery quad_query(constant SplitAttention& split, uint3 group) {
  constant PageAttention& p = split.attention;
  const uint repeats = p.heads / p.kv_heads;
  const uint quads = repeats / 4u;
  const uint row = split.rows == 1 ? 0u : group.y / quads;
  const uint head = group.x * repeats + 4u * (group.y - row * quads);
  return {head, size_t(row) * p.heads + head, p.query_pos + row};
}

// 4-head GQA sharing for channel-key pages (Width <= 256, GQA ratio divisible by 4).
// Cuts KV cache reads and bit unpacking in half relative to paged_cold_pair.
template <uint Width, uint Bits>
[[kernel]] void paged_cold_quad(
    const device float* query [[buffer(0)]], const device AttentionPage* pages [[buffer(1)]],
    device float* sums [[buffer(2)]], device float2* moments [[buffer(3)]],
    const device float* sinks [[buffer(4)]], constant SplitAttention& split [[buffer(5)]],
    const device float* centers [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  constant PageAttention& p = split.attention;
  constexpr uint dpl = Width / 32u;
  constexpr uint key_bits = Bits + 1u;
  constexpr uint key_mask = (1u << key_bits) - 1u;
  constexpr uint val_mask = (1u << Bits) - 1u;
  constexpr float inv_levels = 1.0f / float(key_mask);
  const uint kv = group.x;
  const PairedQuery quad = quad_query(split, group);
  const uint s = split.matrix_begin + group.z;
  const uint first_visible = quad.position + 1 > p.window ? quad.position + 1 - p.window : 0;
  const bool sink = s == 0 && p.has_sinks != 0;
  float4 peak = sink ? float4(sinks[quad.head], sinks[quad.head + 1], sinks[quad.head + 2], sinks[quad.head + 3])
                     : float4(-INFINITY);
  float4 denom = sink ? float4(1.0f) : float4(0.0f);
  float c_lut[1u << Bits];
  for (uint c = 0; c < (1u << Bits); ++c) c_lut[c] = centers[c];
  float4 rotated[dpl] = {};
#ifdef LOKAHI_VALUE_CORRECTION
  // Record one float4 softmax mass per page in the split (up to 64 pages/split)
  // so value corrections fold after the token loop without register pressure.
  constexpr uint max_tracked_pages = 64u;
  threadgroup float4 page_weights[max_tracked_pages];
#endif
  query += quad.item * Width;
  const uint begin = split.first_page + s * split.pages_per_split;
  const uint end = min(split.page_end, begin + split.pages_per_split);
  const uint num_pages = end - begin;
  for (uint pi = 0; pi < num_pages; ++pi) {
    const AttentionPage tile = pages[begin + pi];
    const uint lo = max(first_visible, tile.first);
    const uint hi = min(quad.position + 1, tile.first + tile.tokens);
    if (lo >= hi) {
#ifdef LOKAHI_VALUE_CORRECTION
      if (lane == 0 && pi < max_tracked_pages) page_weights[pi] = float4(0.0f);
#endif
      continue;
    }
    const device half* low = reinterpret_cast<const device half*>(tile.data + p.center_offset) + 2 * kv * Width;
    float4 bias(0.0f), scaled_q[dpl];
    for (uint i = 0; i < dpl; ++i) {
      const uint d = lane * dpl + i;
      const float4 q(query[d], query[Width + d], query[2 * Width + d], query[3 * Width + d]);
      const float lo_v = float(low[d]);
      bias += q * lo_v;
      scaled_q[i] = q * ((float(low[Width + d]) - lo_v) * inv_levels);
    }
    bias = float4(simd_sum(bias.x), simd_sum(bias.y), simd_sum(bias.z), simd_sum(bias.w));
#ifdef LOKAHI_VALUE_CORRECTION
    float4 previous_pages(1.0f), page_mass(0.0f);
#endif
    const device uchar* key = tile.data + size_t(lo - tile.first) * split.packed_stride +
                              split.packed_offset + kv * p.head_bytes;
    for (uint j = lo; j < hi; ++j, key += split.packed_stride) {
      const device uchar* value = key + p.key_bytes;
      const uint kbits = load_lane_bits<Width, key_bits>(reinterpret_cast<const device uint*>(key), lane);
      const uint vbits = (Width == 256u && Bits == 2u)
          ? uint(reinterpret_cast<const device ushort*>(value + 4)[lane])
          : load_lane_bits<Width, Bits>(reinterpret_cast<const device uint*>(value + 4), lane);
      const float norm = *reinterpret_cast<const device float*>(value);
      float4 dot(0.0f);
      for (uint i = 0; i < dpl; ++i) {
        dot += scaled_q[i] * float((kbits >> (key_bits * i)) & key_mask);
      }
      float4 score = (float4(simd_sum(dot.x), simd_sum(dot.y), simd_sum(dot.z), simd_sum(dot.w)) + bias) * p.scale;
      if (p.cap > 0.0f) score = precise::tanh(score / p.cap) * p.cap;
      // Uniform across all 32 lanes: most tokens do not establish a new peak.
      if (!any(score > peak)) {
        const float4 weight = fast::exp2((score - peak) * M_LOG2E_F);
        denom += weight;
#ifdef LOKAHI_VALUE_CORRECTION
        if (norm != 0.0f) page_mass += weight;
#endif
        const float4 scaled_weight = weight * norm;
        for (uint i = 0; i < dpl; ++i) {
          const float v = lookup_center<Bits>((vbits >> (Bits * i)) & val_mask, c_lut);
          rotated[i] += scaled_weight * v;
        }
      } else {
        const float4 next = max(peak, score);
        const float4 factor = fast::exp2((min(peak, score) - next) * M_LOG2E_F);
        const float4 prior = select(float4(1.0f), factor, score > peak);
        const float4 weight = select(factor, float4(1.0f), score > peak);
        peak = next;
        denom = denom * prior + weight;
#ifdef LOKAHI_VALUE_CORRECTION
        previous_pages *= prior;
        page_mass = page_mass * prior + (norm != 0.0f ? weight : float4(0.0f));
#endif
        const float4 scaled_weight = weight * norm;
        for (uint i = 0; i < dpl; ++i) {
          const float v = lookup_center<Bits>((vbits >> (Bits * i)) & val_mask, c_lut);
          rotated[i] = rotated[i] * prior + scaled_weight * v;
        }
      }
    }
#ifdef LOKAHI_VALUE_CORRECTION
    if (lane == 0 && pi < max_tracked_pages) {
      for (uint prev = 0; prev < pi; ++prev) page_weights[prev] *= previous_pages;
      page_weights[pi] = page_mass;
    }
#endif
  }
#ifdef LOKAHI_VALUE_CORRECTION
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float4 raw[dpl] = {};
  const uint tracked = min(num_pages, max_tracked_pages);
  for (uint pi = 0; pi < tracked; ++pi) {
    const float4 w = page_weights[pi];
    if (!any(w != 0.0f)) continue;
    const AttentionPage tile = pages[begin + pi];
    const device half* correction = reinterpret_cast<const device half*>(tile.data + p.value_correction_offset) + kv * Width;
    for (uint i = 0; i < dpl; ++i) raw[i] += w * float(correction[lane * dpl + i]);
  }
  fold_value_correction_contiguous<Width>(raw, rotated, centers + (1u << Bits), lane);
#endif
  for (uint member = 0; member < 4; ++member) {
    const size_t item = quad.item + member, slot = item * split.value_vectors + s;
    for (uint i = 0; i < dpl; ++i) sums[slot * Width + lane * dpl + i] = rotated[i][member];
    if (lane == 0) moments[item * split.splits + s] = float2(peak[member], denom[member]);
  }
}
#endif
#define PAIR_INSTANCE(W,B,N) template LOKAHI_INSTANCE_ATTRS(N) decltype(paged_cold_pair<W,B>) paged_cold_pair<W,B>;
PAIR_INSTANCE(64,2,"paged_cold_pair_64_2")
PAIR_INSTANCE(64,3,"paged_cold_pair_64_3")
PAIR_INSTANCE(128,2,"paged_cold_pair_128_2")
PAIR_INSTANCE(128,3,"paged_cold_pair_128_3")
PAIR_INSTANCE(256,2,"paged_cold_pair_256_2")
PAIR_INSTANCE(256,3,"paged_cold_pair_256_3")
#if defined(LOKAHI_CHANNEL_KEYS) && LOKAHI_PACKED_HEAD_WIDTH >= 512
PAIR_INSTANCE(512,2,"paged_cold_pair_512_2")
PAIR_INSTANCE(512,3,"paged_cold_pair_512_3")
#endif
#undef PAIR_INSTANCE
#ifdef LOKAHI_CHANNEL_KEYS
#define QUAD_INSTANCE(W,B,N) template LOKAHI_INSTANCE_ATTRS(N) decltype(paged_cold_quad<W,B>) paged_cold_quad<W,B>;
QUAD_INSTANCE(64,2,"paged_cold_quad_64_2")
QUAD_INSTANCE(64,3,"paged_cold_quad_64_3")
QUAD_INSTANCE(128,2,"paged_cold_quad_128_2")
QUAD_INSTANCE(128,3,"paged_cold_quad_128_3")
QUAD_INSTANCE(256,2,"paged_cold_quad_256_2")
QUAD_INSTANCE(256,3,"paged_cold_quad_256_3")
#undef QUAD_INSTANCE
#endif
#endif
