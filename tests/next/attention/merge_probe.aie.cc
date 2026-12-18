#include <stdint.h>
#include <aie_api/aie.hpp>

#ifndef ATTN_HEAD_DIM
#define ATTN_HEAD_DIM 256
#endif

namespace {
constexpr int kHeadDim = ATTN_HEAD_DIM;
constexpr int kLane = 16;

static __attribute__((noinline)) float fast_exp(float x) {
  if (x < -20.0f) return 0.0f;
  const float y = x * 1.4426950408889634f;
  int n = static_cast<int>(y);
  float f = y - static_cast<float>(n);
  if (f < 0.0f) {
    f += 1.0f;
    --n;
  }
  const float p = 1.0f + f * (0.6931471805599453f +
      f * (0.2402265069591007f +
      f * (0.05550410866482158f +
      f * (0.009618129107628477f + f * 0.0013333558146428443f))));
  union { float f32; uint32_t u32; } scale;
  scale.u32 = static_cast<uint32_t>(n + 127) << 23;
  return p * scale.f32;
}
}  // namespace

#ifdef MERGE_INIT
extern "C" void decode_merge_init(float* state, int32_t tile) {
  state[0] = static_cast<float>(tile);
  state[1] = 1.0f;
  #pragma unroll 1
  for (int d = 0; d < kHeadDim; ++d) {
    state[16 + d] = static_cast<float>(tile + 1);
  }
}
#endif

#ifdef MERGE_SEND
extern "C" void decode_merge_send(const float* state) {
  aie::vector<float, 16> header = aie::broadcast<float, 16>(0.0f);
  header[0] = state[0];
  header[1] = state[1];
  put_mcd(header);
  #pragma unroll 1
  for (int d = 0; d < kHeadDim; d += kLane) {
    put_mcd(aie::load_v<kLane>(state + 16 + d));
  }
}
#endif

#ifdef MERGE_RECV
extern "C" void decode_merge_recv(float* state) {
  const auto header = get_scd_v16float();
  const float m_in = header[0];
  const float l_in = header[1];
  const bool local_wins = state[0] >= m_in;
  const float m_new = local_wins ? state[0] : m_in;
  const float diff = local_wins ? (m_in - state[0]) : (state[0] - m_in);
  const float corr = fast_exp(diff);
  const float c_local = local_wins ? 1.0f : corr;
  const float c_in = local_wins ? corr : 1.0f;
  state[1] = state[1] * c_local + l_in * c_in;
  state[0] = m_new;
  #pragma unroll 1
  for (int d = 0; d < kHeadDim; d += kLane) {
    const aie::vector<float, 16> incoming = get_scd_v16float();
    const aie::vector<float, 16> acc =
        aie::load_v<16>(state + 16 + d);
    const aie::vector<float, 16> merged = aie::add(
        aie::mul(acc, c_local), aie::mul(incoming, c_in));
    aie::store_v(state + 16 + d, merged);
  }
}
#endif

#ifdef MERGE_WRITE
extern "C" void decode_merge_write(const float* state, bfloat16* out) {
  const float inv = 1.0f / state[1];
  #pragma unroll 1
  for (int d = 0; d < kHeadDim; d += 16) {
    const aie::vector<float, 16> invv =
        aie::broadcast<float, 16>(inv);
    const aie::vector<float, 16> acc =
        aie::load_v<16>(state + 16 + d);
    const auto scaled = aie::mul(acc, invv);
    aie::store_v(out + d, scaled.template to_vector<bfloat16>());
  }
}
#endif
