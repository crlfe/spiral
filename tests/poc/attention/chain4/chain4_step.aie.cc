#include "chain4_exchange.aie.h"

// Mode bits shared with the host config.
static constexpr int kFromLeft = 1;
static constexpr int kToRight = 2;
static constexpr int kWrite = 4;

extern "C" void chain4_step(float* state_buf, const int32_t* config) {
  using namespace spiral::poc::attention;
  using namespace spiral::poc::attention::chain4;
  auto* state = reinterpret_cast<State*>(state_buf);
  const int mode = config[0];
#ifndef ATTN_DISABLE_EVENTS
  event0();
#endif
  if (mode & kFromLeft) {
    recv_merge(state);
  }
  if (mode & kToRight) {
    send_state(state);
  }
#ifndef ATTN_DISABLE_EVENTS
  event1();
#endif
}
