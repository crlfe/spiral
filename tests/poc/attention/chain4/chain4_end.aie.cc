#include "chain4_exchange.aie.h"

extern "C" void chain4_end(float* state_buf, bfloat16* out) {
  using namespace spiral::poc::attention;
  using namespace spiral::poc::attention::chain4;
  auto* state = reinterpret_cast<State*>(state_buf);
  event0();
  recv_merge(state);
  write_output(state, out);
  event1();
}
