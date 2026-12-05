#include "chain4_exchange.aie.h"

extern "C" void chain4_mid(float* state_buf) {
  using namespace spiral::poc::attention;
  using namespace spiral::poc::attention::chain4;
  auto* state = reinterpret_cast<State*>(state_buf);
  event0();
  recv_merge(state);
  send_state(state);
  event1();
}
