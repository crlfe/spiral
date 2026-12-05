#include "chain4_exchange.aie.h"

extern "C" void chain4_start(float* state_buf) {
  using namespace spiral::poc::attention;
  using namespace spiral::poc::attention::chain4;
  event0();
  send_state(reinterpret_cast<const State*>(state_buf));
  event1();
}
