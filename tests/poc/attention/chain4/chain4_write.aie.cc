#include "chain4_exchange.aie.h"

extern "C" void chain4_write(float* state_buf, bfloat16* out) {
  using namespace spiral::poc::attention;
  using namespace spiral::poc::attention::chain4;
  write_output(reinterpret_cast<const State*>(state_buf), out);
}
