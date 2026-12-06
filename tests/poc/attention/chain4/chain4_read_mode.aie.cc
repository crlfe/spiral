#include <stdint.h>

#include <aie_api/aie.hpp>

// The first object of the column input stream is the config prelude.  Copy
// its mode word into the per-tile config buffer; the four computes in the
// group share the same object.
extern "C" void chain4_read_mode(const bfloat16* cfg, int32_t* mode) {
  *mode = *reinterpret_cast<const int32_t*>(cfg);
}
