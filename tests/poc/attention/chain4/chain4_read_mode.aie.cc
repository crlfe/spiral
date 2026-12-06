#include <stdint.h>

#include <aie_api/aie.hpp>

// The first object of the column input stream is the config prelude.  The
// first word is the chain mode; words 1-4 are the valid key counts for the
// four query rows.  Copy them into the per-tile config buffer; the four
// computes in the group share the same object.
extern "C" void chain4_read_mode(const bfloat16* cfg, int32_t* out) {
  const int32_t* src = reinterpret_cast<const int32_t*>(cfg);
  for (int i = 0; i < 8; ++i) {
    out[i] = src[i];
  }
}
