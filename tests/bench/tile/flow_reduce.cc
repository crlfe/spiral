#include <aie_api/aie.hpp>

#ifndef FLOW_BAND_ELEMS
#define FLOW_BAND_ELEMS 4096
#endif
#ifndef FLOW_CFG_MODE
#define FLOW_CFG_MODE 3
#endif
#ifndef FLOW_MODE_REDUCE_FROM_LEFT
#define FLOW_MODE_REDUCE_FROM_LEFT (1 << 0)
#endif
#ifndef FLOW_MODE_REDUCE_TO_RIGHT
#define FLOW_MODE_REDUCE_TO_RIGHT (1 << 1)
#endif

// One cascade pass for the whole col band. The payload is float32, 16 lanes per
// transfer, so a chain sums exactly; only the bf16 store rounds.
//
// A chain start does nothing. A middle tile reads the west partial sum into its
// accumulator, then forwards the total east. A chain end only reads.
extern "C" void flow_reduce(float * restrict accum, const int32_t * config) {
    const uint32_t mode = static_cast<uint32_t>(config[FLOW_CFG_MODE]);
    if (mode & FLOW_MODE_REDUCE_FROM_LEFT) {
        for (int i = 0; i < FLOW_BAND_ELEMS; i += 16) {
            aie::vector<float, 16> incoming = get_scd_v16float();
            aie::store_v(
                accum + i, aie::add(aie::load_v<16>(accum + i), incoming)
            );
        }
    }
    if (mode & FLOW_MODE_REDUCE_TO_RIGHT) {
        for (int i = 0; i < FLOW_BAND_ELEMS; i += 16) {
            put_mcd(aie::load_v<16>(accum + i));
        }
    }
}
