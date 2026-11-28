#include <aie_api/aie.hpp>

#ifndef FLOW_BAND_ELEMS
#define FLOW_BAND_ELEMS 4096
#endif

// Convert the whole float32 accumulator to the bf16 transport object. This is
// the only rounding point on the write path.
extern "C" void flow_write(
    const float * restrict accum,
    bfloat16 * restrict outputs,
    const int32_t * config
) {
    (void)config;
    for (int i = 0; i < FLOW_BAND_ELEMS; i += 16) {
        aie::accum<accfloat, 16> value;
        value.from_vector(aie::load_v<16>(accum + i));
        aie::store_v(outputs + i, value.to_vector<bfloat16>());
    }
}
