#include <aie_api/aie.hpp>

#ifndef FLOW_SLICE_ELEMS
#define FLOW_SLICE_ELEMS 4096
#endif

// Toy accumulate step: each call adds one unit to this col tile's slice of the
// float32 accumulator. The real kernel would run the 256x16 mmul here and add
// its result into the same slice.
extern "C" void flow_accum(
    const bfloat16 * restrict weights,
    const bfloat16 * restrict inputs,
    float * restrict accum,
    int col_tile,
    const int32_t * config
) {
    (void)weights;
    (void)inputs;
    (void)config;
    float *tile = accum + col_tile * FLOW_SLICE_ELEMS;
    aie::vector<float, 16> one = aie::broadcast<float, 16>(1.0f);
    for (int i = 0; i < FLOW_SLICE_ELEMS; i += 16) {
        aie::store_v(tile + i, aie::add(aie::load_v<16>(tile + i), one));
    }
}
