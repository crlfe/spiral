#include <aie_api/aie.hpp>

#ifndef FLOW_BAND_ELEMS
#define FLOW_BAND_ELEMS 4096
#endif

// Zero the float32 accumulator at the start of each col band.
extern "C" void flow_zero(float * restrict accum) {
    for (int i = 0; i < FLOW_BAND_ELEMS; i += 16) {
        aie::store_v(accum + i, aie::zeros<float, 16>());
    }
}
