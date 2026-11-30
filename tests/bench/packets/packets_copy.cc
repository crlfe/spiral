#include <aie_api/aie.hpp>

#ifndef PACKETS_COPY_ELEMS
#define PACKETS_COPY_ELEMS 2048
#endif

// Copy the packetized input object into the output object.  This is the
// functional stage-3 probe: it exercises the packet-switched input path and the
// MemTile fan-out without pretending to be a matmul.
extern "C" void packets_copy(
    const bfloat16 * restrict input,
    bfloat16 * restrict output
) {
    for (int i = 0; i < PACKETS_COPY_ELEMS; i += 16) {
        aie::store_v(output + i, aie::load_v<16>(input + i));
    }
}
