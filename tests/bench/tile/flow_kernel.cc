#include <aie_api/aie.hpp>

#ifndef FLOW_OUTPUT_SLICE_ELEMS
#define FLOW_OUTPUT_SLICE_ELEMS 0
#endif

#ifndef FLOW_CONFIG_LEN
#define FLOW_CONFIG_LEN 16
#endif

extern "C" void flow_kernel(
    const bfloat16 * restrict weights,
    const bfloat16 * restrict inputs,
    bfloat16 * restrict outputs,
    int col_tile,
    const int32_t * config
) {
    // TODO: verify that each tile sees its weights and inputs.
    bfloat16 *tile = outputs + col_tile * FLOW_OUTPUT_SLICE_ELEMS;
    (void)weights;
    (void)inputs;
    (void)tile;
    (void)config;
}
