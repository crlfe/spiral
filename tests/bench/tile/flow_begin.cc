#include <aie_api/aie.hpp>

#ifndef FLOW_CONFIG_LEN
#define FLOW_CONFIG_LEN 16
#endif

extern "C" void flow_begin(
    const bfloat16 * config_in,
    int32_t * config_out
) {
    const int32_t *words = reinterpret_cast<const int32_t *>(config_in);
    for (int i = 0; i < FLOW_CONFIG_LEN; ++i) {
        config_out[i] = words[i];
    }
}
