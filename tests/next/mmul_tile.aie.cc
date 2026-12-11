#include <aie_api/aie.hpp>
#include <aie_api/utils.hpp>
#include <stdint.h>

#ifndef MMUL_TILE_COLUMNS
#define MMUL_TILE_COLUMNS 16
#endif

#ifndef MMUL_TILE_VARIANT
#define MMUL_TILE_VARIANT 2
#endif

#ifndef MMUL_TILE_EARLY_RETURN
#define MMUL_TILE_EARLY_RETURN 0
#endif

extern "C" void mmul_tile(
    const int32_t *act,
    const int32_t *weights,
    float *accum,
    int32_t object_index,
    int32_t object_offset,
    int32_t tile_rows,
    int32_t tile_elems,
    int32_t tile_stride,
    int32_t tiles_per_object,
    int32_t row_tiles,
    int32_t col_tiles
) {
#if MMUL_TILE_EARLY_RETURN
    (void)act;
    (void)weights;
    (void)accum;
    (void)object_index;
    (void)object_offset;
    (void)tile_rows;
    (void)tile_elems;
    (void)tile_stride;
    (void)tiles_per_object;
    (void)row_tiles;
    (void)col_tiles;
    return;
#endif

    const bfloat16 *a = reinterpret_cast<const bfloat16 *>(act);
    const bfloat16 *w = reinterpret_cast<const bfloat16 *>(weights);
    int first_tile = (object_index + object_offset) * tiles_per_object;
    for (int slot = 0; slot < tiles_per_object; ++slot) {
        int tile_index = first_tile + slot;
        if (tile_index >= row_tiles * col_tiles) break;
        int row_tile = tile_index / col_tiles;
        int col_tile = tile_index % col_tiles;
        const bfloat16 *tile = w + slot * tile_stride;
        const bfloat16 *row = a + row_tile * tile_rows;
        float *dst = accum + col_tile * MMUL_TILE_COLUMNS;

#if MMUL_TILE_VARIANT == 0
        auto acc = aie::load_v<MMUL_TILE_COLUMNS>(dst);
        for (int r = 0; r < tile_rows; ++r) {
            int idx = (r * MMUL_TILE_COLUMNS) % tile_elems;
            auto weights_v = aie::load_v<MMUL_TILE_COLUMNS>(tile + idx);
            auto product = aie::mul(weights_v, row[r]);
            acc = aie::add(acc, product.to_vector<float>());
        }
        aie::store_v(dst, acc);
#else
        auto mac_row = [&](int r, aie::vector<float, MMUL_TILE_COLUMNS> acc) {
            int idx = (r * MMUL_TILE_COLUMNS) % tile_elems;
            auto weights_v = aie::load_v<MMUL_TILE_COLUMNS>(tile + idx);
            auto product = aie::mul(weights_v, row[r]);
            return aie::add(acc, product.to_vector<float>());
        };
        auto acc0 = aie::load_v<MMUL_TILE_COLUMNS>(dst);
        auto acc1 = aie::zeros<float, MMUL_TILE_COLUMNS>();
        auto acc2 = aie::zeros<float, MMUL_TILE_COLUMNS>();
        auto acc3 = aie::zeros<float, MMUL_TILE_COLUMNS>();

#if MMUL_TILE_VARIANT == 1
        int r = 0;
        for (; r + 3 < tile_rows; r += 4) {
            acc0 = mac_row(r + 0, acc0);
            acc1 = mac_row(r + 1, acc1);
            acc2 = mac_row(r + 2, acc2);
            acc3 = mac_row(r + 3, acc3);
        }
        for (; r < tile_rows; ++r) {
            acc0 = mac_row(r, acc0);
        }
#else
        const int groups = tile_rows / 4;
        aie::pipelined_loop<4>(groups, [&](auto group) __aie_inline {
            const int r = static_cast<int>(group) * 4;
            acc0 = mac_row(r + 0, acc0);
            acc1 = mac_row(r + 1, acc1);
            acc2 = mac_row(r + 2, acc2);
            acc3 = mac_row(r + 3, acc3);
        });
        for (int r = groups * 4; r < tile_rows; ++r) {
            acc0 = mac_row(r, acc0);
        }
#endif

        auto sum01 = aie::add(acc0, acc1);
        auto sum23 = aie::add(acc2, acc3);
        aie::store_v(dst, aie::add(sum01, sum23));
#endif
    }
}
