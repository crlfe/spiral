// Resident overlay worker for the 8 KiB fixed + 2 x 4 KiB slot bench.
//
// The resident code stays below 0x22000.  It calls a slot image at a fixed
// absolute address.  The instrumented variant writes the slot result into the
// DM buffer that MLIR drains; the silent variant writes the same words to its
// local buffer but has no output DMA.

#include <stdint.h>

#ifndef STAGE_ITERS
#define STAGE_ITERS 4096
#endif

#ifndef SLOT_A_BASE
#define SLOT_A_BASE 0x22000
#endif

#ifndef SLOT_B_BASE
#define SLOT_B_BASE 0x23000
#endif

#define DEFINE_STAGE(name, base)                                             \
  extern "C" __attribute__((noinline)) void name(int32_t *buf) {             \
    reinterpret_cast<void (*)(volatile uint32_t *, uint32_t)>(base)(          \
        reinterpret_cast<volatile uint32_t *>(buf), (uint32_t)STAGE_ITERS);  \
  }

DEFINE_STAGE(stage_a_io, SLOT_A_BASE)
DEFINE_STAGE(stage_b_io, SLOT_B_BASE)
DEFINE_STAGE(stage_a_silent, SLOT_A_BASE)
DEFINE_STAGE(stage_b_silent, SLOT_B_BASE)
