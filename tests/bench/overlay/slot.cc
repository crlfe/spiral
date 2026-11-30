// Synthetic 4 KiB program-memory slot for the overlay bench.
//
// The driver links this function at SLOT_A or SLOT_B and pads the resulting
// .text to 4096 bytes.  The loop is deliberately a long dependent chain so the
// core keeps fetching from the slot for the whole workload; `iters` comes from
// the resident wrapper, so the same image can be run for different durations.

#include <stdint.h>

#ifndef SLOT_TAG
#define SLOT_TAG 0xA5A5
#endif

extern "C" __attribute__((section(".text.slot_entry"), noinline)) void
slot_entry(volatile uint32_t *io, uint32_t iters) {
  uint32_t a = (uint32_t)SLOT_TAG ^ io[1];

  for (uint32_t i = 0; i < iters; ++i) {
    /* SLOT_BODY */
  }

  io[0] = SLOT_TAG;
  io[1] = a;
}
