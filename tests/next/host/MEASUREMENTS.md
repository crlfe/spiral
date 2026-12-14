> Role: record. Measured 2026-12-14. History: `git log -- tests/next/host/MEASUREMENTS.md`.

# Next host runner measurements

Measured with `python tests/next/host/run.py` on the attached NPU. The test
builds the 1x1 and 8x4 designs, runs one and three K-step waves, and submits two
train tickets in flight.

## Build

| case           | format | groups | computes | bands | waves | idle groups |
| :------------- | :----- | -----: | -------: | ----: | ----: | ----------: |
| Q4_0 bring-up  | q4_0   |      1 |        1 |     4 |     1 |           0 |
| Q4_0 8x4       | q4_0   |      8 |        4 |     2 |     3 |           1 |
| Q4_0 E2B shape | q4_0   |      8 |        4 |     2 |    24 |           4 |
| Q6_K bring-up  | q6_k   |      1 |        1 |     4 |     1 |           0 |
| Q6_K 8x4       | q6_k   |      8 |        4 |     2 |     3 |           1 |

The Q4_0 build uses 576-byte split objects and 512-byte input objects. Q6_K
uses 3392-byte split objects and 2048-byte input objects. The 8x4 cases idle the
last group.

The measured xclbin hashes were `31a1ac592018` (Q4 1x1), `9f0e5322baca` (Q4
8x4 and E2B shape), `2971c052720d` (Q6 1x1), and `0a53e5c2e2ad` (Q6 8x4). The
E2B shape is a 1536x512 Q4_0 matmul: 24 reduction waves, four active groups, two
bands, and four idle groups. The first ticket of that run took 3897.9 us; the
steady value above is the second ticket.

## Wall time

Steady submission, second sequential ticket. Times include host buffer upload,
command build, start, wait, and output sync; they are not kernel-only.

| case              | total (us) | wait (us) | upload (us) | start (us) |
| :---------------- | ---------: | --------: | ----------: | ---------: |
| Q4_0 1x1          |       62.7 |      56.7 |         0.9 |        4.2 |
| Q4_0 8x4, 3 waves |      192.6 |     180.8 |         4.8 |        3.4 |
| Q4_0 E2B 24 waves |      799.6 |     720.7 |        45.9 |        8.7 |
| Q6_K 1x1          |       80.4 |      72.7 |         1.3 |        5.4 |
| Q6_K 8x4, 3 waves |      204.8 |     175.9 |        15.1 |        7.0 |

The first ticket in each process is slower because it pays device wake and
first dispatch; those values are in the test log and are not repeated here.

## Kernel size

| kernel    | `.text` (bytes) | worker stack (bytes) |
| :-------- | --------------: | -------------------: |
| Q4_0 tile |            2400 |                 8192 |
| Q6_K tile |            3600 |                 8192 |

No cycle counter or weights/cycle figure is recorded yet. The test measures
wall time only; the numbers above must not be converted to cycles with a
nominal clock.
