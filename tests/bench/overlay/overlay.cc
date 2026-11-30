// Host harness for the program-memory overlay bench.
//
// Usage: overlay <mode> <work-dir> <reps>
//   mode = broadcast | blockwrite | control
//
// Every phase is one dispatch:
//   phase B: release slot A, write slot B while A executes, drain result A
//   phase A: release slot B, write slot A while B executes, drain result B
//
// The blocked writes are built by the Python driver.  This harness only loads
// the transaction, runs it, and reports dispatch time and the cycle stamps from
// the instrumented tile.

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<uint32_t> read_words(const std::string &path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f)
    throw std::runtime_error("cannot open " + path);
  size_t n = (size_t)f.tellg();
  f.seekg(0);
  std::vector<uint32_t> out(n / 4);
  f.read(reinterpret_cast<char *>(out.data()), (std::streamsize)out.size() * 4);
  return out;
}

struct Result {
  uint32_t tag = 0;
  uint32_t acc = 0;
};

Result parse_result(xrt::bo &bo) {
  bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  auto *p = bo.map<uint32_t *>();
  Result r;
  r.tag = p[0];
  r.acc = p[1];
  return r;
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 4) {
    std::printf("usage: %s <broadcast|blockwrite|control> <dir> <reps>\n",
                argv[0]);
    return 2;
  }
  const std::string mode = argv[1];
  const std::string dir = argv[2];
  const int reps = std::stoi(argv[3]);
  const bool broadcast = mode == "broadcast";
  const uint32_t kTagA = 0xA5A5;
  const uint32_t kTagB = 0xB6B6;

  auto init = read_words(dir + "/init.bin");
  auto verify = read_words(dir + "/verify.bin");
  std::vector<uint32_t> phase_b, phase_a, pkts_b, pkts_a;
  if (broadcast) {
    phase_b = phase_a = read_words(dir + "/insts.bin");
    pkts_b = read_words(dir + "/pkts_b.bin");
    pkts_a = read_words(dir + "/pkts_a.bin");
  } else {
    phase_b = read_words(dir + "/phase_b.bin");
    phase_a = read_words(dir + "/phase_a.bin");
  }

  auto device = xrt::device(0);
  auto xclbin = xrt::xclbin(dir + "/aie.xclbin");
  device.register_xclbin(xclbin);
  auto context = xrt::hw_context(device, xclbin.get_uuid(),
                                 xrt::hw_context::access_mode::exclusive);
  auto kernel = xrt::kernel(context, "MLIR_AIE");

  size_t max_instr = std::max(
      {init.size(), verify.size(), phase_b.size(), phase_a.size()});
  auto bo_instr = xrt::bo(device, max_instr * sizeof(uint32_t),
                          XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
  size_t max_pkts = std::max(pkts_b.size(), pkts_a.size());
  if (max_pkts == 0)
    max_pkts = 16;
  auto bo_pkts = xrt::bo(device, max_pkts * sizeof(uint32_t),
                         XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(3));
  auto bo_out_a = xrt::bo(device, 16 * sizeof(uint32_t),
                          XRT_BO_FLAGS_HOST_ONLY,
                          kernel.group_id(broadcast ? 4 : 3));
  auto bo_out_b = xrt::bo(device, 16 * sizeof(uint32_t),
                          XRT_BO_FLAGS_HOST_ONLY,
                          kernel.group_id(broadcast ? 4 : 3));

  auto dispatch = [&](const std::vector<uint32_t> &txn, bool out_b,
                      bool timed) -> double {
    std::memcpy(bo_instr.map<void *>(), txn.data(),
                txn.size() * sizeof(uint32_t));
    bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    auto r = xrt::run(kernel);
    r.set_arg(0, (uint32_t)3);
    r.set_arg(1, bo_instr);
    r.set_arg(2, (uint32_t)txn.size());
    if (broadcast) {
      r.set_arg(3, bo_pkts);
      r.set_arg(4, out_b ? bo_out_b : bo_out_a);
    } else {
      r.set_arg(3, out_b ? bo_out_b : bo_out_a);
    }
    auto t0 = std::chrono::steady_clock::now();
    r.start();
    ert_cmd_state st = r.wait();
    auto t1 = std::chrono::steady_clock::now();
    if (st != ERT_CMD_STATE_COMPLETED) {
      std::printf("dispatch did not complete (%d) in mode %s\n", (int)st,
                  mode.c_str());
      std::exit(3);
    }
    return timed ? std::chrono::duration<double, std::micro>(t1 - t0).count()
                 : 0.0;
  };

  auto load_phase = [&](bool out_b) {
    if (!broadcast)
      return;
    auto &pkts = out_b ? pkts_a : pkts_b;
    std::memcpy(bo_pkts.map<void *>(), pkts.data(),
                pkts.size() * sizeof(uint32_t));
    bo_pkts.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  };

  // Both slots must be valid before the first release.
  dispatch(init, false, false);

  // Warm up: one A phase and one B phase, checked but not timed.
  load_phase(false);
  dispatch(phase_b, false, false);
  Result warm_a = parse_result(bo_out_a);
  load_phase(true);
  dispatch(phase_a, true, false);
  Result warm_b = parse_result(bo_out_b);
  if (warm_a.tag != kTagA || warm_b.tag != kTagB) {
    std::printf("warmup tag mismatch: A %#x (want %#x), B %#x (want %#x)\n",
                warm_a.tag, kTagA, warm_b.tag, kTagB);
    return 4;
  }

  double total_a = 0, total_b = 0;
  double min_a = 1e30, min_b = 1e30;
  double max_a = 0, max_b = 0;
  for (int i = 0; i < reps; ++i) {
    load_phase(false);
    double ta = dispatch(phase_b, false, true);
    Result a = parse_result(bo_out_a);
    load_phase(true);
    double tb = dispatch(phase_a, true, true);
    Result b = parse_result(bo_out_b);
    if (a.tag != kTagA || b.tag != kTagB) {
      std::printf("iteration %d bad result: A tag %#x, B tag %#x\n", i, a.tag,
                  b.tag);
      return 5;
    }
    total_a += ta;
    total_b += tb;
    min_a = std::min(min_a, ta);
    min_b = std::min(min_b, tb);
    max_a = std::max(max_a, ta);
    max_b = std::max(max_b, tb);
  }

  dispatch(verify, false, false);

  double n = (double)reps;
  std::printf("mode %s reps %d\n", mode.c_str(), reps);
  std::printf("  A executes, B written: dispatch %.1f us "
              "(min %.1f max %.1f)\n",
              total_a / n, min_a, max_a);
  std::printf("  B executes, A written: dispatch %.1f us "
              "(min %.1f max %.1f)\n",
              total_b / n, min_b, max_b);
  std::printf("  verify: maskpolls passed\n");
  return 0;
}
