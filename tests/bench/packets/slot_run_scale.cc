// Host harness for the eight-column dataflow with one control stream per shim.

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

static std::vector<uint32_t> rd(const std::string &p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open " + p);
  size_t n = (size_t)f.tellg();
  f.seekg(0);
  std::vector<uint32_t> o(n / 4);
  f.read(reinterpret_cast<char *>(o.data()), (std::streamsize)o.size() * 4);
  return o;
}

int main(int argc, char **argv) {
  std::string dir = argc > 1 ? argv[1] : ".";
  constexpr int kCols = 8;
  constexpr size_t kWeightBytes = 8 * 16384 * 2;  // 8 columns x 16K bf16
  constexpr size_t kInputBytes = 8 * 2048 * 2;    // 8 columns x 2K bf16
  constexpr size_t kOutputBytes = 8 * 16384 * 2;
  auto instr = rd(dir + "/insts_verify.bin");
  auto control = rd(dir + "/control.bin");
  if (control.size() != 6)
    throw std::runtime_error("control.bin must hold six words");

  auto device = xrt::device(0);
  auto xclbin = xrt::xclbin(dir + "/aie.xclbin");
  device.register_xclbin(xclbin);
  auto context = xrt::hw_context(device, xclbin.get_uuid(),
                                 xrt::hw_context::access_mode::exclusive);
  auto kernel = xrt::kernel(context, "MLIR_AIE");

  auto bo_instr = xrt::bo(device, instr.size() * 4,
                          XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
  auto bo_w = xrt::bo(device, kWeightBytes, XRT_BO_FLAGS_HOST_ONLY,
                      kernel.group_id(3));
  auto bo_x = xrt::bo(device, kInputBytes, XRT_BO_FLAGS_HOST_ONLY,
                      kernel.group_id(4));
  auto bo_y = xrt::bo(device, kOutputBytes, XRT_BO_FLAGS_HOST_ONLY,
                      kernel.group_id(5));
  std::vector<xrt::bo> bo_c;
  for (int c = 0; c < kCols; ++c)
    bo_c.emplace_back(device, 6 * 4, XRT_BO_FLAGS_HOST_ONLY,
                      kernel.group_id(6 + c));

  std::memset(bo_w.map<void *>(), 0, kWeightBytes);
  std::memset(bo_x.map<void *>(), 0, kInputBytes);
  std::memset(bo_y.map<void *>(), 0, kOutputBytes);
  std::memcpy(bo_instr.map<void *>(), instr.data(), instr.size() * 4);
  bo_w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_x.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  for (auto &b : bo_c) {
    std::memcpy(b.map<void *>(), control.data(), control.size() * 4);
    b.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }
  bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  auto run = xrt::run(kernel);
  run.set_arg(0, (uint32_t)3);
  run.set_arg(1, bo_instr);
  run.set_arg(2, (uint32_t)instr.size());
  run.set_arg(3, bo_w);
  run.set_arg(4, bo_x);
  run.set_arg(5, bo_y);
  for (int c = 0; c < kCols; ++c)
    run.set_arg(6 + c, bo_c[c]);

  auto t0 = std::chrono::steady_clock::now();
  run.start();
  ert_cmd_state st = run.wait();
  auto t1 = std::chrono::steady_clock::now();
  if (st != ERT_CMD_STATE_COMPLETED) {
    std::printf("dispatch did not complete (%d); a maskpoll failed\n", (int)st);
    return 2;
  }
  std::printf("dispatch completed in %.1f us; 128 maskpolls passed\n",
              std::chrono::duration<double, std::micro>(t1 - t0).count());
  return 0;
}
