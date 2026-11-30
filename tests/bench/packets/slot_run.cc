// Host harness for the one-column packetized dataflow plus slot-control packet.
//
// The compiled runtime sequence takes weights, inputs, outputs and the control
// packet stream.  The appended maskpolls check the four-word scratch write in
// every compute tile; a poll failure shows up as a dispatch timeout.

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

} // namespace

int main(int argc, char **argv) {
  std::string dir = argc > 1 ? argv[1] : ".";
  auto instr = read_words(dir + "/insts_verify.bin");
  auto control = read_words(dir + "/control.bin");
  if (control.size() < 5)
    throw std::runtime_error("control.bin must hold at least five words");

  auto device = xrt::device(0);
  auto xclbin = xrt::xclbin(dir + "/aie.xclbin");
  device.register_xclbin(xclbin);
  auto context = xrt::hw_context(device, xclbin.get_uuid(),
                                 xrt::hw_context::access_mode::exclusive);
  auto kernel = xrt::kernel(context, "MLIR_AIE");

  auto bo_instr = xrt::bo(device, instr.size() * sizeof(uint32_t),
                          XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
  auto bo_w = xrt::bo(device, 16384 * sizeof(uint16_t),
                      XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(3));
  auto bo_x = xrt::bo(device, 2048 * sizeof(uint16_t),
                      XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(4));
  auto bo_y = xrt::bo(device, 16384 * sizeof(uint16_t),
                      XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(5));
  auto bo_c = xrt::bo(device, control.size() * sizeof(uint32_t),
                      XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(6));
  auto bo_e = xrt::bo(device, 8 * sizeof(uint32_t),
                      XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(7));

  std::memset(bo_w.map<void *>(), 0, 16384 * sizeof(uint16_t));
  std::memset(bo_x.map<void *>(), 0, 2048 * sizeof(uint16_t));
  std::memset(bo_y.map<void *>(), 0, 16384 * sizeof(uint16_t));
  std::memcpy(bo_c.map<void *>(), control.data(),
              control.size() * sizeof(uint32_t));
  std::memcpy(bo_instr.map<void *>(), instr.data(),
              instr.size() * sizeof(uint32_t));
  bo_w.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_x.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_y.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_c.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  std::memset(bo_e.map<void *>(), 0, 8 * sizeof(uint32_t));
  bo_e.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  auto run = xrt::run(kernel);
  run.set_arg(0, (uint32_t)3);
  run.set_arg(1, bo_instr);
  run.set_arg(2, (uint32_t)instr.size());
  run.set_arg(3, bo_w);
  run.set_arg(4, bo_x);
  run.set_arg(5, bo_y);
  run.set_arg(6, bo_c);
  run.set_arg(7, bo_e);
  auto t0 = std::chrono::steady_clock::now();
  run.start();
  ert_cmd_state st = run.wait();
  auto t1 = std::chrono::steady_clock::now();
  if (st != ERT_CMD_STATE_COMPLETED) {
    std::printf("dispatch did not complete (%d); a maskpoll failed\n", (int)st);
    return 2;
  }
  std::printf("dispatch completed in %.1f us; 16 maskpolls passed\n",
              std::chrono::duration<double, std::micro>(t1 - t0).count());
  return 0;
}
