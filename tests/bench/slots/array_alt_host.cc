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

static std::vector<uint32_t> rd(const std::string& p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error(p);
  size_t n = f.tellg(); f.seekg(0);
  std::vector<uint32_t> o(n / 4); f.read((char*)o.data(), o.size() * 4);
  return o;
}

static std::vector<uint8_t> rb(const std::string& p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error(p);
  size_t n = f.tellg(); f.seekg(0);
  std::vector<uint8_t> o(n); f.read((char*)o.data(), n);
  return o;
}

int main(int argc, char** argv) {
  std::string d = argc > 1 ? argv[1] : ".";
  int cols = argc > 2 ? std::stoi(argv[2]) : 8;
  int group_elems = argc > 3 ? std::stoi(argv[3]) : 256;
  int reps = argc > 4 ? std::stoi(argv[4]) : 1;
  auto ins = rd(d + "/insts.bin");
  auto w = rb(d + "/weights.bin");
  auto x = rb(d + "/inputs.bin");
  auto dev = xrt::device(0);
  auto xb = xrt::xclbin(d + "/aie.xclbin");
  dev.register_xclbin(xb);
  auto ctx = xrt::hw_context(dev, xb.get_uuid(),
                             xrt::hw_context::access_mode::exclusive);
  auto k = xrt::kernel(ctx, "MLIR_AIE");
  auto bi = xrt::bo(dev, ins.size() * 4, XCL_BO_FLAGS_CACHEABLE,
                    k.group_id(1));
  auto bw = xrt::bo(dev, w.size(), XRT_BO_FLAGS_HOST_ONLY, k.group_id(3));
  auto bx = xrt::bo(dev, x.size(), XRT_BO_FLAGS_HOST_ONLY, k.group_id(4));
  size_t out_bytes = (size_t)cols * 4 * group_elems * 4;
  auto by = xrt::bo(dev, out_bytes, XRT_BO_FLAGS_HOST_ONLY, k.group_id(5));
  memcpy(bi.map<void*>(), ins.data(), ins.size() * 4);
  memcpy(bw.map<void*>(), w.data(), w.size());
  memcpy(bx.map<void*>(), x.data(), x.size());
  memset(by.map<void*>(), 0, out_bytes);

  std::vector<xrt::bo> ctrl;
  std::vector<std::vector<uint8_t>> blobs;
  ctrl.reserve(cols);
  blobs.reserve(cols);
  for (int c = 0; c < cols; ++c) {
    blobs.push_back(rb(d + "/ctrl" + std::to_string(c) + ".bin"));
    ctrl.emplace_back(dev, blobs.back().size(), XRT_BO_FLAGS_HOST_ONLY,
                      k.group_id(6 + c));
    memcpy(ctrl.back().map<void*>(), blobs.back().data(),
           blobs.back().size());
    ctrl.back().sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }
  bi.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bw.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  bx.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  by.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  auto run_once = [&]() -> bool {
    auto r = xrt::run(k);
    r.set_arg(0, (uint32_t)3);
    r.set_arg(1, bi);
    r.set_arg(2, (uint32_t)ins.size());
    r.set_arg(3, bw);
    r.set_arg(4, bx);
    r.set_arg(5, by);
    for (int c = 0; c < cols; ++c) r.set_arg(6 + c, ctrl[c]);
    r.start();
    auto st = r.wait();
    if (st != ERT_CMD_STATE_COMPLETED) {
      printf("state %d\n", (int)st);
    }
    return st == ERT_CMD_STATE_COMPLETED;
  };

  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < reps; ++i) {
    if (!run_once()) {
      printf("dispatch failed at rep %d\n", i);
      return 2;
    }
  }
  auto t1 = std::chrono::steady_clock::now();
  double secs =
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count()
      / 1000000.0;
  printf("reps %d in %.3f s (%.3f ms/dispatch)\n", reps, secs,
         reps ? 1000.0 * secs / reps : 0.0);
  by.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  std::ofstream(d + "/out.bin", std::ios::binary)
      .write((char*)by.map<void*>(), out_bytes);
  return 0;
}
