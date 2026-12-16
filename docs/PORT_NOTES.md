# Seppia v0.7.0 → NVIDIA Orin（aarch64 / sm_87 / CUDA 12.2 Toolkit + 12.1 Tegra 驱动）移植说明

- 基线：`sfumato-ai/seppia` @ `5a16f30ea1283d79c73bee2e6a9912b8678172a8`（`v0.7.0`）
- 补丁：`patches/seppia-orin-sm87.patch`（`git diff` 格式）
- 应用：在基线源码根目录执行 `git apply patches/seppia-orin-sm87.patch`

## 1. 相对 v0.6.4 的核心升级与移植改动

上游 `v0.7.0` 原生引入了针对 Qwen4 架构的关键优化，本分支在合并这些升级的同时完整保留并适配了 Orin `sm_87` 与统一内存补丁：

1. **PLE 块级缓存 + 批量 `O_DIRECT`（彻底解决 4 KB 页缓存颠簸）**：
   - `v0.6.4` 下使用 `SEPPIA_PLE_BUFFERED=1`（`mmap + MADV_RANDOM`）时，每次 88~1408B 的 PLE 表查行都会占用完整 4 KB OS 页缓存；当主机运行在 `Swift-Qwen4-35B-A3B-LiberShift-MACaQ-R-Q4_K_S.gguf`（13.11 GiB `Q5_0` PLE）且可用内存仅 1~2 GiB 时，Linux 页缓存持续驱逐触发大量 `pgmajfault`。
   - `v0.7.0` 提供原生 `--ple-io direct` + `--ple-cache 256M`（`PleHostTable::RamCache`，292 万级精确行槽位，并用批量异步 `O_DIRECT` + `io_uring`/coalesced read 回填），配合 `load.cpp` 在 `cuda::is_integrated()` 下跳过 13.11 GiB UVA `try_pin`，实测热命中磁盘读降为 0、冷启动亦稳定提速；且相比 `1024M`，`256M` 可避免 `Q4_K_S` 在 192K 长上下文下触发 `RamCache` 延迟缺页吃光物理内存。
2. **MoE `s8tc` INT8 Tensor Core + `w8a8_gemm` 预填充**：
   - 上游在 `sm_80+` 上启用了零额外显存的 `16x256` `s8tc` INT8 MoE 权重重排（`Q4_K_S` 模型中占 2/3 权重的 `gate+up` 专家使用 `Q4_K`，在 `v0.7.0` 直接走 `moe_mma=ON` `s8tc` 路径；`down` 专家 `Q5_K` 走优化后的 `down_kquant`）。
   - 预填充线性层启用 `w8a8_gemm`（`dense=int8`、`m >= 128` 跳过 BF16 反量化与 cuBLASLt），4K prompt 预填充吞吐从 `1,449.9 tok/s` 提升至 `2,037.8 tok/s`（`+40.5%`）。
3. **Ubuntu 20.04 (`glibc 2.31`) + `g++-12` + `nvcc 12.2` 兼容修复**：
   - `include/seppia/{weights,kv,draft,gpu,edit,engine}.h` & `src/models/common/model.h`：`std::to_array` → `std::array<T, N>{{...}}`（修复 `nvcc 12.2` EDG 前端常量求值报错）。
   - `src/core/os/fs.cpp`：针对 Ubuntu 20.04 5.4 内核头文件缺失 `IORING_OP_READ`（Linux 5.6 新增，枚举值为 `22`）提供编译期条件回退，确保 `DirectUring` 在 5.15 Tegra 运行时内核正常编译与工作。
   - `src/core/perf.cpp`、`src/cli/doctor.h`、`CMakeLists.txt`：`__has_include(<format>)` 回退到已内置的 `<spdlog/fmt/fmt.h>`（GCC 12 libstdc++ 尚无 `<format>`）。
   - `src/core/memory.{h,cpp}`、`src/core/heap.cpp`、`src/engine/live.cpp`、`src/tier/make.cpp`、`src/models/qwen4/load.cpp`：保留全部 Tegra `cuda::is_integrated()` 统一内存非 VMM 回退、`MemAvailable` 空闲统计、零 `pin_budget` 防重复计账与 `tier` 保护。

## 2. 实机部署调优参数（`Q4_K_S` + `256K kv=seal4` + Vision）

| 优化项 | 参数 / 配置 | 作用 |
|---|---|---|
| PLE I/O 与缓存 | `--ple-io direct --ple-cache 256M` | 禁用 4 KB OS 页缓存抖动，256 MiB (~292 万槽位) 缓存热词汇行，192K 极限下仍稳留 `1,898 MiB` 空闲内存（避免 `1024M` 在长上下文触发缺页耗尽） |
| MTP 置信阈值调优 | `--drafter mtp --draft-tokens 6 --min-confidence 0.75` | `tau=0.75` 在低置信中文 token 上提前止损、缩小 verify 批次宽度（16 SM 下延迟大幅降低），同时保持代码片段长投机步数 |
| 视觉投影量化 | `--quant kv=seal4,vision=int4` | 保留视觉能力（`has_vision=true`）并节省视觉权重统一内存占用 |
| libc 分配器调优 | `MALLOC_ARENA_MAX=2` `MALLOC_MMAP_THRESHOLD_=131072` | 减少多线程 arena 碎片并让 `>=128 KB` 临时预填充/分词块立即 `munmap` 归还 OS，防止 `[heap]` 滞留 |
| 块设备调度器 | `echo none > /sys/block/vblkdev54/queue/scheduler` | 对虚拟块设备上的 `O_DIRECT` 小随机读关闭冗余 I/O 队列调度 |

## 3. 从源码复现编译

见 [`.github/workflows/build-orin.yml`](../.github/workflows/build-orin.yml) 或在 `nvidia/cuda:12.2.2-devel-ubuntu20.04`（ARM64，含 `g++-12`、CMake >= 3.28、Ninja）中执行：

```bash
git clone https://github.com/sfumato-ai/seppia.git
cd seppia
git checkout 5a16f30ea1283d79c73bee2e6a9912b8678172a8
git apply /path/to/patches/seppia-orin-sm87.patch

cmake --preset orin \
  -DCMAKE_C_COMPILER=gcc-12 \
  -DCMAKE_CXX_COMPILER=g++-12 \
  -DCMAKE_CUDA_HOST_COMPILER=g++-12 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.2/bin/nvcc
cmake --build --preset orin --target seppia -j"$(nproc)"
```
