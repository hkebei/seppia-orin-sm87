# seppia-orin-sm87: Seppia v0.7.0 Port for NVIDIA Orin (`aarch64 / sm_87 / CUDA 12.2 / Unified Memory`)

将上游 [`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia)（`v0.7.0` @ [`5a16f30`](https://github.com/sfumato-ai/seppia/commit/5a16f30ea1283d79c73bee2e6a9912b8678172a8)，含 PR #232 MTP scratch 溢出修复）移植并实机调优至 **NVIDIA Orin (`Tegra234 / sm_87`，16 SMs，32 GB 统一内存 `28.73 GiB`，Ubuntu 20.04 `glibc 2.31`，驱动 CUDA 12.1 + 运行时 CUDA 12.2)**。

在 28.73 GiB 统一内存 Orin 上，通过 **`O_DIRECT` + `PleHostTable::RamCache`**、**`s8tc_16x256` INT8 Tensor Core MoE (`moe_mma=ON`)** 与 **`w8a8_gemm` 预填充**，同时兼顾高并发响应与 `192K+` 满长上下文稳定性：

- **`UD-IQ4_XS`（`10.73 GiB` 磁盘 PLE + `vision=int4/int8` + `DFlash2-Agent` + `--ple-cache 512mb` + `MALLOC_MMAP_THRESHOLD_=131072`）**：
  - 4 题加权解码（`temp=0, seed=42`）：Cold **`58.48 → 81.66 tok/s`（`+39.6%`）**，Warm **`75.33 → 91.40 tok/s`（`+21.3%`）**（Python **`133.24`** / Agent JSON **`133.52`** / Math **`87.05`** / 中文 **`57.55 tok/s`**，零中文倒退）；
  - 长上下文 `64K / 192K` Prefill **`1,775.8 / 1,657.3 tok/s`**（TTFT `-20.7% ~ -23.4%`），Decode **`100.8 / 100.4 tok/s`**（192K 续写复用可达 **`115.19 tok/s`**），双针大海捞针 **PASS**；叠加 `MALLOC_ARENA_MAX=2` + `MALLOC_MMAP_THRESHOLD_=131072` 后单 192K 最低 `MemAvailable = 1,973.4 MiB`（`64K+192K` 连续双长文 `1,757–1,772 MiB`）；`vision=int4` 较 `int8` 再省 **`+145 MiB`** 可用内存且 OCR 测试 5/5 逐字一致。
- **`Swift-Qwen4-35B-A3B-LiberShift-MACaQ-R-Q4_K_S`（`13.11 GiB Q5_0` 磁盘 PLE + `vision=int4` + 内置 MTP `tau=0.75` + `--ple-cache 256M`）**：
  - 中文冷启 **`50.73 → 66.91 tok/s`（`+31.9%`）**、中文热跑 **`59.66 → 74.61 tok/s`（`+25.1%`）**、代码 **`76.03 → 87.49 tok/s`**（`tau=0.65` 可达 `93.22 tok/s`）、4K 预填充 **`1,449.9 → 2,037.8 tok/s`（`+40.5%`）**；
  - `192K` (`190,422 tok`) 实测 Prefill **`1,711.9 tok/s`** / Decode **`61.82 tok/s`**，全程最低 `MemAvailable = 1,898 MiB`（`Swap = 0`）。

---

## 移植补丁核心改动（[`patches/seppia-orin-sm87.patch`](patches/seppia-orin-sm87.patch)）

完整技术细节与逐项实测见 [`docs/PORT_NOTES.md`](docs/PORT_NOTES.md) 与 [`docs/BENCH_V070.md`](docs/BENCH_V070.md)：

1. **升级至上游 `v0.7.0` (`5a16f30e`) 内核与 PLE 块缓存路径**：
   - `Q4_K` `gate+up` 专家自动重排为 `s8tc_16x256`，解码启用 **`moe_mma=ON`** INT8 Tensor Core；预填充走 `w8a8_gemm` + 3-stage `cp.async` GQA + 并行 GDN 扫描；
   - `load.cpp` 在集成 GPU 默认 `auto` 模式下跳过 10~13 GiB PLE UVA `try_pin`，顺畅回落到 `v0.7.0` 原生 `O_DIRECT`（`DirectUring`）+ 行级 **`--ple-cache`** `RamCache`，根除 `4 KB` OS 页缓存颠簸。
2. **统一内存（`cudaDevAttrIntegrated == 1`）零 OOM 适配 + `/v1/stats` 实时状态**：
   - 保留 `probe_vmm()` 非 VMM `cudaMalloc` 回退、`free_vram_bytes()` 基于 `/proc/meminfo` `MemAvailable`、`plan_moe_residency()` `pin_budget = 0` 与 `tier::make()` `auto` 主机 KV 停车层保护；
   - 在 `scheduler.{h,cpp}` 与 `openai.cpp` 保留 `/v1/stats` `active_job`（实时 `phase`、`decode_tok_s`、`prompt_tokens`、`generated_tokens`、`kv.used_tokens`）。
3. **Ubuntu 20.04 (`glibc 2.31`) / CUDA 12.2 / `g++-12` 兼容与 ARM64 CI**：
   - `std::to_array` → `std::array<T, N>{{...}}`（含新增的 `PleIoPreference` / `Exl3DenseMode` 表）、Ubuntu 20.04 5.4 内核头文件 `IORING_OP_READ=22` 编译期兼容（`src/core/os/fs.cpp`）、GCC 12 `<format>` → `spdlog/fmt` 回退（`perf.cpp` / `doctor.h`）；
   - 新增 [`.github/workflows/build-orin.yml`](.github/workflows/build-orin.yml)，基于 `ubuntu-24.04-arm` + `nvidia/cuda:12.2.2-devel-ubuntu20.04` 自动编译，并执行 **0 PTX、纯 `sm_87` SASS、`GLIBC <= 2.31`、静态 `libstdc++`** 门禁校验。

---

## Orin 实测数据 / Benchmarks (NVIDIA DRIVE Orin P3663, 28.73 GiB RAM)

> 完整 8 组 A/B 矩阵、不同 `--ple-cache` 档位（`off / 512M / 768M / auto(1059M)`）及 `--draft-tokens 6 vs 7` 实测分析见 [`docs/BENCH_V070.md`](docs/BENCH_V070.md)。

### 1. `UD-IQ4_XS`（10.73 GiB PLE + `256K kv=seal4` + `vision=int8`，Cold/Warm 4 题 & 192K NIAH）

| 配置方案 | Cold 4题<br>加权 / 均值 | Warm 4题<br>加权 / 均值 | 中文 / 代码 / Agent JSON / 数学 (Warm) | 64K Prefill / Dec | 192K Prefill / Dec (NIAH) | 192K 最低 `MemAvail` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.6.4` MTP `buffered mmap` | `58.48 / 61.34` | `75.33 / 78.81` | `55.0 / 100.6 / 81.7 / 78.0` | `1,409.3 / 65.2` | `1,268.8 / 63.1` (2/2) | `1,586.4 MiB` |
| `v0.7.0` MTP `direct 512M (d=6)` | `70.70 / 74.41` | `77.94 / 81.85` | `57.3 / 105.1 / 90.2 / 74.7` | `1,755.8 / 79.0` | `1,640.3 / 73.0` (2/2) | `1,630.4 MiB` |
| `v0.7.0` MTP `direct 256M (d=6, tau=0.75)` | `73.11 / 76.70` | `80.16 / 83.85` | `59.4 / 104.9 / 94.4 / 76.6` | — | `1,630.4 / 77.1` (2/2) | `1,951.2 MiB` *(单192K)* |
| **`v0.7.0` `DFlash2-Agent` `512M (d=6)`** | **`81.66 / 92.17`** | **`91.40 / 102.87`** | **`57.6 / 133.2 / 133.5 / 87.1`** | **`1,775.8 / 100.8`** | **`1,657.3 / 100.4` (2/2)** | **`1,973.4 MiB`** *(单192K; 64K+192K `1,757 MiB`)* |

### 2. `LiberShift-MACaQ-R-Q4_K_S`（13.11 GiB `Q5_0` PLE + `256K kv=seal4` + `vision=int4`）

| 测试场景 | `v0.6.4` 原配置基线<br>(`buffered PLE`, `vision=int8`, `tau=0.65`) | **`v0.7.0` 默认调优**<br>(`direct + 921M`, `vision=int4`, `tau=0.65`) | **`v0.7.0` 生产部署**<br>(`direct + 256M`, `tau=0.75`, `sched=none`) | 相对 `v0.6.4` |
|---|---:|---:|---:|---:|
| 中文冷启动解码 (`ZH_COLD`) | `50.73 t/s` | `60.81 t/s` | **`66.91 t/s`** | **`+31.9%`** |
| 中文热请求解码 (`ZH_WARM`) | `59.66 t/s` | `67.45 t/s` | **`74.61 t/s`** | **`+25.1%`** |
| 代码生成解码 (`CODE_WARM`) | `76.03 t/s` | **`93.22 t/s`** | `87.49 t/s` | **`+15.1%`** |
| 4K 预填充 (`PREFILL_4K`) | `1,449.9 t/s` | `2,033.9 t/s` | `2,037.8 t/s` *(1024M 同固件测得)* | **`+40.5%`** |
| **192K 长上下文 (`190,422 tok`)** | — | — | **`1,711.9 t/s` pref / `61.82 t/s` dec** | **`min_MemAvail = 1,898 MiB`** |

### 3. 历史参考：`v0.6.4` 满上下文 32K–252K 连续压测（`UD-IQ4_XS` + `buffered PLE` + `vision=int8`）

| 压测档位 | 实际 Prompt | TTFT | Prefill | Decode | 双针召回 | 剩余 `MemAvailable` |
|---|---:|---:|---:|---:|:---:|---:|
| `32K` / `64K` / `128K` | `32K / 64K / 129K` | `21.99 / 45.65 / 96.52 s` | `1,466 / 1,411 / 1,341 t/s` | `52.0 / 48.9 / 58.6 t/s` | PASS (6/6) | `2,320 / 2,270 / 2,241 MiB` |
| `128K 续聊` (`reuse=extend`) | `129,564` (复用 `129,530`) | **`0.294 s`** | 预填 `34` tok | `47.17 t/s` | PASS | `2,240.1 MiB` |
| `200K` / `250K` | `201,925` / **`252,628 tok`** | `158.39 / 206.28 s` | `1,274.9 / 1,224.7 t/s` | `49.14` / **`49.64 t/s`** | PASS (4/4) | `2,219` / **`2,210.3 MiB`** |

---

## 快速运行 / Quick Start

1. 从 [Releases](https://github.com/hkebei/seppia-orin-sm87/releases) 或 GitHub Actions Artifact 获取编译产物并核对 `SHA256SUMS.txt`（静态链接 `libstdc++` 与 `cudart`，仅动态依赖 CUDA 12.2 `libcublasLt.so.12`）。
2. 先运行 `seppia doctor` 验证 Tegra 驱动与统一内存识别，随后按模型体量选择启动参数：

```bash
# 方案 A（推荐）：UD-IQ4_XS (10.73 GiB PLE) + DFlash2-Agent + 512M PLE RamCache + vision=int8
MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=131072 \
LD_LIBRARY_PATH=/path/to/cuda122/lib64 \
./seppia serve /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple-path /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --vision /path/to/mmproj-BF16.gguf \
  --drafter dflash2 --drafter-path /path/to/Qwen4-35B-A3B-DFlash2-Agent \
  --draft-tokens 6 --ple-io direct --ple-cache 512mb \
  --quant kv=seal4,vision=int8 --ctx 262144 \
  --thinking-answer-reserve 512 --thinking-loop-guard on \
  --kv-disk off --kv-host-budget off --no-kv-grow --no-qcache \
  --host 0.0.0.0 --port 8080 --model-id qwen4-35b-a3b

# 方案 B（内置 MTP / 超大 PLE 如 Q4_K_S 13.11 GiB）：256M PLE RamCache + tau=0.75 + vision=int4
MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=131072 \
LD_LIBRARY_PATH=/path/to/cuda122/lib64 \
./seppia serve /path/to/Qwen4-35B-A3B-model.gguf \
  --vision /path/to/mmproj.gguf \
  --drafter mtp --draft-tokens 6 --min-confidence 0.75 \
  --ple-io direct --ple-cache 256M \
  --quant kv=seal4,vision=int4 --ctx 262144 \
  --kv-disk off --kv-host-budget off --no-kv-grow --no-qcache \
  --host 0.0.0.0 --port 8080 --model-id qwen4-35b-a3b
```

systemd 生产服务模板见 [`deploy/seppia-serve.service`](deploy/seppia-serve.service)。

---

## 从源码复现编译 / Build from Source

在 ARM64 宿主机使用 `nvidia/cuda:12.2.2-devel-ubuntu20.04` 容器（含 `g++-12`、CMake >= 3.28、Ninja）：

```bash
git clone https://github.com/sfumato-ai/seppia.git
cd seppia
git checkout 5a16f30ea1283d79c73bee2e6a9912b8678172a8
git apply /path/to/patches/seppia-orin-sm87.patch

CC=gcc-12 CXX=g++-12 CUDAHOSTCXX=g++-12 cmake --preset orin \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.2/bin/nvcc
cmake --build --preset orin --target seppia -j"$(nproc)"
```

---

## 许可证 / License

本项目仅提供针对 NVIDIA Orin (`sm_87`) 的移植补丁、部署配置与 CI 工作流，上游 [`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia) 采用 **Business Source License 1.1 (`BUSL-1.1`)**（个人非商业、学术研究或总资金/年营收低于 100 万美元的实体可免费用于生产，详见 [`LICENSE`](LICENSE)）。使用本项目补丁及预编译二进制均须遵守上游 `BUSL-1.1` 条款。
