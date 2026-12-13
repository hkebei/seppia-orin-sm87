# seppia-orin-sm87: Seppia v0.6.4 Port for NVIDIA Orin (`aarch64 / sm_87 / CUDA 12.2 / Unified Memory`)

将上游 [`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia)（`v0.6.4` @ [`0184826`](https://github.com/sfumato-ai/seppia/commit/0184826d8c66d70f8e8727e40106b0bf2bb6013e)）移植并调优至 **NVIDIA Orin (`Tegra234 / sm_87`，Ubuntu 20.04 `glibc 2.31`，驱动 CUDA 12.1 + 运行时 CUDA 12.2)**。

在 32 GB 统一内存（系统可用 `28.73 GiB`，`Swap = 0`）的 16-SM Orin 上，**原生直读标准 `.gguf` 满血运行 `Qwen4-35B-A3B`（UD-IQ4_XS + 2026-12-07 MTP + BF16→INT8 Vision + 10.73 GiB 磁盘 PLE + 256K `kv=seal4`）**：

- **5 题综合解码吞吐（`3,987` tokens，256K `kv=seal4` + MTP + `buffered PLE`，`reuse=none`）**：
  - 温页缓存常态 **`97.69 tok/s`**（`code 91.98` / `json 77.83` / `math 98.36` / `zh 50.50` / `copy_edit 284.37 tok/s`），较 `ninfer-v3` S7-C（`78.19 tok/s`）再提速 **`+24.9%`**；
  - 冷页缓存首轮 **`76.06 tok/s`**；冷启就绪仅 **`45.1 s`**。
- **32K → 252,628 token 满长上下文连续压测（含常驻 Vision 塔）**：
  - 全部 5 档（`32K / 64K / 128K / 200K / 252K`）双针大海捞针 **10/10 100% 精准召回**；
  - `252,628` token 满上下文时 decode 仍稳定 **`49.64 tok/s`**（prefill `1,224.7 tok/s`），最低 `MemAvailable = 2,210.3 MiB`，`Swap = 0`，0 OOM / 0 重启；
  - `128K` 多轮续聊自动命中前缀复用（`reuse=extend`，复用 `129,530` tok），TTFT 仅 **`0.294 s`**。

---

## 移植补丁核心改动（[`patches/seppia-orin-sm87.patch`](patches/seppia-orin-sm87.patch)）

完整技术细节见 [`docs/PORT_NOTES.md`](docs/PORT_NOTES.md)，核心共 3 类最小化改动（15 个文件）：

1. **`sm_87` SASS 原生编译与 CUDA 12.2 / Ubuntu 20.04 兼容**：
   - 补齐 `sm_87` 目标架构与 `nvcc 12.2` / `g++-12` 模板语法兼容，产物纯 `sm_87` cubin（**`0 PTX`**）、最高符号 **`GLIBC_2.30`**，直接运行于 Orin Ubuntu 20.04（`glibc 2.31`、驱动 CUDA 12.1 + `libcublasLt.so.12`）。
2. **统一内存（`cudaDevAttrIntegrated == 1`）零 OOM 适配**：
   - `probe_vmm()`：Tegra 集成 GPU 自动回退 `cudaMalloc` slab，规避 VMM `grow()` 异常；
   - `free_vram_bytes()`：改读 `/proc/meminfo` `MemAvailable`（含可回收页缓存），避免 `cudaMemGetInfo` 低估触发错误卸载；
   - `plan_moe_residency()` & `tier::make()`：在统一内存上禁止把 MoE / KV 停车层重复计账锁页到同一块物理 DRAM，防止启动期 OOM。
3. **按需页缓存 PLE（`SEPPIA_PLE_BUFFERED=1` + `SEPPIA_PLE_PREFAULT=0`）**：
   - 保持 `PleIoMode::mmap` + `madvise(MADV_RANDOM)` 而不启动后台 10.73 GiB 预读，也不强制 `O_DIRECT`；
   - 热词表行直接纳秒级命中 Linux 内核可回收页缓存，内存紧张时内核自动回收、零锁页风险，将 Orin 5 题总 decode 从 `60.03 tok/s` 拉升至 **`97.69 tok/s`**。

---

## Orin 实测数据 / Benchmarks (NVIDIA DRIVE Orin P3663, 28.73 GiB RAM)

### 1. S0 5 题标准吞吐（256K 上下文 + Vision + 磁盘 PLE，`temp=0`，`reuse=none`）

| 评测题 (Prompt / Gen) | `ninfer-v3` S7-C<br>(`rk4v4` + `buffered`) | Seppia `O_DIRECT`<br>(`kv=seal4`) | Seppia `buffered` 首轮<br>（冷页缓存） | **Seppia `buffered` 常态**<br>（温页缓存） | 相对 S7-C |
|---|---:|---:|---:|---:|---:|
| `code` (225 / 800) | `77.23 t/s` | `55.03 t/s` | `65.62 t/s` | **`91.98 t/s`** | **`+19.1%`** |
| `json` (283 / 640) | `61.07 t/s` | `49.57 t/s` | `60.72 t/s` | **`77.83 t/s`** | **`+27.4%`** |
| `math` (285 / 1024) | `87.85 t/s` | `55.21 t/s` | `83.82 t/s` | **`98.36 t/s`** | **`+12.0%`** |
| `zh` (206 / 499) | `54.02 t/s` | `34.62 t/s` | `36.16 t/s` | **`50.50 t/s`** | `-6.5%` |
| `copy_edit` (1263 / 1024) | `112.59 t/s` | `170.34 t/s` | `278.94 t/s` | **`284.37 t/s`** | **`+152.6%`** |
| **5 题合计 decode** | **`78.19 t/s`** | **`60.03 t/s`** | **`76.06 t/s`** | **`97.69 t/s`** | **`+24.9%`** |

### 2. 32K–252K 满长上下文连续压测（Vision 已常驻，`kv=seal4`，`Swap = 0`）

| 压测档位 | 实际 Prompt | TTFT | Prefill | Decode | 双针召回 (25%/75%) | 剩余 `MemAvailable` |
|---|---:|---:|---:|---:|:---:|---:|
| `32K` | `32,238 tok` | `21.99 s` | `1,466.3 t/s` | `52.01 t/s` | PASS (2/2) | `2,320.0 MiB` |
| `64K` | `64,428 tok` | `45.65 s` | `1,411.2 t/s` | `48.89 t/s` | PASS (2/2) | `2,270.4 MiB` |
| `128K` | `129,406 tok` | `96.52 s` | `1,340.7 t/s` | `58.59 t/s` | PASS (2/2) | `2,240.8 MiB` |
| `128K 续聊` | `129,564`（复用 `129,530`） | **`0.294 s`** | 预填 `34` tok | `47.17 t/s` | PASS | `2,240.1 MiB` |
| `200K` | `201,925 tok` | `158.39 s` | `1,274.9 t/s` | `49.14 t/s` | PASS (2/2) | `2,219.4 MiB` |
| `250K` | **`252,628 tok`** | `206.28 s` | `1,224.7 t/s` | **`49.64 t/s`** | PASS (2/2) | **`2,210.3 MiB`** |

---

## 快速运行 / Quick Start

1. 从 [Releases](https://github.com/hkebei/seppia-orin-sm87/releases) 下载 `seppia-v0.6.4-orin-sm87-cuda122.tar.gz` 并核对 `SHA256SUMS`。
2. 准备 CUDA 12.2 运行库 `libcublasLt.so.12`（确保位于 `LD_LIBRARY_PATH` 中）与模型 GGUF 文件（主分片 `00001-of-00002.gguf`、PLE 分片 `00002-of-00002.gguf`、视觉塔 `mmproj-BF16.gguf`）。
3. 建议先跑 `seppia doctor` 检查驱动与统一内存识别，随后启动服务：

```bash
SEPPIA_PLE_BUFFERED=1 SEPPIA_PLE_PREFAULT=0 \
LD_LIBRARY_PATH=/path/to/cuda122/lib64 \
./seppia serve /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple-path /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --vision /path/to/mmproj-BF16.gguf \
  --drafter mtp \
  --quant kv=seal4,vision=int8 \
  --ctx 262144 \
  --kv-disk off --kv-host-budget off --no-kv-grow --no-qcache \
  --host 0.0.0.0 --port 8080 --model-id qwen4-35b-a3b
```

systemd 生产服务模板见 [`deploy/seppia-serve.service`](deploy/seppia-serve.service)。

---

## 从源码复现编译 / Build from Source

在 ARM64 宿主机使用 `nvidia/cuda:12.2.2-devel-ubuntu20.04` 容器（含 `g++-12`、CMake >= 3.24、Ninja）：

```bash
git clone https://github.com/sfumato-ai/seppia.git
cd seppia
git checkout 0184826d8c66d70f8e8727e40106b0bf2bb6013e
git apply /path/to/patches/seppia-orin-sm87.patch

cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DCMAKE_C_COMPILER=gcc-12 \
  -DCMAKE_CXX_COMPILER=g++-12
cmake --build build --target seppia -j$(nproc)
```

---

## 许可证 / License

本项目仅提供针对 NVIDIA Orin (`sm_87`) 的移植补丁与预编译产物，上游 [`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia) 采用 **Business Source License 1.1 (`BUSL-1.1`)**（个人非商业、学术研究或总资金/年营收低于 100 万美元的实体可免费用于生产，详见 [`LICENSE`](LICENSE)）。使用本项目补丁及预编译二进制均须遵守上游 `BUSL-1.1` 条款。
