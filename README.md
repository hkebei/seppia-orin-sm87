# seppia-orin-sm87: Seppia v0.7.0 Port for NVIDIA Orin (`aarch64 / sm_87 / CUDA 12.2 / Unified Memory`)

将上游 [`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia)（`v0.7.0` @ [`5a16f30`](https://github.com/sfumato-ai/seppia/commit/5a16f30ea1283d79c73bee2e6a9912b8678172a8)）移植并实机调优至 **NVIDIA Orin (`Tegra234 / sm_87`，Ubuntu 20.04 `glibc 2.31`，驱动 CUDA 12.1 + 运行时 CUDA 12.2)**。

在 32 GB 统一内存（可用 `28.73 GiB`，`Swap = 0`）的 16-SM DRIVE Orin 实机上运行 **`Swift-Qwen4-35B-A3B-LiberShift-MACaQ-R-Q4_K_S.gguf`（13.11 GiB `Q5_0` 磁盘 PLE + `vision=int4` + 256K `kv=seal4` + MTP）**，相对原部署 `v0.6.4`（`SEPPIA_PLE_BUFFERED=1`）全面提速：

- **中文冷启动（清页缓存首轮）**：`50.73 t/s` → **`66.91 t/s`**（**`+31.9%`**）
- **中文热请求解码**：`59.66 t/s` → **`74.61 t/s`**（**`+25.1%`**）
- **代码生成解码（热）**：`76.03 t/s` → **`87.49 t/s`**（使用默认 `tau=0.65` 时可达 **`93.22 t/s`**）
- **4K / 192K 预填充**：`1,449.9 t/s`（4K）→ **`2,037.8 t/s`**（4K，**`+40.5%`**）；**192K (`190,422 tok`) 实测 `1,711.9 t/s`**、Decode **`61.82 t/s`**，全程最低 **`MemAvailable = 1,898 MiB`**（稳超 1.5 GiB 安全线）

---

## 本次升级核心优化

完整移植细节与调优分析见 [`docs/PORT_NOTES.md`](docs/PORT_NOTES.md)：

1. **升级至上游 `v0.7.0` (`sm_87` INT8 Tensor Core + `w8a8_gemm` + `TCP_NODELAY`)**：
   - `Q4_K_S` 模型中占 2/3 MoE 权重的 `gate+up` (`Q4_K`) 自动重排为 `s8tc_16x256`，启用 **`moe_mma=ON` INT8 Tensor Core 解码**，消除 `v0.6.4` 的 `bf16 dequant MMA` 开销；
   - 预填充走零拷贝 `w8a8_gemm` 与 3-stage `cp.async` GQA + 并行 GDN 扫描，长序列预填充大幅加速；
   - HTTP/SSE 服务端启用 `TCP_NODELAY`，降低流式首字与逐包传输抖动。
2. **PLE 行级 `RamCache` + `O_DIRECT` 彻底替代 4 KB `mmap` 页缓存颠簸**：
   - `v0.6.4` 在 `13.11 GiB` PLE + 低 `MemAvailable` 下每查一行都会触发 4 KB Linux 页缓存污染与高频 `pgmajfault` 阻塞；
   - `v0.7.0` 采用 `--ple-io direct --ple-cache 256M`，按实际词汇表行宽管理 ~292 万级高速缓存槽位 + 批量 `O_DIRECT` 读取，冷启不抖动、热请求 0 磁盘阻塞；实测即便跑满 **192K 长上下文**，`MemAvailable` 最低仍稳留 **`1,898 MiB`**（避免 `1024M` 延迟缺页导致 192K 下跌破安全线）。
3. **Orin 16-SM MTP 置信度与系统调优**：
   - 在 Orin 实机上调优 `--draft-tokens 6 --min-confidence 0.75`，降低不确定中文词的无效投机验证宽度，在保持代码高速的同时把中文冷/热解码拉升 `+25%~32%`；
   - 配合 `vision=int4`、`MALLOC_ARENA_MAX=2`、`MALLOC_MMAP_THRESHOLD_=131072` 与虚拟块设备 `scheduler=none`，消除 glibc `[heap]` 滞留与 `O_DIRECT` 调度开销。
4. **CUDA 12.2 / Ubuntu 20.04 编译兼容与 GitHub Actions CI**：
   - [`patches/seppia-orin-sm87.patch`](patches/seppia-orin-sm87.patch) 包含 `std::to_array` → `std::array`、`IORING_OP_READ` (Linux 5.4 header fallback)、GCC 12 `<format>` → `spdlog/fmt` 兼容，以及 Tegra `cuda::is_integrated()` 统一内存防 OOM 守卫；
   - 新增 [`.github/workflows/build-orin.yml`](.github/workflows/build-orin.yml)，基于 `ubuntu-24.04-arm` + `nvidia/cuda:12.2.2-devel-ubuntu20.04` 容器自动编译打包 `sm_87` 产物。

---

## Orin 实机对比基准 (NVIDIA DRIVE Orin P3663, 28.73 GiB RAM)

测试模型：`Swift-Qwen4-35B-A3B-LiberShift-MACaQ-R-Q4_K_S.gguf`（256K `kv=seal4` + `Vision` + `13.11 GiB` 磁盘 PLE，`temperature=0`，每次冷测试前执行 `sync && drop_caches=3`）：

| 测试场景 | `v0.6.4` 原配置基线<br>(`buffered PLE`, `vision=int8`, `tau=0.65`) | **`v0.7.0` 默认调优**<br>(`direct + 921M RamCache`, `vision=int4`, `tau=0.65`) | **`v0.7.0` 生产部署**<br>(`direct + 256M RamCache`, `tau=0.75`, `sched=none`) | 相对 `v0.6.4` |
|---|---:|---:|---:|---:|
| 中文冷启动解码 (`ZH_COLD`) | `50.73 t/s` | `60.81 t/s` | **`66.91 t/s`** | **`+31.9%`** |
| 中文热请求解码 (`ZH_WARM`) | `59.66 t/s` | `67.45 t/s` | **`74.61 t/s`** | **`+25.1%`** |
| 代码生成解码 (`CODE_WARM`) | `76.03 t/s` | **`93.22 t/s`** | `87.49 t/s` | **`+15.1%`** |
| 4K 预填充 (`PREFILL_4K`) | `1,449.9 t/s` | `2,033.9 t/s` | `2,037.8 t/s` *(1024M 同固件测得)* | **`+40.5%`** |
| **192K 长上下文 (`190,422 tok`)** | — | — | **`1,711.9 t/s` pref / `61.82 t/s` dec** | **`min_MemAvail = 1,898 MiB`** |
| 短测试后 `MemAvailable` | `1,715 MiB` | `2,054 MiB` | **`2,655 MiB`** | 零页缓存抖动 |

---

## 快速运行 / Quick Start

1. 从 [Releases](https://github.com/hkebei/seppia-orin-sm87/releases) 下载编译产物（或通过 GitHub Actions Artifact 获取），核对 `SHA256SUMS`。
2. 准备 CUDA 12.2 运行库 `libcublasLt.so.12`（确保位于 `LD_LIBRARY_PATH` 中）与模型 GGUF 文件。
3. 建议先跑 `seppia doctor` 检查驱动与统一内存识别，随后启动服务：

```bash
MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=131072 \
LD_LIBRARY_PATH=/path/to/cuda122/lib64 \
./seppia serve /path/to/Qwen4-35B-A3B-model.gguf \
  --vision /path/to/mmproj.gguf \
  --drafter mtp --draft-tokens 6 --min-confidence 0.75 \
  --ple-io direct --ple-cache 256M \
  --quant kv=seal4,vision=int4 \
  --ctx 262144 \
  --kv-disk off --kv-host-budget off --no-kv-grow --no-qcache \
  --host 0.0.0.0 --port 8080 --model-id qwen4-35b-a3b
```

（若使用拆分 PLE 的 `UD-IQ4_XS` 模型，额外传入 `--ple-path /path/to/00002-of-00002.gguf` 即可。）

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

本项目仅提供针对 NVIDIA Orin (`sm_87`) 的移植补丁、部署配置与 CI 工作流，上游 [`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia) 采用 **Business Source License 1.1 (`BUSL-1.1`)**（详见 [`LICENSE`](LICENSE)）。
