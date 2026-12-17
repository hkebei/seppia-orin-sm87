# seppia-orin-sm87: Seppia v0.7.0 Port for NVIDIA Orin (`aarch64 / sm_87 / CUDA 12.2 / Unified Memory`)

将上游 [`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia)（`v0.7.0-orin3` 基于 [`39c9e69`](https://github.com/sfumato-ai/seppia/commit/39c9e69cd93b4adba4dadad390617c4b6047fa4b)，前代 `v0.7.0-orin1/2` 基于 `5a16f30`）移植并实机调优至 **NVIDIA Orin (`Tegra234 / sm_87`，16 SMs，32 GB 统一内存 `28.73 GiB`，Ubuntu 20.04 `glibc 2.31`，驱动 CUDA 12.1 + 运行时 CUDA 12.2)**。

### 最新版本亮点：`v0.7.0-orin3`（双图 Direct-PLE 异步重叠 + 全中文 T1 分段短表 + `Swift-DFlash2-Agent` 实测夺冠）
- **引擎升级（[`39c9e69`](https://github.com/sfumato-ai/seppia/commit/39c9e69cd93b4adba4dadad390617c4b6047fa4b) + Orin `b03e471`，58/58 CPU CTest PASS，`98 sm_87 cubins / 0 PTX / max GLIBC_2.30`）**：
  - **双图 Direct-PLE 异步重叠**（`SEPPIA_ORIN_PLE_OVERLAP=1` + `SEPPIA_DIRECT_IO_BATCH=128`）：拆图重叠 Layer 0 计算与 Layer 1–39 Direct-PLE SSD 读取，冷/热态单轮耗时逼近 Orin `204.8 GB/s` 带宽理论底线的 **~86%**（`31.4–32.0 ms/rnd`）；
  - **Qwen4 248K 全中文 T1 分段短表**（`SEPPIA_DFLASH2_SEGMENTS=3`：`32768/119200/248320`, `compact_q4=118688`）+ 集成统一内存 `auto-solo 2048` 预填充 + 可选 `SEPPIA_ORIN_HEAD_S8TC=2`（跳过 `pruned_unembed` 省 `~311 MiB` 显存并再提中文 `+4.5%～+6.3%`）；
  - 相对 `v0.7.0-orin2`（同草稿）：`code_nt_256` **`+8.0%`**、`64K NIAH` 解码 **`+13.3%`**（`92.44 tok/s`）、`64K/192K` 续聊 TTFT **`-16.9% / -15.8%`**（`0.184s / 0.179s`）、`192K` 续聊解码 **`+4.5%`**，最低可用内存抬升至 **`3,903 MiB`**（`HEAD_S8TC=2` 可达 **`4,178 MiB`**，`Swap=0`）。
- **4 路 DFlash2 草稿同基线 A/B 实测（`Swift-LiberShift` 底座）**：[`quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent`](https://huggingface.co/quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent) 在 6 项真实业务专项 **6/6 全胜**现网 `DFlash2-Agent`：**64K 长续写 512 tok `73.00 vs 64.50 tok/s`（`+13.2%`）**、**真实工具调用 `174.50 tok/s`（`+4.6%`）**、**中文思考 `75.91 tok/s`（`+5.1%`）**、**中文长报告 `+2.9%`**、**完整 Python 模块 `+1.8%`**（详细数据见 [`docs/BENCH_V070_ORIN3.md`](docs/BENCH_V070_ORIN3.md)）。

在 28.73 GiB 统一内存 Orin 上，通过 **`O_DIRECT` + `PleHostTable::RamCache`**、**`s8tc_16x256` INT8 Tensor Core MoE (`moe_mma=ON`)** 与 **`w8a8_gemm` 预填充**，结合 **内置 `MTP`** 与 **外置 `DFlash2-Agent`** 两条投机采样路线，兼顾高响应解码与 `192K+` 满长上下文稳定性：

- **`UD-IQ4_XS`（`10.73 GiB` 磁盘 PLE + `DFlash2-Agent` + `--ple-cache 512mb` + `vision=int4/int8`）**：
  - 4 题加权解码（`temp=0, seed=42`）：Cold **`58.48 → 81.66 tok/s`（`+39.6%`）**，Warm **`75.33 → 91.40 tok/s`（`+21.3%`）**（Python **`133.24`** / Agent JSON **`133.52`** / Math **`87.05`** / 中文 **`57.55 tok/s`**，零中文倒退）；
  - 长上下文 `64K / 192K` Prefill **`1,775.8 / 1,657.3 tok/s`**（TTFT `-20.7% ~ -23.4%`），Decode **`100.8 / 100.4 tok/s`**（192K 续写复用可达 **`115.19 tok/s`**），单 `192K` 最低 `MemAvailable = 1,973.4 MiB`（`vision=int4` 较 `int8` 再省 `+145 MiB` 可用内存）。
- **`Swift-Qwen4-35B-A3B-LiberShift-MACaQ-R-Q4_K_S`（`13.11 GiB Q5_0` 磁盘 PLE + `--ple-cache 256M` + `vision=int4`）**：
  - 相对 `v0.6.4`：内置 MTP（`tau=0.75`）中文冷启 **`50.73 → 66.91 tok/s`（`+31.9%`）**、中文热跑 **`59.66 → 74.61 tok/s`（`+25.1%`）**、代码 **`76.03 → 87.49 tok/s`**（`tau=0.65` 可达 `93.22 tok/s`）、4K 预填充 **`1,449.9 → 2,037.8 tok/s`（`+40.5%`）**；
  - 切换 **`DFlash2-Agent`（`256M`）** 后：非思考中文 **`71.65 → 86.80 tok/s`（`+21.1%`）**、思考数学 **`119.90 → 150.96 tok/s`（`+25.9%`）**、`192K`（`190,422 tok`）解码 **`61.82 → 77.24 tok/s`（`+24.9%`）**，最低 `MemAvailable = 1,725 MiB`（`Swap = 0`）。

---

## 两条投机采样技术路线：内置 `MTP` vs 外置 `DFlash2`

Seppia 引擎内这两种主神经草稿器为**互斥二选一**（默认开启 `--drafter dflash2` 时会自动叠加历史前缀 n-gram 精确匹配，形成 `DFlash2 + Suffix` 混合草稿；无法同时开启 `DFlash2 + MTP`）：

| 对比维度 | 路线 1：内置 **`MTP`** (`--drafter mtp`) | 路线 2：外置 **`DFlash2-Agent`** (`--drafter dflash2`) |
|---|---|---|
| **模型来源与体积** | 无需额外下载，直接读取主 GGUF 自带的 MTP 头权重 | 需单独下载 **`~754 MiB`** BF16 Safetensors（加载时自动量化 `int8`，`heap = 358.8 MiB`） |
| **草稿生成原理** | 单层自回归头串行预测 `1..6` 步，消费主模型末层隐状态 | **5 层轻量 GQA 单次前向并行起草 `6~7` 个 token**，抽取主模型 `[19, 23, 27, 31, 35]` 层隐藏态 + Suffix 精确前缀匹配 |
| **I/O 与并行度** | 串行逐 token 起草，频繁触发单步校验 | 单次并行起草，自然批量化 NVMe `O_DIRECT` PLE 读取，草稿延迟大幅下降 |
| **显存 / 统一内存占用** | 需加载 GGUF 内置 MTP 权重与 KV；`LiberShift Q4_K_S` 空闲 VRAM `24.48 GiB` | **自动跳过加载内置 MTP**；`LiberShift Q4_K_S` 空闲 VRAM 反降为 `24.26 GiB`（省 `~220 MiB`） |
| **`UD-IQ4_XS` 表现<br>(`10.73 GiB PLE`)** | 4 题 Cold/Warm `73.11 / 80.16 tok/s`，Python `104.9`，192K `77.1 tok/s` | **全面碾压**：Cold/Warm **`81.66 / 91.40 tok/s`**，Python/Agent **`133.2 / 133.5 tok/s`**，192K **`100.4 tok/s`** |
| **`LiberShift Q4_K_S` 表现<br>(`13.11 GiB PLE` 二次微调)** | **`<think>` 思考模式短中文/代码微占优**（中文 `74.49 vs 72.75`，代码 `87.41 vs 83.37`），192K 余量最高（`1,898 MiB`） | **非思考、数学、192K 显著领先**：非思考中文 **`+21.1%`**（`86.80`）、思考数学 **`+25.9%`**（`150.96`）、192K 解码 **`+24.9%`**（`77.24`，`minMem 1,725 MiB`） |
| **关键调优参数** | `--draft-tokens 6 --min-confidence 0.75`（中文提速约 `+10.6%`） | 默认不传 `--draft-tokens`（启用 8 节点树验证 + `wide=127` + 更优 `MemAvail`）；若侧重短中文则加 `--draft-tokens 6`；`10.7G PLE` 配 `512mb`，`13.1G PLE` 配 `256M` |

### `DFlash2` 草稿器下载地址

- **Swift 底座强烈推荐 — 同源隐藏态蒸馏版（`~753.7 MiB` BF16 Safetensors，实测 64K 续写 `+13.2%` / 工具调用 `+4.6%` / 中文思考 `+5.1%`）**：
  - Hugging Face：[`quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent`](https://huggingface.co/quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent)
  - 模型直链：[`model.safetensors`](https://huggingface.co/quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent/resolve/main/model.safetensors)（`SHA-256: 0aea4af218fe7d7ce29ec34a4e44e1adc3705f9d53cd366ba6b84e8023a5145e`） · [`config.json`](https://huggingface.co/quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent/resolve/main/config.json)
  ```bash
  hf download quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent --local-dir /path/to/Swift-Qwen4-35B-A3B-Dflash2-Agent
  ```
- **通用 Qwen4 / `UD-IQ4_XS` 推荐 — Agent 综合微调版（`~753.7 MiB` BF16 Safetensors）**：
  - Hugging Face：[`dari-ai/Qwen4-35B-A3B-DFlash2-Agent`](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent)
  - 模型直链：[`model.safetensors`](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent/resolve/main/model.safetensors) · [`config.json`](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent/resolve/main/config.json)
  ```bash
  hf download dari-ai/Qwen4-35B-A3B-DFlash2-Agent --local-dir /path/to/Qwen4-35B-A3B-DFlash2-Agent
  ```
- **原版基础草稿器参考（`~753.7 MiB`）**：
  - Hugging Face：[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
  ```bash
  hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir /path/to/Qwen4-35B-A3B-Dflash2
  ```

> 注：如果环境使用国内镜像，可将 `huggingface.co` 替换为镜像站点或设置 `HF_ENDPOINT=https://hf-mirror.com`。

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
4. **Orin `direct` PLE 树验证解锁 + `SuffixHybridMixin` 突发长度解耦与窗口保持（`v0.7.0-orin2`）**：
   - 在 `ple.{h,cpp}` / `ple_hash.h` / `forward.cpp` / `qwen4.cpp` / `spec.cpp` 中复用 `io_pinned` 缓冲区回读 `TreeSpec` 完成树祖先 n-gram 查表，解锁 `--ple-io direct` 下的 `DFlash2` **8 节点动态树验证（`selector_tree`）**，统一主/设备端 `p < node` 校验并通过 Orin `sm_87` GPU 逐位对拍单测；纯树单图（固定 `m=8`）在 `64K+192K` 连续压测下将最低 `MemAvailable` 抬升至 **`2,535.5 MiB`**（`+780 MiB`）；
   - 在 `src/models/common/spec_helpers.h` 与 `dflash2.cpp` 中统一 `k_wide_min_draft_tokens = 15` 解耦 `--draft-tokens (< 15)` 与 `wide_max_tokens_`（保留 `15..127` 后缀长突发，避免传入 `--draft-tokens 6` 时误杀 `350–400+ tok/s` 代码改写/原文复用），并将树模式 `tree_wide_win_` 由硬重置回 `8` 改为 AIMD 减半保持（`VERBATIM_CODE` 提至 **`383–385 tok/s`**）。
5. **双图 Direct-PLE 异步重叠 + Qwen4 全中文 T1 分段短表 + 头部 `s8tc` 开关（`v0.7.0-orin3`，基于 `39c9e69`）**：
   - 新增 `src/models/qwen4/ple_schedule.h` 与 `SEPPIA_ORIN_PLE_OVERLAP=1` / `SEPPIA_DIRECT_IO_BATCH=128`，将树验证拆分为双图并行：图 A（Layer 0）计算与 Layer 1–39 Direct-PLE 磁盘 `io_uring` 读取异步重叠，再无缝衔接图 B（Layer 1–39 + Head + Accept）；
   - 新增 `src/models/common/qwen4_seg.h` 与 `SEPPIA_DFLASH2_SEGMENTS=3`（`32768/119200/248320` 全中文 CJK T1 分段紧凑 Q4 短表 `compact_q4=118688`），并支持 `SEPPIA_ORIN_HEAD_S8TC=0/2` 一键切换均衡档 vs 极致中文/省 `311 MiB` 显存档；集成统一内存自动启用 `2048` solo prefill chunk。

---

## Orin 实测数据 / Benchmarks (NVIDIA DRIVE Orin P3663, 28.73 GiB RAM)

> 最新 `v0.7.0-orin3` 全量回归与 4 路 DFlash2 草稿同基线 A/B 见 [`docs/BENCH_V070_ORIN3.md`](docs/BENCH_V070_ORIN3.md)；历史 `v0.7.0` 8 组 A/B 矩阵及 T1–T5 专项核验见 [`docs/BENCH_V070.md`](docs/BENCH_V070.md)。

### 0. `v0.7.0-orin3` + 4 路 DFlash2 草稿同基线 A/B（`Swift-LiberShift Q4_K_S` + `256K kv=seal4` + `vision=int4`）

| 场景 / 指标 | `D0` 现网 `DFlash2-Agent` | `D1` `omkardamame-v2` | **`D2` `quant-mind/Swift-Dflash2-Agent`** | `D3` `incoai/DFlash2` |
| :--- | :---: | :---: | :---: | :---: |
| **64K 长续写 512 tok (R1)** | `64.50 t/s` (`spr=3.04`) | `63.83 t/s` (`-1.0%`) | **`73.00 t/s` (`+13.2%`, `spr=3.43`)** | `60.50 t/s` (`-6.2%`) |
| **真实工具调用 `tools` FC (R2)** | `166.77 t/s` | `165.70 t/s` (`-0.6%`) | **`174.50 t/s` (`+4.6%`)** | `90.90 t/s` (**`-45.5%`**) |
| **完整 Python 模块 768t AST (R2)** | `171.21 t/s` | `168.77 t/s` (`-1.4%`) | **`174.37 t/s` (`+1.8%`)** | `168.99 t/s` (`-1.3%`) |
| **严格 JSON Schema (R2)** | `119.48 t/s` | `119.37 t/s` (`-0.1%`) | **`120.04 t/s` (`+0.5%`)** | `118.33 t/s` (`-1.0%`) |
| **中文深度思考 512t (R2)** | `72.24 t/s` | `72.07 t/s` (`-0.2%`) | **`75.91 t/s` (`+5.1%`)** | `74.13 t/s` (`+2.6%`) |
| **中文长报告 768t (R2)** | `64.24 t/s` | `64.88 t/s` (`+1.0%`) | `66.13 t/s` (`+2.9%`) | **`66.25 t/s` (`+3.1%`)** |
| **6 项真实专项均值 / 非 copy 23 题加权** | `113.80` / `82.84 t/s` | `113.12` / `82.02 t/s` | **`117.60 (+3.3%)` / `84.89 (+2.5%)`** | `99.43` / `82.05 t/s` |
| **64K 最低 `MemAvailable` (`Swap=0`)** | `3,589.7 MiB` | `3,831.8 MiB` | **`3,638.2 MiB`** | `3,639.4 MiB` |

### 1. `UD-IQ4_XS`（10.73 GiB PLE + `256K kv=seal4`，Cold/Warm 4 题 & 192K NIAH）

| 配置方案 | Cold 4题<br>加权 / 均值 | Warm 4题<br>加权 / 均值 | 中文 / 代码 / Agent JSON / 数学 (Warm) | 64K Prefill / Dec | 192K Prefill / Dec (NIAH) | 192K 最低 `MemAvail` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.6.4` MTP `buffered mmap` | `58.48 / 61.34` | `75.33 / 78.81` | `55.0 / 100.6 / 81.7 / 78.0` | `1,409.3 / 65.2` | `1,268.8 / 63.1` (2/2) | `1,586.4 MiB` |
| `v0.7.0` MTP `direct 512M (d=6)` | `70.70 / 74.41` | `77.94 / 81.85` | `57.3 / 105.1 / 90.2 / 74.7` | `1,755.8 / 79.0` | `1,640.3 / 73.0` (2/2) | `1,630.4 MiB` |
| `v0.7.0` MTP `direct 256M (d=6, tau=0.75)` | `73.11 / 76.70` | `80.16 / 83.85` | `59.4 / 104.9 / 94.4 / 76.6` | — | `1,630.4 / 77.1` (2/2) | `1,951.2 MiB` *(单192K)* |
| **`v0.7.0` `DFlash2-Agent` `512M (d=6)`** | **`81.66 / 92.17`** | **`91.40 / 102.87`** | **`57.6 / 133.2 / 133.5 / 87.1`** | **`1,775.8 / 100.8`** | **`1,657.3 / 100.4` (2/2)** | **`1,973.4 MiB`** *(单192K; 64K+192K `1,757 MiB`)* |
| **`v0.7.0-orin2` `D6_DECOUPLED` (`512M`)** | `78.46 / 86.70` | **`88.01 / 97.19`** | **`57.5`** / `126.0` / **`122.1`** / `83.1` *(中文非思考 `60.8`)* | — | *(代码改写 **`351.2`** / 原文复用 **`362.8 tok/s`**)* | `2,881.3 MiB` *(短测)* |
| **`v0.7.0-orin2` `TREE_AUTO` (`512M`)** | `70.99 / 82.23` | `82.74 / 95.08` | `48.9` / **`127.7`** / `118.0` / **`85.8`** *(代码改写 `353.8` / 原文复用 **`383.4–384.7`**)* | `1,803.3 / 90.2` *(T2 `119.9`)* | **`1,657.1 / 82.3` (T2 `127.5`, 2/2)** | **`2,535.5 MiB`** *(含 64K+192K+视觉)* |

### 2. `LiberShift-MACaQ-R-Q4_K_S`（13.11 GiB `Q5_0` PLE + `256K kv=seal4` + `vision=int4`）

#### A. 版本演进与默认思考模式 / 192K 对比

| 测试场景 | `v0.6.4` 原配置基线<br>(`buffered PLE`, `MTP tau=0.65`) | **`v0.7.0` `MTP` 调优**<br>(`direct + 256M`, `tau=0.75`, `d=6`) | **`v0.7.0` `DFlash2-Agent`**<br>(`direct + 256M`, `d=6`) | `DFlash2-Agent` vs `MTP` |
|---|---:|---:|---:|---:|
| 中文冷启动 (`ZH_COLD`, 256) | `50.73 t/s` | **`67.07 t/s`** | `64.65 t/s` | `-3.6%` |
| 中文热请求 (`ZH_WARM`, 256) | `59.66 t/s` | **`74.49 t/s`** | `72.75 t/s` | `-2.3%` |
| 代码生成 (`CODE_WARM`, 256) | `76.03 t/s` | **`87.41 t/s`** (`tau=0.65`: `93.22`) | `83.37 t/s` | `-4.6%` |
| Agent 思考 (`AGENT_JSON`, 384) | — | `90.23 t/s` | **`93.14 t/s`** | **`+3.2%`** |
| 数学推理 (`MATH_WARM`, 384) | — | `119.90 t/s` | **`150.96 t/s`** | **`+25.9%`** |
| 4K 预填充 (`PREFILL_4K`, pref / dec) | `1,449.9` / — `t/s` | `2,038.8` / `56.57 t/s` | **`2,052.4` / `61.07 t/s`** | **`+8.0%` dec** |
| 视觉 QA (`VISION_QA`) | — | **`108.93 t/s`** (`0.164s`, PASS) | `100.06 t/s` (`0.165s`, PASS) | `-8.1%` |
| **`192K` 长上下文 (`190,422 tok`)** | — | `1,711.9` / `61.82 t/s`<br>*(`min_MemAvail = 1,898 MiB`)* | **`1,722.9` / `77.24 t/s`**<br>*(`min_MemAvail = 1,725 MiB`)* | **`+24.9%` dec** |

#### B. 非思考模式（`reasoning_effort="none"`，`256M`，同固件直测）

| 任务 (tokens) | `MTP` (`tau=0.75`) | **`DFlash2-Agent` (默认)** | `DFlash2-Agent` (`--min-confidence 0`) | 默认 `DFlash2` 相对 `MTP` |
|---|---:|---:|---:|---:|
| 非思考中文 (`ZH_NT`, 256) | `71.65 t/s` | **`86.80 t/s`** | `72.72 t/s` | **`+21.1%`** |
| 非思考代码 (`CODE_NT`, 256) | `99.86 t/s` | `106.30 t/s` | **`111.36 t/s`** | **`+6.4%`** (`c=0` **`+11.5%`**) |
| 非思考结构化 (`JSON_NT`, 384) | `84.65 t/s` | **`84.96 t/s`** | `67.38 t/s` | **`+0.4%`** |
| 非思考数学 (`MATH_NT`, 384) | `109.41 t/s` | **`120.82 t/s`** | `111.73 t/s` | **`+10.4%`** |

#### C. 无损树验证与 `wide=127` 解耦实测（`LiberShift Q4_K_S` + `kv=seal4,vision=int4`）

| 测试场景 | `D6_DECOUPLED`<br>(`--draft-tokens 6`, `wide=127`) | **`TREE_AUTO` (推荐默认)**<br>(不传 `--draft-tokens`, 8 节点树验证 + `wide=127`) | 说明 |
|---|---:|---:|---|
| 中文输出 (`ZH_NT`, 256) | **`82.82 t/s`** | `75.62 t/s` (`PLAIN` 219/219 完全一致) | 纯中文优先可加 `--draft-tokens 6` |
| 代码生成 (`CODE_NT`, 256) | `104.89 t/s` | **`106.37 t/s`** (`tpr 3.81`; `t=0.6`: `93.66`) | 树模式轮数 `83 -> 67` |
| 数学推理 (`MATH_NT`, 256) | `137.47 t/s` | **`160.65 t/s`** (`tpr 5.76`) | **`+16.9%`** 创新高 |
| 代码改写 (`COPY_EDIT`, 300) | `187.97 t/s` (`tpr 13.59`) | **`241.50 t/s`** (`tpr 15.74`) | **突破 `240 tok/s`** |
| 原文复用 (`VERBATIM_CODE`, 291) | **`402.58 t/s`** (`tpr 41.57`) | **`396.08 t/s`** (`tpr 36.38`) | **突破 `400 tok/s`** |
| `64K` 长上下文 + `MemAvailable` | — | Prefill **`1,902.6`** / Dec **`78.39 t/s`** (`MemAvail 2,750.4 MiB`) | 较非树 `64K`（`70.90 t/s`, `1,848.4 MiB`）**提速 `+10.6%` 且多省 `+902 MiB` 内存** |

### 3. 历史参考：`v0.6.4` 满上下文 32K–252K 连续压测（`UD-IQ4_XS` + `buffered PLE` + `vision=int8`）

| 压测档位 | 实际 Prompt | TTFT | Prefill | Decode | 双针召回 | 剩余 `MemAvailable` |
|---|---:|---:|---:|---:|:---:|---:|
| `32K` / `64K` / `128K` | `32K / 64K / 129K` | `21.99 / 45.65 / 96.52 s` | `1,466 / 1,411 / 1,341 t/s` | `52.0 / 48.9 / 58.6 t/s` | PASS (6/6) | `2,320 / 2,270 / 2,241 MiB` |
| `128K 续聊` (`reuse=extend`) | `129,564` (复用 `129,530`) | **`0.294 s`** | 预填 `34` tok | `47.17 t/s` | PASS | `2,240.1 MiB` |
| `200K` / `250K` | `201,925` / **`252,628 tok`** | `158.39 / 206.28 s` | `1,274.9 / 1,224.7 t/s` | `49.14` / **`49.64 t/s`** | PASS (4/4) | `2,219` / **`2,210.3 MiB`** |

---

## 快速运行 / Quick Start

1. 从 [Releases](https://github.com/hkebei/seppia-orin-sm87/releases) 或 GitHub Actions Artifact 获取编译包并核对 `SHA256SUMS.txt`（静态链接 `libstdc++` 与 `cudart`，仅动态依赖 CUDA 12.2 `libcublasLt.so.12`）。
2. 如走 **`DFlash2` 路线**，先下载 [`dari-ai/Qwen4-35B-A3B-DFlash2-Agent`](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent) 到本地目录；运行 `seppia doctor` 验证驱动与统一内存后，按模型选择对应命令：

```bash
# 路线 1A（UD-IQ4_XS 10.73 GiB PLE 推荐）：DFlash2-Agent + 512M PLE RamCache + vision=int4
MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=131072 \
LD_LIBRARY_PATH=/path/to/cuda122/lib64 \
./seppia serve /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ple-path /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --vision /path/to/mmproj-BF16.gguf \
  --drafter dflash2 --drafter-path /path/to/Qwen4-35B-A3B-DFlash2-Agent \
  --draft-tokens 6 --ple-io direct --ple-cache 512mb \
  --quant kv=seal4,vision=int4 --ctx 262144 \
  --thinking-answer-reserve 512 --thinking-loop-guard on \
  --kv-disk off --kv-host-budget off --no-kv-grow --no-qcache \
  --host 0.0.0.0 --port 8080 --model-id qwen4-35b-a3b

# 路线 1B（v0.7.0-orin3 + Swift-LiberShift Q4_K_S 推荐：双图异步 PLE + 全中文 T1 + Swift-DFlash2-Agent）
# 如需极限中文速度与再省 ~311 MiB 显存，可将 SEPPIA_ORIN_HEAD_S8TC 改为 2
CUDA_MODULE_LOADING=LAZY MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=131072 \
SEPPIA_DFLASH2_SEGMENTS=3 SEPPIA_ORIN_HEAD_S8TC=0 \
SEPPIA_ORIN_PLE_OVERLAP=1 SEPPIA_DIRECT_IO_BATCH=128 \
LD_LIBRARY_PATH=/path/to/cuda122/lib64 \
./seppia serve /path/to/Swift-Qwen4-35B-A3B-LiberShift-MACaQ-R-Q4_K_S-body.gguf \
  --ple-path /path/to/Swift-Qwen4-35B-A3B-LiberShift-MACaQ-R-Q4_K_S-ple.gguf \
  --vision /path/to/mmproj-Swift-Qwen4-35B-A3B-LiberShift-F16.gguf \
  --drafter dflash2 --drafter-path /path/to/Swift-Qwen4-35B-A3B-Dflash2-Agent \
  --ple-io direct --ple-cache 256M \
  --quant kv=seal4,vision=int4 --ctx 262144 \
  --thinking-answer-reserve 512 --thinking-loop-guard on \
  --kv-disk off --kv-host-budget off --no-kv-grow --no-qcache \
  --host 0.0.0.0 --port 8080 --model-id qwen4-35b-a3b

# 路线 2（免外置草稿模型 — 内置 MTP）：256M PLE RamCache + tau=0.75 + vision=int4
MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=131072 \
LD_LIBRARY_PATH=/path/to/cuda122/lib64 \
./seppia serve /path/to/Qwen4-35B-A3B-model.gguf \
  --vision /path/to/mmproj.gguf \
  --drafter mtp --draft-tokens 6 --min-confidence 0.75 \
  --ple-io direct --ple-cache 256M \
  --quant kv=seal4,vision=int4 --ctx 262144 \
  --thinking-answer-reserve 512 --thinking-loop-guard on \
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
git checkout 39c9e69cd93b4adba4dadad390617c4b6047fa4b
git apply /path/to/patches/seppia-orin-sm87.patch

CC=gcc-12 CXX=g++-12 CUDAHOSTCXX=g++-12 cmake --preset orin \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.2/bin/nvcc
cmake --build --preset orin --target seppia -j"$(nproc)"
```

---

## 许可证 / License

本项目仅提供针对 NVIDIA Orin (`sm_87`) 的移植补丁、部署配置与 CI 工作流，上游 [`sfumato-ai/seppia`](https://github.com/sfumato-ai/seppia) 采用 **Business Source License 1.1 (`BUSL-1.1`)**（个人非商业、学术研究或总资金/年营收低于 100 万美元的实体可免费用于生产，详见 [`LICENSE`](LICENSE)）。使用本项目补丁及预编译二进制均须遵守上游 `BUSL-1.1` 条款。
