# Seppia → NVIDIA Orin（aarch64 / sm_87 / CUDA 12.2 Toolkit + 12.1 Tegra 驱动）移植说明

- 基线：`sfumato-ai/seppia` @ `0184826d8c66d70f8e8727e40106b0bf2bb6013e`
- 补丁：`./out/seppia-orin-sm87.patch`（`git diff` 格式，共 15 个文件，+109 / −28 行）
- 应用：在基线源码根目录执行 `git apply seppia-orin-sm87.patch`

## 0. 结论

1. **round0 的编译报错只有一个根因**：nvcc 12.2 的 C++ 前端（EDG）对 libstdc++-12 的 `std::to_array` 做常量求值时出错（"attempt to access expired storage"）。`weights.h`、`kv.h`、`draft.h` 三个公共头文件用到了它，所以 dense、head、attn 下所有 `.cu`，以及 `dflash2_kernels.cu`、`qwen4/kernels.cu`、`qwen4/.../vision.cu` 共 30 个 TU 全部失败。g++-12 编译同一份头文件没问题，所以 `.cpp` 都过了。修复办法是把它们改成显式的 `std::array<T, N>{{...}}` 聚合初始化，**不再做任何常量期函数调用**。
2. **Tegra 统一内存上存在"重复计账"**，共四处：MoE 专家卸载到锁页内存、主机 KV 停车层自动分配、PLE 表锁页拷贝、规划时用 `cudaMemGetInfo` 估算空闲内存。四处都已改成在集成显卡（`cudaDevAttrIntegrated==1`）上不会被重复计账的行为，独显上的行为完全不变。
3. **已经验证的**：补丁能在全新解压的 tarball 上 `git apply`，应用后的源码树与我的工作树逐字节一致；11 张名称表修改前后逐项一致（g++ 编译运行对比 + `static_assert`）；仓库自带的 `perf_lint.py --strict` 0 违规；改动过的主机侧文件用 g++ 做了语法检查。
   **没能验证的**：本机是 x86_64，**没有 nvcc / CUDA Toolkit，也没有 Orin 硬件**。所以 nvcc 12.2 的完整编译、ptxas、链接、运行时显存数据，都需要在你的 ARM64 构建容器和 Orin 上复核（命令见 §5、§6）。

## 1. 编译报错根因（round0 日志）

| 现象 | 根因 | 修复 |
|---|---|---|
| `weights.h(61/80/104)`、`kv.h(31)`、`draft.h(28)`：`error: expression must have a constant value`，附注 `#2700-D attempt to access expired storage`（libstdc++ `<array>` 第 480 行） | 在 nvcc 12.2 的 EDG 前端里，`inline constexpr auto x = std::to_array<P>({...})` 的初始化会经过 libstdc++-12 里 lambda + `index_sequence` 的实现（按引用捕获一个临时数组，再 `std::move`），EDG 把临时数组的生命周期判断错了 | 改成 `std::array<P, N>{{ ... }}`：纯聚合初始化，不调用任何函数；类型仍是 `std::array<std::pair<std::string_view, E>, N>`，`lookup_name/lookup_value` 等调用方零改动 |
| 同一类写法还出现在 `gpu.h`、`edit.h`、`engine.h`、`models/common/model.h` | round0 里没有 `.cu` 包含这几个头，所以没报错；但 inkling2 的 kernel 在 round0 根本没被编译（见下条），无法排除它会包含 | 一并改掉，防止下一轮再出现同样的错 |
| `.cpp` 里的 `std::to_array`（`inkling2/name_map.cpp`、`cli/serve.cpp`） | 只由 g++ 编译，round0 已通过 | **不改**（按"只改必须改的"原则） |

N 值是用脚本按条目数写入的，再用 g++ 对修改前后的头文件各编译一个"打印全部表"的程序，输出逐字节一致：dense 14、expert 15、exl3 2、kv 12、draft 6、preset 5、vision 6、edit 4、reuse 4、finish 4、arch 7。

**round0 没覆盖到的 TU**：-k 0 日志里，`src/models/inkling2/*`（含 5 个 draft kernel 和 vision kernel）、`src/engine/live.cpp`、`src/engine/validate.cpp`、`src/cli/*.cpp` 从未进入编译（它们依赖的目标先失败了），`kernels/moe/*_120a.cu` 在 sm_87 下按设计不参与构建。我对它们做了静态审计：
- 内联 PTX：`griddepcontrol`、`barrier.cluster`、`mapa`、`st.async`、`mbarrier.*`（sm_90）都包在 `__CUDA_ARCH__ >= 900` 里；`cvt.*e4m3x2`、`mma ... e4m3`（sm_89）都包在 `>= 890` 里，sm_87 走软件路径；e2m1/Blackwell 指令有 `SEPPIA_HAS_BLACKWELL_*` 守卫。inkling2 kernel 只用了 `tanh.approx`、`atom/ld.acquire/st.release.gpu`、`nanosleep`（sm_70/75 就有）。
- CUDA 12.3+ API：`cudaGraphConditionalHandle`、`cudaStreamBeginCaptureToGraph`、`cudaGraphAddNode`（conditional）、`cudaGraphSetConditional` 都在 `CUDART_VERSION >= 12080` 守卫里，12.2 下不会编译进来；`gpu::read()` 在 12.2 下令 `has_graph_conditionals=false`。L2 hints 需要 13.4 Toolkit，自动关闭。PDL / cluster 仅在 cc≥90 时启用，`max_potential_cluster_size()` 因 `cc>=90 &&` 短路求值，在 87 上不会被调用。
- ARM64 主机代码：x86 intrinsics（`immintrin`、`__cpuid`、NT copy）全部有 `__x86_64__` 守卫，round0 中这些文件在 ARM64 上已编译通过；未编译的 cli/engine/inkling2 里没有 x86 专用代码。
- **残余风险**：EDG 在一个 TU 出错后，可能不会继续做模板实例化和后端（cicc/ptxas），所以这 30 个 TU 和 inkling2 的 kernel 有可能出现新的实例化期或 ptxas 报错。静态审计没有发现，但只有真正跑一遍 nvcc 才能确认。

## 2. CUDA 12.2 Toolkit / 12.1 驱动 / sm_87 仅 SASS

- **0 PTX**：架构必须写 `CMAKE_CUDA_ARCHITECTURES=87-real`。写成 `87` 时，CMake 会生成 `code=[compute_87,sm_87]`，也就是把 PTX 一起嵌进去；而 12.2 生成的 PTX 在 12.1 驱动上无法 JIT。round0 日志里的 `code=[sm_87]` 说明当时已经用了 `87-real`。新增的 `orin` preset 固定使用 `87-real`。
- **`SEPPIA_PORTABLE_RUNTIME`（新增 CMake 选项，默认 OFF，`orin` preset 中为 ON）**：
  - 用 `CUDA::cudart_static` 代替 `CUDA::cudart`，目标机不需要部署 libcudart.so.12；
  - 对 GNU、以 CXX 为链接语言的可执行文件加 `-static-libstdc++ -static-libgcc`。原因：g++-12 产出的二进制需要 `GLIBCXX_3.4.30`，而 Ubuntu 20.04 系统自带的 libstdc++ 没有这个版本。
  - glibc ≤ 2.31 不需要额外处理：构建容器本身就是 glibc 2.31，链接出来的符号版本不会超过它。
  - 只对 CXX 链接生效：`seppia` 主程序就是 CXX 链接。纯 `.cu` 的测试小工具 `vram_balloon` 由 nvcc 链接，不加这两个 flag（它不在发布物里）。
- **仍为动态依赖**：`libcublasLt.so.12`（来自 12.2 Toolkit）需要放到 `seppia` 同目录（`BUILD_RPATH=$ORIGIN`）或 `../lib`（`INSTALL_RPATH`）。`libcuda.so.1` 由 cudart 和 `core/heap.cpp` 在运行时 dlopen，用的是目标机的 Tegra 驱动。
- **需要上机确认**：12.2 的 cudart 跑在 12.1 驱动上，依赖 CUDA 的"次版本兼容"。这在 Tegra/JetPack 上是否成立，取决于具体的 L4T 版本和是否装了 cuda-compat 包，我无法在本机验证。请在 Orin 上先跑 `./seppia doctor`，或任意 CUDA 调用确认 `cudaGetDeviceCount` 成功。12.2 新增的 API 在 12.1 驱动上会返回 `cudaErrorCallRequiresNewerDriver`；代码里没有用到 12.2 才有的 runtime API（全部 runtime 调用都已列出核对过，12.3+ 的都在 12.8 守卫里）。

## 3. Tegra non-VMM 与 28.7 GiB 统一内存（防重复计账 OOM）

背景：Orin 的 CPU 和 GPU 共用同一块物理内存。原代码默认把"显存"和"主机内存"当成两个独立的池子分别规划。在 Orin 上，这两笔预算会算在同一块 RAM 上，于是计划值超过实际物理内存，最终被 Linux OOM killer 杀掉。

| # | 位置 | 原行为（独显假设） | Orin 上的问题 | 修改后（仅当 `cudaDevAttrIntegrated==1`） |
|---|---|---|---|---|
| 1 | `src/core/memory.{h,cpp}` | — | — | 新增 `cuda::is_integrated(int device=-1)`，按设备缓存结果，没有 CUDA 设备时返回 false |
| 2 | `src/core/heap.cpp` `probe_vmm()` | 只要设备属性报告 VMM 可用，就走 `cuMemAddressReserve/cuMemCreate/cuMemMap` | Tegra 的 VMM 支持不完整或行为不同，失败时 `grow()` 直接抛异常 | 用驱动 API 查 `CU_DEVICE_ATTRIBUTE_INTEGRATED`，集成显卡一律视为不支持 VMM，走已有的 `cudaMalloc` slab 回退；`--kv-grow` 会被自动关闭，日志提示改为 "e.g. Windows TCC, Tegra iGPU" |
| 3 | `src/engine/live.cpp` `free_vram_bytes()`（`resolve_options` 和 `fit_ctx_or_throw` 共用的唯一入口） | 直接用 `cudaMemGetInfo` 的 free | 在 Tegra 上这个值和主机 RAM 是同一个池子；而且它通常不把可回收的 page cache 算作空闲（比如刚 mmap 读过的 GGUF），所以偏低，会误导规划器去做"卸载" | 改为 `min(主机 effective_available, total)`：读 `/proc/meminfo` 的 MemAvailable，已经做了 cgroup 截断，也支持 `SEPPIA_HOST_RAM_MB` 覆盖；读不到时回退到原值。其余运行期的 `cudaMemGetInfo` 调用点（KV 增长、pruned unembed 等）**保持原样**，在 Tegra 上偏保守，但安全 |
| 4 | `src/models/qwen4/load.cpp` `plan_moe_residency()` | 显存放不下时，把 MoE 专家整层搬到锁页主机内存（`host_layers`），或者"锁页全量备份 + GPU 缓存槽"（`cache_layers`） | 在统一内存上，这样做**一个字节都省不下来**，`cache_layers` 反而会多占"锁页备份 + GPU 槽"两份，属于典型的重复计账 | 集成显卡上令 `pin_budget = 0`：模型放得下就全部常驻；放不下就在**加载前**明确报错，给出缺口 MiB 数，并建议减小 `--ctx`、改用 `kv=seal2` 或换更小的量化，而不是等到 OOM killer 动手。显式指定 `--moe-host-mb` 同样会得到这个报错 |
| 5 | `src/tier/make.cpp` `tier::make()` auto 模式 | 自动锁页 `min(max(2×快照, RAM/4≤32G), RAM/2)` 用作 KV 停车层；在 28.7 GiB 机器上约 7 GiB 起步 | 这是从同一块 RAM 里再锁出一块不可回收的内存，"停车"本质上只是在同一块 DRAM 里复制一份 | 集成显卡 + `auto` 时只用磁盘层（`--kv-disk`），打印 info 日志。显式写 `--kv-host-budget SIZE`（fixed）仍按用户意愿执行 |
| 6 | `src/models/qwen4/load.cpp` PLE 加载 | iq4_nl 单分片时：从 mmap 拷贝到 `cudaHostRegister` 锁页内存走 UVA 零拷贝；否则在 RAM 有余量时 mmap 并整表预取 | 拷贝期间 page cache 和锁页副本两份同时驻留，之后锁页那份还要常驻、不可回收，后续 KV / MTP / DFlash2 的分配会因此 OOM | 集成显卡默认**跳过 UVA 锁页和整表预取，直接走 `enable_direct_io()`**：O_DIRECT 4 KiB 对齐读盘，`advise_dontneed` 释放 page cache，日志显示 `PLE io=direct (... 0 B host RAM)`。perf note 文字注明了原因。设 `SEPPIA_PLE_PREFAULT=1` 可以恢复上游的 RAM 常驻行为（适合内存充裕、追求速度的场景）|

PLE 直读路径已核查：`gather_rows_raw` 在 direct 模式下，经每线程一个对齐 bounce buffer，`pread(O_DIRECT)` 读到容量有限的 pinned staging ring，再异步拷到设备，不碰 mmap 页；预取线程（`pretouch_ple_async`）在 direct 模式下直接返回。如果文件系统不支持 O_DIRECT（遇到 `EINVAL`），会回退到从 mmap 拷贝。这时就不再是 0 占用（只占可回收的 page cache），日志会显示 `O_DIRECT unavailable`。

**取舍（需要你决策时参考）**：
- PLE 直读的代价是每个 token 都要多做若干次小块 NVMe 随机读，解码速度可能低于 UVA 零拷贝，具体差多少无法在本机测量。内存余量足够时可以设 `SEPPIA_PLE_PREFAULT=1` 做 A/B 对比。
- 关闭 VMM 后，KV 按拟合出的 ctx 一次性连续分配，不再弹性增长。所以 Orin 上建议 `--ctx auto` 或一个适中的固定值，不要照搬 README 里 24 GiB 独显的 `--ctx 1048576` 配置。
- 在统一内存上，`--embed-host` 不会省内存（只是换个位置放）。我的建议是 Orin 上不必加它。这是分析结论，没有实测。

## 4. 改动文件清单

```
CMakeLists.txt            SEPPIA_PORTABLE_RUNTIME 选项 + SEPPIA_CUDART 变量
CMakePresets.json         新增 configure/build preset "orin"（87-real，portable runtime，不构建测试）
include/seppia/{weights,kv,draft,gpu,edit,engine}.h, src/models/common/model.h
                          std::to_array → std::array<T,N>{{...}}
src/core/memory.{h,cpp}   cuda::is_integrated()
src/core/heap.cpp         集成显卡视为不支持 VMM
src/engine/live.cpp       统一内存下的空闲内存口径；VMM 提示文字
src/models/qwen4/load.cpp 统一内存下 MoE 卸载预算置 0 并给出明确报错；PLE 默认走直读
src/tier/make.cpp         统一内存下 auto 主机 KV 停车层改为只用磁盘
```
没有新增注释（仓库约定"zero prose comments"），没有改任何 kernel。

## 5. 推荐的 CMake 配置与构建命令（ARM64 Ubuntu 20.04 构建容器）

```bash
git apply /path/to/seppia-orin-sm87.patch      # 在基线 0184826d 的源码根目录执行

cmake -S . -B build/orin -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc-12 \
  -DCMAKE_CXX_COMPILER=g++-12 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_HOST_COMPILER=g++-12 \
  -DCMAKE_CUDA_ARCHITECTURES=87-real \
  -DSEPPIA_ENABLE_CUDA=ON \
  -DSEPPIA_PORTABLE_RUNTIME=ON \
  -DSEPPIA_BUILD_CLI=ON \
  -DSEPPIA_BUILD_TESTS=OFF
cmake --build build/orin -j"$(nproc)"
```

等价的 preset 写法：

```bash
CC=gcc-12 CXX=g++-12 CUDAHOSTCXX=g++-12 cmake --preset orin
cmake --build --preset orin
```

如需同时构建 GPU 测试（在 Orin 上跑 l0），把 `-DSEPPIA_BUILD_TESTS=ON` 打开即可。如果构建机内存吃紧（大 kernel 如 `wgemm.cu` 编译时很占内存），把 `-j` 调小。

### 构建产物验收（在构建容器里执行）

```bash
B=build/orin/seppia
cuobjdump --list-ptx "$B"                                  # 期望：无输出（0 PTX）
cuobjdump --list-elf "$B" | grep -v sm_87                  # 期望：无输出（只有 sm_87 SASS）
objdump -T "$B" | grep -oE 'GLIBC_[0-9.]+' | sort -Vu | tail -1   # 期望：≤ GLIBC_2.31
objdump -T "$B" | grep -c GLIBCXX                          # 期望：0（libstdc++ 已静态链接）
readelf -d "$B" | grep NEEDED                              # 期望：没有 libstdc++ / libgcc_s / libcudart；有 libcublasLt.so.12
```

## 6. 目标机运行建议（Qwen4-35B-A3B UD-IQ4_XS）

```bash
# 部署：seppia 与 12.2 Toolkit 的 libcublasLt.so.12 放在同一目录
./seppia doctor

# Native MTP + int8 KV + 自动拟合上下文 + NVMe KV 停车
./seppia serve ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --drafter mtp --quant kv=int8 --ctx auto --kv-disk auto --port 8003

# DFlash2 + seal2 KV（更省 KV 内存）
./seppia serve ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --drafter dflash2 --drafter-path ./Qwen4-35B-A3B/DFlash2 \
  --quant kv=seal2 --ctx auto --kv-disk auto --port 8003
```

上机时请检查这几行日志：
- `cuda: VMM unavailable on device (e.g. Windows TCC, Tegra iGPU)`：说明非 VMM 回退生效；
- `qwen4: PLE io=direct (... 0 B host RAM)`：说明 PLE 零占用路径生效；
- `auto host KV parking disabled: integrated GPU shares host RAM`：说明主机 KV 停车层已关闭；
- 不应出现 `MoE offload` / `pinned host RAM for MoE offload`。如果出现"needs X MiB more than the Y MiB unified memory budget"，说明这个 ctx/KV 组合在 28.7 GiB 上放不下，按提示调小即可。

建议上机时用 `free -m` 或 `tegrastats` 观察峰值内存，确认留有余量。模型、KV、MTP/DFlash2 各自的实际字节数，我在本机无法测量，以 `[seppia:perf]` 输出和实测为准。

## 7. 可调开关汇总（统一内存相关）

| 开关 | 作用 |
|---|---|
| `SEPPIA_PLE_PREFAULT=1` | Orin 上恢复 PLE 的 RAM 常驻（UVA 锁页或 mmap 预取） |
| `--kv-host-budget SIZE` | 强制开启指定大小的锁页主机 KV 层（会占用统一内存，慎用） |
| `SEPPIA_HOST_RAM_MB=N` | 人为限定规划时可见的主机内存（同时影响 Orin 上的空闲内存口径），可用来给系统其他进程预留内存 |
| `--vram-budget SIZE` | 进一步收紧规划预算 |

---

## 补充：`SEPPIA_PLE_BUFFERED=1`（按需页缓存 PLE）

在统一内存上，`PLE` 默认走 `O_DIRECT`（避免锁死 10.73 GiB 内存）。实测在 Orin 虚拟化块设备上每次 `O_DIRECT` 随机读约 `0.30–0.71 ms`，会拖慢高频 token 解码（5 题总 decode `60.03 tok/s`）。

在 `src/models/qwen4/load.cpp` 增加环境变量 `SEPPIA_PLE_BUFFERED=1`（配合 `SEPPIA_PLE_PREFAULT=0`）：
- 跳过 `enable_direct_io()`，保留 `PleIoMode::mmap`，调用 `start_prefault()` 时因 `SEPPIA_PLE_PREFAULT=0` 仅执行 `madvise(MADV_RANDOM)` 而不启动后台预读线程；
- 热行以纳秒级命中 Linux 内核可回收页缓存（page cache），不锁页，内存吃紧时内核自动回收；
- Orin 实测 5 题总 decode 从 `60.03 tok/s` 跃升至 **`97.69 tok/s`（`+62.7%`）**，`252,628` tok 满长上下文连续压测 `MemAvailable >= 2,210 MiB`、`Swap = 0`。
