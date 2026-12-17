# Seppia `v0.7.0-orin3` & DFlash2 Drafter 4-Way A/B Benchmark Report (NVIDIA DRIVE Orin `sm_87`)

- **Date**: 2026-12-17
- **Hardware**: NVIDIA DRIVE Orin (`Tegra234 / sm_87`, 16 SMs, `204.8 GB/s` DRAM bandwidth, `28.73 GiB` usable unified RAM, `Swap = 0`, Ubuntu 20.04 `glibc 2.31`, CUDA 12.1 driver + CUDA 12.2 runtime)
- **Target Model**: `Swift-Qwen4-35B-A3B-LiberShift-MACaQ-R-Q4_K_S` (`19.67 GiB` Body + `13.11 GiB` external `Q5_0` Direct-PLE + `858 MiB` `mmproj-F16` loaded as `vision=int4`, `256K` context `kv=seal4`)
- **Engine**: `seppia v0.7.0-orin3` (upstream [`39c9e69`](https://github.com/sfumato-ai/seppia/commit/39c9e69cd93b4adba4dadad390617c4b6047fa4b) + Orin patch `b03e471`, `98 sm_87 cubins`, `0 PTX`, max `GLIBC_2.30`, `0 GLIBCXX`, `58/58` CPU CTest PASS)
- **Methodology**: Deterministic `temperature=0.0`, `seed=42`, single-instance loopback on Orin with preflight cache/nvmap shrink before every candidate group.

---

## 1. Engine Optimization: `v0.7.0-orin3` vs `v0.7.0-orin2` (B0 Baseline)

Fixed baseline drafter (`dari-ai/Qwen4-35B-A3B-DFlash2-Agent`), comparing `v0.7.0-orin2` (`B0`) against `v0.7.0-orin3` (`SEGMENTS=3`, `PLE_OVERLAP=1`, `IO_BATCH=128`, `auto-solo 2048 prefill`):

| Metric | `v0.7.0-orin2` (B0) | **`v0.7.0-orin3` (`HEAD_S8TC=0`, Default)** | `v0.7.0-orin3` (`HEAD_S8TC=2`, Chinese/VRAM) |
| :--- | :---: | :---: | :---: |
| Quick 7-task R1 / R2 Mean (tok/s) | `124.04 / 141.75` (`132.89`) | **`124.97 / 142.77` (`133.87`, `+0.74%`)** | `125.12 / 142.54` (`133.83`, `+0.71%`) |
| Pure Hardware Latency (ms/rnd) | `41.37 ms` | **`40.70 ms` (`-1.6%`)** | `40.78 ms` (`-1.4%`) |
| `zh_nt_512` R1/R2 Mean (R2 Warm) | `61.42` (`67.91`) | **`62.94` (`+2.5%`, R2 `69.20`)** | **`64.17` (`+4.5%`, R2 `70.66`)** |
| `zh_think_512` R1/R2 Mean (R2 Warm) | `65.07` (`71.00`) | **`66.31` (`+1.9%`, R2 `72.26`)** | **`69.18` (`+6.3%`, R2 `75.41`)** |
| `code_nt_256` R1/R2 Mean | `131.11` | **`141.62` (`+8.0%`)** | `141.40` (`+7.8%`) |
| `json_nt` R1/R2 Mean | `160.75` | **`160.93` (`+0.1%`)** | `157.50` (`-2.0%`) |
| `copy_edit` R1/R2 Mean | `303.75` | **`307.49` (`+1.2%`)** | `305.84` (`+0.7%`) |
| **64K NIAH T1 Decode / T2 Reuse TTFT** | `81.56 t/s` / `0.221 s` | **`92.44 t/s` (`+13.3%`) / `0.184 s` (`-16.9%`)** | `89.10 t/s` / `0.188 s` |
| **192K NIAH T2 Reuse TTFT / Decode** | `0.213 s` / `52.72 t/s` | **`0.179 s` (`-15.8%`) / `55.07 t/s` (`+4.5%`)** | `0.181 s` / `46.84 t/s` (`-11.2%`) |
| **192K Min `MemAvailable` (`Swap=0`)** | `3,846.7 MiB` | **`3,903.0 MiB` (`+56.3 MiB`)** | **`4,178.1 MiB` (`+331.4 MiB`)** |
| NIAH 64K/192K + Vision Red/Blue | `2/2` · `2/2` · `2/2` | **`2/2` · `2/2` · `2/2` PASS** | **`2/2` · `2/2` · `2/2` PASS** |

> **Hardware Roofline Note**: Warm per-round decode on `v0.7.0-orin3` (`31.4–32.0 ms/rnd`) reaches **~86%** of Orin's `204.8 GB/s` theoretical DRAM bandwidth floor (`~27.4 ms` sum across MoE, 30L GDN, and 80× HC projections). Consequently, further double-digit speedups come primarily from **matching the speculative drafter to the target model's hidden-state distribution**.

---

## 2. DFlash2 Drafter 4-Way Same-Baseline A/B (`v0.7.0-orin3` + `Swift-LiberShift`)

All 4 candidates share identical architecture (`5` layers, `block_size=8`, `selector_top_k=16`, `target_layer_ids=[19,23,27,31,35]`, `753.7 MiB` BF16 safetensors auto-quantized to `int8`). Every run locked identical `v0.7.0-orin3` binary & env vars (`SEGMENTS=3`, `HEAD_S8TC=0`, `PLE_OVERLAP=1`, `IO_BATCH=128`), changing **only** `--drafter-path`:

- **`D0_prod` (Baseline)**: `dari-ai/Qwen4-35B-A3B-DFlash2-Agent` (`SHA-256: c2f9f5cf51477acd...`)
- **`D1_omkardamame_v2`**: [`omkardamame/Qwen4-35B-A3B-DFlash2-v2`](https://huggingface.co/omkardamame/Qwen4-35B-A3B-DFlash2-v2) (`SHA-256: 2bf6c0c36ae899c1...`)
- **`D2_quant_mind_swift` (Winner)**: [`quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent`](https://huggingface.co/quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent) (`SHA-256: 0aea4af218fe7d7c...`)
- **`D3_incoai`**: [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) (`SHA-256: 9b707b7f542bedc1...`)

### 2.1 Overall & Aggregate Metrics

*(Notation: `spec_tok/rnd` = total output tokens per speculative round = `accept/rnd + 1`.)*

| Metric | `D0_prod` (Baseline) | `D1_omkardamame_v2` | **`D2_quant_mind_swift`** | `D3_incoai` |
| :--- | :---: | :---: | :---: | :---: |
| All 25-request Weighted Decode (tok/s) | `93.00` | `90.72` (`-2.4%`) | **`94.43` (`+1.5%`)** | `91.35` (`-1.8%`) |
| All 25-request `spec_tok/rnd` / `accept/rnd` | `3.506 / 2.506` | `3.410 / 2.410` | **`3.570 / 2.570`** | `3.477 / 2.477` |
| Non-`copy_edit` 23-req Weighted Decode | `82.84` | `82.02` (`-1.0%`) | **`84.89` (`+2.5%`)** | `82.05` (`-1.0%`) |
| `extra` 6 Real-Workload Hot Mean | `113.80` | `113.12` (`-0.6%`) | **`117.60` (`+3.3%`, 6/6 Win)** | `99.43` (`-12.6%`) |
| All 6 Chinese Tasks Hot Mean (`ZH6_hot`) | `73.54` | `72.48` (`-1.4%`) | **`75.43` (`+2.6%`)** | `72.58` (`-1.3%`) |
| **64K Long-Context 512-tok Decode (R1)** | `64.50` (`spr=3.042`) | `63.83` (`-1.0%`) | **`73.00` (`+13.2%`, `spr=3.430`)** | `60.50` (`-6.2%`) |
| 64K Stress Min `MemAvailable` (`Swap=0`) | `3,589.7 MiB` | `3,831.8 MiB` | **`3,638.2 MiB`** | `3,639.4 MiB` |

### 2.2 Real-Workload Suite (`extra_bench`, Warm R2; 64K is R1)

| Task | Description | `D0_prod` | `D1_omkar_v2` | **`D2_qm_swift`** | `D3_incoai` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`longctx_64k_gen512`** | 62K mixed doc + 4/4 facts, 512-tok gen | `64.50` | `63.83` (`-1.0%`) | **`73.00` (`+13.2%`)** | `60.50` (`-6.2%`) |
| **`tool_call_fc`** | Parallel OpenAI `tools` function calling (0 err) | `166.77` | `165.70` (`-0.6%`) | **`174.50` (`+4.6%`)** | `90.90` (**`-45.5%`**) |
| **`py_code_full`** | Complete Python module (768t, 100% AST) | `171.21` | `168.77` (`-1.4%`) | **`174.37` (`+1.8%`)** | `168.99` (`-1.3%`) |
| **`json_schema_strict`** | Strict `response_format` JSON Schema (0 err) | `119.48` | `119.37` (`-0.1%`) | **`120.04` (`+0.5%`)** | `118.33` (`-1.0%`) |
| **`zh_gov_long`** | Chinese strategic report (768t, non-think) | `64.24` | `64.88` (`+1.0%`) | `66.13` (`+2.9%`) | **`66.25` (`+3.1%`)** |
| **`zh_rewrite_port`** | Chinese editorial rewrite (512t, non-think) | `96.61` | `96.17` (`-0.5%`) | **`97.57` (`+1.0%`)** | `91.62` (`-5.2%`) |

### 2.3 Standard `quick` 7-Task Suite (Warm R2)

| Task | `D0_prod` | `D1_omkar_v2` | `D2_qm_swift` | `D3_incoai` |
| :--- | :---: | :---: | :---: | :---: |
| `zh_nt_256` | `74.47` | `70.50` (`-5.3%`) | `71.91` (`-3.4%`) | **`76.98` (`+3.4%`)** |
| `zh_nt_512` | **`69.19`** | `67.47` (`-2.5%`) | `68.07` (`-1.6%`) | `66.02` (`-4.6%`) |
| `zh_think_512` | `72.24` | `72.07` (`-0.2%`) | **`75.91` (`+5.1%`)** | `74.13` (`+2.6%`) |
| `code_nt_256` | **`153.76`** | `147.00` (`-4.4%`) | `144.43` (`-6.1%`) | `151.20` (`-1.7%`) |
| `math_think_384` | `139.13` | `140.36` (`+0.9%`) | `138.33` (`-0.6%`) | **`144.89` (`+4.1%`)** |
| `json_nt` | **`174.45`** | `173.93` (`-0.3%`) | `173.35` (`-0.6%`) | `173.19` (`-0.7%`) |
| `copy_edit` | **`315.25`** | `283.11` (`-10.2%`) | `270.48` (`-14.2%`) | `264.23` (`-16.2%`) |

### 2.4 Takeaways
1. **`quant-mind/Swift-Qwen4-35B-A3B-Dflash2-Agent` is the clear production winner on Swift targets**: distilled directly on Swift's `[19,23,27,31,35]` hidden states, it wins **6/6** realistic workloads (`+13.2%` on 64K 512-tok generation, `+4.6%` on parallel function calling, `+5.1%` on Chinese thinking, `+2.9%` on Chinese long-form writing) with zero VRAM overhead and `Swap = 0`.
2. **`omkardamame/DFlash2-v2`** slightly trails `D0_prod` across almost every task on a Swift target (`-0.6%` to `-5.3%`).
3. **`incoai/DFlash2`** suffers a severe **`-45.5%`** drop on real OpenAI `tools` function calling (`90.90` vs `166.77 tok/s`) and **`-6.2%`** on 64K generation — avoid for coding/tool-calling agents.
