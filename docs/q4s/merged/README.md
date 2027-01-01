# Merged CUDA benchmark · Qwen4 35B A3B Balanced v3

**Use the shared tier on a long-running server with enough free host RAM.** At 192K per slot, it cut the three-request workload from 29.88 to 23.13 seconds. The extra 23 seconds of startup would take about four such workloads to recover if those timings held. The tier pinned 20.29 GiB in addition to the rest of the process. [Build and configuration](../README.md)

## Shared tier by context reservation

Each row compares two fresh stock launches and two fresh merged launches with only the tier enabled. The second pass reversed launch order. Times in paired columns show stock → tier. The context sizes are reserved capacity per slot. The longest prompt contained 4,161 tokens.

| Capacity | GPU expert slots | Stock tok/s | Tier tok/s | Gain | Three requests (s) | Startup (s) |
|---|---:|---:|---:|---:|---:|---:|
| 64K | 7,257 | 89.63 | 96.38 | 7.5% | 24.36 → 21.99 | 15.5 → 40.6 |
| 128K | 6,147 | 81.73 | 94.28 | 15.4% | 26.96 → 22.43 | 14.5 → 36.6 |
| 192K | 5,043 | 74.65 | 91.68 | 22.8% | 29.88 → 23.13 | 21.1 → 44.1 |
| 256K | 3,961 | 64.18 | 83.33 | 29.8% | 34.90 → 25.67 | 14.5 → 35.1 |

At 256K, the two tier launches reached 86.35 and 80.30 tok/s. Stock reached 64.20 and 64.15. Both paths averaged about 8.6 swaps per engine token, but the mean wait for the adaptive worker to finish fell from 2.906 to 0.012 ms/token. Time to first token on the log prompt fell from 5.34 to 2.66 seconds. The single 192K merged control with both options disabled reached 75.65 tok/s.

## Swap ring at 192K

The ring alone averaged **68.70 tok/s versus 75.35 on stock**, down 8.8%. Mean worker join time rose from 1.72 to 2.98 ms/token. The three requests took 32.24 versus 29.82 seconds. The ring used 330.03 MiB across both GPUs. This separate test ran stock, ring, ring, stock and a disabled merged control (74.55 tok/s). All five Python outputs matched.

## Both options and automatic calibration

Two extra 192K launches with both options enabled reached **91.50 and 86.60 tok/s** (mean 89.05). Both verified shared mappings for 10,240 experts and allocated an extra 330.03 MiB for rings. Neither logged a first staged transfer. This agrees with the engine bypassing ring staging for already pinned blobs. These two launches ran last, outside the reversed order sweep. They provide no evidence of a speed benefit from adding the ring.

The separate eight-launch comparison at 192K reproduced the earlier routing experiment. Stock averaged 74.95 tok/s and the ring averaged 68.80. With automatic calibration and an initial 10% PCIe share, the shared tier averaged 83.55 tok/s. A single tier launch with the share fixed at zero reached 87.75 tok/s. A disabled merged control reached 74.15 tok/s. The main context sweep held the share at zero across both builds.

## Evidence and method

| Experiment | Launches | Timed requests | Output hashes including warm-ups |
|---|---:|---:|---:|
| Context sweep, disabled control and both options | [19](context.csv) | [57](context-trials.csv) | [76](context-outputs.csv) |
| Ring and disabled control | [5](ring.csv) | [15](ring-trials.csv) | [20](ring-outputs.csv) |
| Routing comparison | [8](comparison.csv) | [24](comparison-trials.csv) | [32](comparison-outputs.csv) |

The rerun used two RTX 3060s, a 21/19 layer split, CUDA 13.1, SM 8.6, eight verification rows, two int8 KV slots, 8,192 prefill capacity and DFlash 2 depth 6. Each server handled a 96-token warm-up followed by sequential temperature-zero requests for Python (768 output tokens), PowerShell (768) and log analysis (256). Each timed request started with zero reused prompt tokens. The two GPU readback checks passed on each card with 193 synthetic ring transfers and 640 packed experts across 40 layers.

Coding speed averages Python and PowerShell engine decode rates equally across launches. Percentages use unrounded means. Request time sums the three client durations, excluding startup and warm-up. GPU joules per token use power samples from both cards every 250 ms during timed requests. Worker timing is normalized by estimated engine tokens from rounded decode counters.

In the context files, `matches_stock` compares against stock at the same capacity and repetition. The other suites compare against their first stock launch. Python hashes matched in both paired tier comparisons at 64K and 128K. At 192K and 256K they differed. PowerShell and log outputs also varied, which can affect routing and draft acceptance. Two launches per primary configuration give limited precision. The tests do not establish output quality, concurrency performance or throughput at a filled context window.

### Binary provenance

The merged build reused unchanged objects from the local stock build and recompiled the merged engine source. The harness checked the binary hashes before and after testing. All non-stock profiles used the same executable.

| Source | Executable SHA-256 |
|---|---|
| [Stock v0.2.48](https://github.com/Gizzo/Strata/commit/0ad1f3d24c201765f14a0946cff9b4547b2c0daf) | `e54ba18bd1adb02e846faa807af052856021b5cb55400ec57be108cc214aa903` |
| [Merged fork](https://github.com/Gizzo/Strata/commit/9a7fd208c391fa702af801a59120ba2494e35ef2) | `8cb7898450f828309cf177b22636cb5e97914ff9698c0c508f88dbfe2077d053` |
