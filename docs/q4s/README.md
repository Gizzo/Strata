# Q4S expert transfers on two RTX 3060s

For a long-running Linux CUDA server with enough free host memory, try the **shared split tier** first. It keeps a page-locked copy of every expert, including those initially resident in VRAM. After eviction the engine can upload an expert again from the same contiguous source. At 192K per slot, the [merged build](merged/README.md) raised mean coding decode from 74.65 to 91.68 tokens/s. Mean startup rose from 21 to 44 seconds.

The **swap ring** stages two-part uploads through 64 reusable pinned buffers per device. CUDA events protect buffer reuse. It used much less host RAM but added a CPU copy on each staged promotion. Leave it off unless investigating transfer costs.

## Build and configure

Start at the root of this fork. The example targets Linux, CUDA and SM 8.6 GPUs. Use the resulting native engine in your existing Q4S serving profile. The upstream installer downloads a different binary.

```bash
cmake -S engine -B build-q4s -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4s --target strata -j8
build-q4s/strata --help 2>&1 | grep q4s-split-tier
```

For a two-GPU Balanced v3 profile, use the following **native engine argument fragment**. Keep the existing pack, weights, expert profile, draft model and serving arguments. Replace duplicate settings. Select two GPUs and configure two parallel slots in the launcher. The automatic split placed 21 layers on one card and 19 on the other in these tests.

```json
[
  "--layer-split", "auto", "--batch", "2",
  "--max-context", "196608", "--kv", "int8", "--prefill", "auto",
  "--draft", "dflash2", "--spec", "6",
  "--pcie-frac", "0", "--q4s-split-tier"
]
```

| Experiment | Settings relative to the example |
|---|---|
| Baseline | Remove `--q4s-split-tier` and unset both opt-in variables. |
| Shared tier | Use the example or replace the flag with `STRATA_Q4S_SPLIT_TIER=1`. Leave the ring unset. |
| Ring only | Use the baseline with `STRATA_Q4S_SWAP_RING=1`. |

The flag takes no value. The separate `--pcie-frac 0` setting keeps direct GPU reads for misses at zero. Cache uploads still cross PCIe. Restart the engine after changes. Test each option separately.

Check for `shared alias verified` on each GPU and a `strata split tier:` summary with the expert count and bytes. The measured pack had 10,240 experts. The tier reserves at least the larger of 3 GiB or 10% of the host memory limit as headroom. Raise this reserve with `STRATA_Q4S_PCIE_TIER_KEEP_MIB` or cap the allocation with `STRATA_Q4S_PCIE_TIER_MIB`. Setting `STRATA_Q4S_PCIE_TIER=0` vetoes the tier. An insufficient budget or failed allocation leaves the original source in use. An incomplete mapping or inconsistent alias stops startup. Ring initialization failure falls back to ordinary copies.

## Merged build

[Full results and per-request data](merged/README.md) cover the merged CUDA engine and a fresh stock baseline. Both passes showed faster coding decode with the shared tier at all four context reservations. At 256K, the three timed requests took 25.67 seconds with the tier versus 34.90 seconds on stock. Loading the tier added about 21 seconds to startup on average at this capacity.

## Earlier feature builds

These runs compare separate feature builds with locally compiled [v0.2.48 source](https://github.com/Niko1221/Strata/commit/0ad1f3d24c201765f14a0946cff9b4547b2c0daf). They predate the merge. No run here measures both options enabled together.

### Shared tier by reserved context

[17 launches and activation checks](context.csv) · [CLI revision](https://github.com/Gizzo/Strata/commit/36ce44962867d0d12e56e58a3cb576428ac18845)

| Per slot | GPU expert slots | Stock tok/s | Tier tok/s | Gain | Three requests, stock → tier (s) | Startup, stock → tier (s) |
|---|---:|---:|---:|---:|---:|---:|
| 64K | 7,257 | 89.55 | 96.50 | 7.8% | 24.25 → 21.85 | 15.5 → 44.6 |
| 128K | 6,147 | 82.68 | 94.03 | 13.7% | 26.66 → 22.62 | 14.5 → 38.7 |
| 192K | 5,043 | 74.33 | 89.43 | 20.3% | 30.10 → 23.75 | 20.0 → 46.1 |
| 256K | 3,961 | 64.53 | 83.40 | 29.3% | 34.64 → 25.60 | 15.0 → 38.1 |

Each configuration ran twice with fresh servers and reversed order on the second pass. A single 192K flag-off control reached 75.65 tok/s. All eight enabled launches pinned 21,784,248,576 bytes (20.29 GiB) in addition to other process memory. Larger KV reservations left fewer experts in VRAM. At 256K the adaptive worker join fell from 2.832 to 0.023 ms per engine token even as swaps rose from 8.44 to 8.82 per token.

### Swap ring at 192K

In the [five-launch ring test](ring.csv), two stock launches averaged 74.18 tok/s and two ring launches averaged 65.40 tok/s, **11.8% slower**. The disabled control reached 74.65 tok/s. The ring used 330.03 MiB total. Mean worker join increased from 1.750 to 3.656 ms/token. All five Python outputs matched.

An [earlier eight-launch comparison](comparison.csv) tested automatic calibration for the tier (`tier`, `tier2`), one zero-share tier run (`fixed`), a disabled tier control, stock and ring builds. Its routing settings differ, so the tables above exclude those runs.

### Method and limits

- Qwen4 35B A3B Balanced v3 on two RTX 3060s, CUDA 13.1, SM 8.6, eight verification rows, DFlash 2 depth 6, int8 KV and two slots. The context sweep and ring test used zero PCIe share with calibration off.
- Each server warmed up for 96 tokens. Sequential temperature-zero requests generated 768 tokens each for Python and PowerShell, then 256 tokens for a 4,161-token synthetic log prompt. The prompts did not fill the reserved contexts.
- `mean_code_tps` averages the two coding decode rates. Gains use unrounded launch means. `seconds` sums client times for all three requests excluding startup and warm-up. `log_ttft` is in seconds. GPU energy uses 250 ms power samples and excludes CPU and idle gaps. Adaptive delay sums wait and worker join per estimated engine token.
- Earlier GPU checks passed 193 synthetic ring transfers per card, including wraparound and padding, and 640 real expert comparisons per card across 40 layers. Python output hashes matched across paired stock and tier runs at 64K and 128K but differed at larger reservations. PowerShell and log outputs varied. Token differences can affect draft acceptance and routing. These small samples leave output quality, full-window performance and concurrent throughput open.
