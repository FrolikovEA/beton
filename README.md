<p align="center"><img src="beton-ui/static/logo.svg" width="72" alt="beton logo"></p>

<h1 align="center">beton</h1>

<p align="center"><b>An LLM inference engine for AMD Radeon GPUs.</b></p>

<p align="center">Measured so far: a 125B-parameter model on a 16 GB card at ≈82 tok/s (RX 9060 XT, Windows 11).</p>

<p align="center">English · <a href="README.ru.md">Русский</a></p>

beton is a fork of [Strata](https://github.com/niko1221/strata) (release 0.2.29, engine 0.1.78) for AMD GPUs only: it builds with ROCm/HIP, and the CUDA code is removed. The model measured here is [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next), a mixture-of-experts model with 125B parameters (6B active per token) plus a 51B n-gram embedding.

## Supported GPUs

| AMD family | Build targets | Status in beton |
|---|---|---|
| RDNA4 | `gfx1200`, `gfx1201` | `gfx1200` built, run and measured; `gfx1201` not tested |
| RDNA3 / 3.5 | `gfx1100`–`gfx1103`, `gfx1150`, `gfx1151` | inherited from Strata, not tested |
| RDNA2 | `gfx1030`, `gfx1031` | inherited from Strata, not tested |

The tuning work so far was done on one machine, an RDNA4 card with a Zen 5 CPU. All numbers below come from it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/beton/media/results-en-dark.svg">
  <img src="docs/beton/media/results-en-light.svg" alt="Prompt processing 757 to about 1,085 tok/s; generation about 68 to about 82 tok/s (not a controlled comparison); prompt cache reuse 49% to 81%.">
</picture>

## Results

| What | Strata 0.1.78 on this PC | beton | How it was compared |
|---|---:|---:|---|
| Prompt processing, 8.5K tokens | 757 tok/s | **≈1,085 tok/s** (+43%) | same PC, same prompt |
| Generation | ≈68 tok/s (63–71) | **≈82 tok/s** | \* not a controlled A/B |
| Prompt tokens served from cache, agent session | 49% | **81%** | a cache size setting, two different real sessions |

\* The baseline is 9 answers of 512 tokens (2026-12-10). The beton figure is 9 answers of 1,024 tokens (2026-12-12). Both use the DFlash2 speculative drafter. The baseline is also the downloaded release binary, while beton is built from source: with the three decode switches below turned off, the source build already did 72.8 tok/s. So not all of this gap comes from the changes listed here. The RAM speed may also have differed between the two days: it was 4800 MT/s when the work started and 6400 MT/s on 2026-12-12.

Strata does the heavy lifting of fitting a model this size onto a 16 GB card: the unmodified baseline already ran it at ≈68 tok/s. The list below is what beton adds.

## Controlled measurements

Three interleaved pairs of runs through the server, 3 requests × 1,024 tokens each, unless noted.

| Change | Before → after | Output |
|---|---|---|
| Three gfx12 decode switches on for Windows (`HIP_FAST_DEC`, `ADAPT_FETCH`, drafter WMMA attention) | 72.8 → 76.0 tok/s (**+4.4%**) | not bit-exact |
| Transposed gated-residual butterfly, 24 adaptive swaps per round, pinning retry | 73.7 → 77.8 tok/s (**+5.6%**) | kernel bit-exact, full run not compared |
| FP16 recurrent (GDN) state | 78.7 → 80.7 tok/s (**+2.5%**) | **lossy**, on by default |
| New IQ4_XS dense kernel and per-format unroll table | 32.52 → 31.99 ms per window (**−1.6%**) | bit-exact |
| One-batch CPU pool call for the `Q2_0` down projection | 32.35 → 31.89 ms per window (**−1.4%**) | bit-exact |
| Drafter GEMM variant table for cards with ≤16 WGP | 32.24 → 31.98 ms per window (**−0.8%**) | bit-exact |

Do not add these percentages together: they were measured on different days against different bases, and the same binary drifts by about 3% between days.

In microbenchmarks the new unroll table cut a `Q6_K` projection from 61 to 43.7 µs (−28%) and an `IQ4_XS` one from 57.5 to 49.7 µs (−14%).

## What changed

**Already in Strata as opt-in, now on by default after measuring it on RDNA4**

- Matrix-core (WMMA) prompt attention on Windows. Upstream leaves it off there because it had only been measured on Linux; `STRATA_HIP_WMMA=1` enables it upstream. This is the +43% on prompts.
- `HIP_FAST_DEC` and `ADAPT_FETCH` on discrete gfx12 cards with 16 GiB or less.

**New in beton**

- WMMA attention for the DFlash2 drafter on gfx12, a Q4 GEMM variant table for small cards, and an FP16 KV ring (−40 MiB VRAM).
- A new dense `IQ4_XS` kernel for gfx12 and fixed unroll factors for the other formats.
- Faster hyper-connection reads: transposed butterfly and a split 8-bit layout applied at load time.
- FP16 GDN state.
- One-batch CPU expert pool call, a smaller adaptive-tier swap budget on Windows, and a retry for partial memory pinning.
- AMD only: CUDA-only code was removed. CUDA builds stop with an error.
- [Beton UI](beton-ui/): a small web interface to load, unload, chat and watch the machine.

The model files are not modified. Weight re-layouts happen in memory at load.

## Quality

| Change | Check against the previous output |
|---|---|
| Dense kernels, hyper-connection kernels, CPU pool, drafter table and ring | bit-exact |
| FP16 GDN state (`STRATA_GDN_H16=0` turns it off) | 95.92% top-1 agreement with FP32, KL 0.0147 over 4,995 positions |
| WMMA prompt attention (`STRATA_HIP_WMMA=0`), fast decode switches | low bits differ; no KL figure recorded |

No task benchmarks (code, reasoning) were run for the lossy changes.

## What did not work

- Splitting single-token CPU experts across threads: 16–58% slower.
- A GPU layout for `Q2_0` written for AMD: 0.67–0.77× the speed.
- Prefetching into L3: slower overall, it took RAM bandwidth away from PCIe.
- Drafter confidence 0.5 or 0.7 instead of 0.35: 71.8 and 69.5 against 74.1 tok/s.
- 4-bit hyper-connection up rows: KL 0.13.

## Where the limit is now

- The CPU expert pool is bound by system memory bandwidth (≈43–46 GB/s).
- The dense GPU kernels already read at 265–308 GB/s of a measured ≈318 GB/s ceiling.

## Test machine

| | |
|---|---|
| GPU | Radeon RX 9060 XT 16 GB (gfx1200), PCIe 5.0 x16 |
| CPU | Ryzen 9 9900X (Zen 5, 12 cores) |
| RAM | 64 GB DDR5 (2 × 32 GB), see the note on speed under Results |
| OS, toolchain | Windows 11, ROCm 10.2.0a20260930 |
| Model | [ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) `IQ2_XS`, 68 GB on disk |

## Build and run

You need Windows 11, the AMD driver, Python 3.10+, Git, Visual Studio Build Tools with the C++ workload, about 7 GB for the ROCm toolchain and 68 GB for the model.

These steps follow the code but have not been re-tested from a fresh clone.

Build the engine. Set the architecture of your card (`gfx1200` is the RX 9060 XT, the only one tried):

```powershell
$env:STRATA_HIP_ARCHS = "gfx1200"; .\terminal\tools\hip\build_windows.bat
```

Install it with the model and the drafter (this downloads the model):

```powershell
.\START-HERE.bat --family qwen --model IQ2_XS --drafter dflash2 --prebuilt "$PWD\dist" --yes --no-start
```

Start the interface and press **Start model**:

```powershell
.\beton-ui\start-ui.bat
```

For long agent sessions with 64 GB of RAM, add `"--conversation-cache-mib", "3072"` to `args` in `terminal\strata-iq2_xs.json`.

Do not run `strata generate` on this card: on the test machine it crashed the driver and then Windows. Use the server.

Do not run `UPDATE.bat`: this fork removes files that upstream still changes.

## Beton UI

![Beton UI](docs/beton/media/ui.png)

It is plain Python standard library and a static page.

## Details

- [Engineering journal](docs/beton/AMD_RDNA4_JOURNAL.ru.md) (Russian): every experiment, including the rejected ones, with numbers.
- [Benchmark tools](tools/rdna_bench/) for the dense kernels and the VRAM ceiling.
- [Upstream Strata README](README.strata.md).
- [Model card on Hugging Face](https://huggingface.co/Frolikov/beton-Qwen3.8-Flash-Next-RX9060XT) (no weights).

## Credits and licences

- The engine is [Strata](https://github.com/niko1221/strata) by Niko1221 and contributors, under the [MIT licence](LICENSE). Third-party notices stay in their folders.
- The model is [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by Qwen, under the [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE). Its weights are not part of this repository.
- The GGUF quantization is by [ISTA-DASLab](https://huggingface.co/ISTA-DASLab).
