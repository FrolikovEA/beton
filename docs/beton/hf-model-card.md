---
language:
  - en
  - ru
tags:
  - strata
  - beton
  - amd
  - rdna4
  - windows
  - benchmark
---

# beton: an LLM inference engine for AMD GPUs

**Measured so far: ≈82 tok/s with a 125B-parameter mixture-of-experts model (6B active per token) on a 16 GB card**, an RX 9060 XT under Windows 11.

beton is a fork of [Strata](https://github.com/niko1221/strata) (release 0.2.29, engine 0.1.78) for AMD GPUs only, built with ROCm/HIP. It has build targets for RDNA2, RDNA3/3.5 and RDNA4; only `gfx1200` (RDNA4) has been run and measured.

**This repository holds no weights.** It records how beton runs an unmodified third-party quantization: [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF), `IQ2_XS`, 68 GB. The base model is [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next).

![Results](results-en-light.svg)

## Results

| What | Strata 0.1.78 on this PC | beton | How it was compared |
|---|---:|---:|---|
| Prompt processing, 8.5K tokens | 757 tok/s | ≈1,085 tok/s | same PC, same prompt |
| Generation | ≈68 tok/s (63–71) | ≈82 tok/s | \* not a controlled A/B |
| Prompt tokens served from cache, agent session | 49% | 81% | a cache size setting, two different sessions |

\* The baseline is 9 answers of 512 tokens, the beton figure is 9 answers of 1,024 tokens on another day. Both use the DFlash2 speculative drafter. The baseline is also the downloaded release binary, while beton is built from source: with the three decode switches below turned off, the source build already did 72.8 tok/s. So not all of this gap comes from the changes listed here. The RAM speed may also have differed between the two days: it was 4800 MT/s when the work started and 6400 MT/s on 2026-12-12.

Strata does the heavy lifting of fitting a model this size onto a 16 GB card. The prompt speed-up comes from matrix-core attention that Strata already ships as an opt-in on Windows (`STRATA_HIP_WMMA=1`); beton measured it there and turns it on by default.

## Controlled measurements

Three interleaved pairs of runs through the server.

| Change | Before → after | Output |
|---|---|---|
| Three gfx12 decode switches on for Windows | 72.8 → 76.0 tok/s (+4.4%) | not bit-exact |
| Transposed gated-residual butterfly, adaptive swap budget, pinning retry | 73.7 → 77.8 tok/s (+5.6%) | full run not compared |
| FP16 recurrent (GDN) state | 78.7 → 80.7 tok/s (+2.5%) | **lossy**, on by default |
| New IQ4_XS dense kernel and unroll table | 32.52 → 31.99 ms per window (−1.6%) | bit-exact |
| One-batch CPU pool call for `Q2_0` | 32.35 → 31.89 ms per window (−1.4%) | bit-exact |
| Drafter GEMM variant table for ≤16 WGP | 32.24 → 31.98 ms per window (−0.8%) | bit-exact |

These percentages were measured against different bases and should not be added together.

## Quality

The FP16 recurrent state agrees with FP32 on 95.92% of top-1 tokens (KL 0.0147 over 4,995 positions); `STRATA_GDN_H16=0` turns it off. The WMMA attention and the fast decode switches also change low bits. No task benchmarks were run for these changes.

## Test machine

RX 9060 XT 16 GB (gfx1200), PCIe 5.0 x16 · Ryzen 9 9900X · 64 GB DDR5 (see the note on speed above) · Windows 11 · ROCm 10.2.0a20260930

## Code

Source, measurements and the engineering journal: https://github.com/FrolikovEA/beton

## По-русски

beton — движок для запуска LLM на видеокартах AMD, форк Strata. Пока измерено: модель на 125 млрд параметров на карте с 16 ГБ (RX 9060 XT) даёт около 82 ток/с. Весов здесь нет: используется неизменённое квантование ISTA-DASLab.

## Credits

The engine is [Strata](https://github.com/niko1221/strata) by Niko1221 and contributors (MIT). The model is by Qwen under the [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE). The quantization is by ISTA-DASLab.
