---
license: other
license_name: qwen-community-1.0
license_link: https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE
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

# beton: Qwen3.8-Flash-Next on a 16 GB Radeon

**≈82 tok/s on an RX 9060 XT under Windows 11** with a 125B-parameter mixture-of-experts model.

**This repository holds no weights.** It records how beton, a fork of [Strata](https://github.com/niko1221/strata) 0.1.78, runs an unmodified third-party quantization: [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF), `IQ2_XS`. The base model is [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next).

![Results](results-en-light.svg)

| What | Strata 0.1.78 on this PC | beton | How it was compared |
|---|---:|---:|---|
| Prompt processing, 8.5K tokens | 757 tok/s | ≈1,085 tok/s | same PC, same prompt |
| Generation | ≈68 tok/s | ≈82 tok/s | not a controlled A/B: different days and answer lengths |
| Prompt tokens served from cache, agent session | 49% | 81% | a cache size setting, two different sessions |

Test machine: RX 9060 XT 16 GB, Ryzen 9 9900X, 64 GB DDR5-4800, Windows 11, ROCm 10.2.0a20260930. Generation uses the DFlash2 speculative drafter.

One default change is lossy: the FP16 recurrent state agrees with FP32 on 95.92% of top-1 tokens (KL 0.0147). `STRATA_GDN_H16=0` turns it off.

Code, controlled measurements and the engineering journal: CODE_URL

The engine is [Strata](https://github.com/niko1221/strata) by Niko1221 and contributors (MIT). The model is by Qwen under the Qwen Community License 1.0. The quantization is by ISTA-DASLab.
