# Krea 2 SVDQuant & Native Quantization for ComfyUI

Native INT8 / W4A4 quantization and SVDQuant low-rank correction for **Krea 2** in ComfyUI — **2.4–2.9x faster than BF16** and **~3x smaller than FP8**, with no calibration dataset required, on both **Krea 2 Turbo** (distilled, 8 steps) and **Krea 2 Base** (50 steps). Built from scratch on ComfyUI's own `comfy_kitchen` backend (`int8_tensorwise` and `convrot_w4a4`), it runs on **any modern NVIDIA GPU** (INT8/W4A4 tensor cores go back to Turing / RTX 20-series), was benchmarked on an RTX 3090 (Ampere), and is 100% reproducible.

[Hugging Face Weights](https://huggingface.co/AlperKTS/Krea-2-SVDQuant-ComfyUI) · [Benchmarks](BENCHMARKS.md) · [Gallery](GALLERY.md) · [Workflows](workflows/README.md) · [Troubleshooting](TROUBLESHOOTING.md) · [Roadmap](ROADMAP.md)

> [!IMPORTANT]
> **Requires a `cu130` (CUDA 13) or newer PyTorch build.** ComfyUI disables `comfy_kitchen`'s CUDA backend on older torch builds, which silently drops every quantized checkpoint onto a pure-Python fallback that is *slower than BF16*. If these checkpoints are slower than FP8 for you, see [TROUBLESHOOTING.md](TROUBLESHOOTING.md#its-slower-than-fp8--slower-than-bf16).

---

## Quick Start

### 1. Install Custom Nodes

```bash
git clone https://github.com/alperktt/Krea-2-SVDQuant-ComfyUI ComfyUI/custom_nodes/krea-2-svdquant
```

### 2. Choose a Setup

- **Option A — All-in-One (Recommended, 1 file / 12.77 GB):** Zero extra downloads — DiT, 4-bit Qwen3-VL 4B text encoder, and VAE combined into one file.
  1. Download `Krea2-Turbo-AllInOne-SVDQuant-W4A4-rank256-actaware-TEW4A4.safetensors` from [Hugging Face](https://huggingface.co/AlperKTS/Krea-2-SVDQuant-ComfyUI) into `ComfyUI/models/checkpoints/`.
  2. Drag [`workflows/krea2_turbo_all_in_one_t2i.json`](workflows/krea2_turbo_all_in_one_t2i.json) into ComfyUI (uses **Krea2 SVDQuant Checkpoint Loader**) and press **Queue Prompt**.
- **Option B — Modular (3 files):** Download the DiT, Text Encoder, and VAE separately.
  1. Standalone DiT checkpoint from [Hugging Face](https://huggingface.co/AlperKTS/Krea-2-SVDQuant-ComfyUI) → `ComfyUI/models/diffusion_models/`
  2. [`qwen3vl_4b_fp8_scaled.safetensors`](https://huggingface.co/Comfy-Org/Krea-2/resolve/main/text_encoders/qwen3vl_4b_fp8_scaled.safetensors) → `ComfyUI/models/text_encoders/`
  3. [`qwen_image_vae.safetensors`](https://huggingface.co/Comfy-Org/Krea-2/resolve/main/vae/qwen_image_vae.safetensors) → `ComfyUI/models/vae/`
  4. Drag [`workflows/krea2_turbo_svdquant_w4a4_t2i.json`](workflows/krea2_turbo_svdquant_w4a4_t2i.json) into ComfyUI and press **Queue Prompt**.

### Checkpoint Guide

| Checkpoint File | Format & Type | Size | Destination Folder | Loader Node | Recommended For |
|---|---|---|---|---|---|
| `Krea2-Turbo-AllInOne-SVDQuant-W4A4-rank256-actaware-TEW4A4.safetensors` | **All-in-One** (DiT + 4-bit TE + VAE, r256 act-aware) | **12.77 GB** | `models/checkpoints/` | **Krea2 SVDQuant Checkpoint Loader** | Best for 1-click generation and the rank that holds up under a LoRA |
| `Krea2-Turbo-SVDQuant-W4A4-rank256-actaware.safetensors` | Standalone DiT (`svdq` r256 act-aware) | 9.10 GB | `models/diffusion_models/` | **Krea2 SVDQuant W4A4 Loader** | Best standalone DiT with LoRA support |
| `Krea2-Turbo-SVDQuant-W4A4-rank64.safetensors` | Standalone DiT (`svdq` r64) | 7.90 GB | `models/diffusion_models/` | **Krea2 SVDQuant W4A4 Loader** | Smaller footprint without LoRA |
| `Krea2-Turbo-W4A4-noLowRank.safetensors` | Standalone DiT (branchless `w4a4`) | 7.50 GB | `models/diffusion_models/` | Stock **UNETLoader** | Fastest (~9% faster per step) |
| `Krea2-Base-SVDQuant-W4A4-rank256-actaware.safetensors` | Standalone DiT (Base release) | 9.10 GB | `models/diffusion_models/` | **Krea2 SVDQuant W4A4 Loader** | Base (50 steps, cfg 3.5, real negative) |

> [!TIP]
> All-in-One files go into `ComfyUI/models/checkpoints/`; standalone DiT files go into `ComfyUI/models/diffusion_models/`.

---

## Visual Comparison

Columns run left to right in accuracy order: **BF16 reference** first, then no low-rank branch, then rising rank (`r16 → r64 → r128 → r256`), ending with the activation-aware build. Rows are two seeds: anything that differs between the two rows of a *single* column is sampling variance, not a property of the checkpoint — and if a difference between columns is smaller than the difference between rows, it is not a difference.

Settings: `1024x1024`, `8 steps`, `cfg 1.0`, `euler/simple`, seeds `987654321` and `424242424`.

### `01_dense_text`

> A rain-soaked neon diner sign at night, below it a handwritten chalkboard menu with three lines of text reading 'SOUP $4 / PIE $6 / COFFEE $2', reflections on wet asphalt, cinematic

Three lines of small chalkboard text. The hardest cell in the set: read the prices.

![base_01_dense_text](examples/fidelity_sheets/sheet_base_01_dense_text.jpg)

### `11_portrait_woman` (with `bloomgirls-ultrarealism` LoRA at strength 1.0)

> Close-up portrait of a woman with freckles and green eyes, windswept auburn hair, wearing a chunky knitted wool sweater, standing on a rainy city street at blue hour, shallow depth of field, natural skin texture with visible pores, catchlights in both eyes, 85mm lens, photorealistic

The BF16 column carries the LoRA too, comparing quantized+LoRA against BF16+LoRA.

![lora2_11_portrait_woman](examples/fidelity_sheets/sheet_lora2_11_portrait_woman.jpg)

<details>
<summary>More visual comparisons (4 additional benchmark prompts)</summary>

#### `09_counting_objects`

> A wooden table from directly above with exactly seven red apples arranged in a neat row next to three green pears, soft natural light, flat lay photography

Seven apples, three pears. Miscounting is a structural failure, not a detail one.

![base_09_counting_objects](examples/fidelity_sheets/sheet_base_09_counting_objects.jpg)

#### `11_portrait_woman` (no LoRA)

> Close-up portrait of a woman with freckles and green eyes, windswept auburn hair, wearing a chunky knitted wool sweater, standing on a rainy city street at blue hour, shallow depth of field, natural skin texture with visible pores, catchlights in both eyes, 85mm lens, photorealistic

Skin texture, freckles, catchlights. Where a photographic LoRA earns its keep.

![base_11_portrait_woman](examples/fidelity_sheets/sheet_base_11_portrait_woman.jpg)

#### `12_person_holding_sign`

> A young woman in a bright yellow raincoat standing at the end of a wooden pier, holding up a handwritten cardboard sign that reads 'BACK IN 5 MIN' in thick black marker, seagulls circling behind her, overcast diffused light, full body shot, 35mm documentary photography

Handwritten marker text on cardboard at arm's length — text plus a full body.

![base_12_person_holding_sign](examples/fidelity_sheets/sheet_base_12_person_holding_sign.jpg)

#### `05_symmetry_pattern`

> A perfectly symmetrical Islamic geometric tile mosaic, intricate repeating star and polygon pattern, deep blue and gold, overhead flat lighting, ultra sharp

Repeating geometry. Breaks in the tiling are far easier to see than colour drift.

![base_05_symmetry_pattern](examples/fidelity_sheets/sheet_base_05_symmetry_pattern.jpg)

</details>

All 16 benchmark prompts (both with and without LoRA) and single-prompt stress tests are in **[GALLERY.md](GALLERY.md)**.

---

## Benchmarks at a Glance

Measured on an **RTX 3090 (Ampere)** at `1024x1024 / 8 steps / cfg 1.0`. Full tables, methodology, and caveats are in **[BENCHMARKS.md](BENCHMARKS.md)**.

### Speed & VRAM

| Checkpoint | Warm 8-step | vs BF16 | s/step (`speed_bench.py`) | s/step (`TorchCompileModel`) | Resident VRAM |
|---|---|---|---|---|---|
| BF16 (reference) | 18.80 s | 1.00x | — | — | — |
| INT8 + convrot ([int8-fast](https://github.com/BobJohnson24/ComfyUI-INT8-Fast)) | — | — | 0.993 s | 0.886 s | 12.84 GiB |
| W4A4, no low-rank branch | **6.49 s** | **2.90x** | **0.678 s** | *crashes, see TROUBLESHOOTING.md* | — |
| SVDQuant rank 64 | 7.16 s | 2.63x | — | — | — |
| SVDQuant rank 256 (act-aware) | 7.77 s | 2.42x | 0.845 s | **0.718 s** | **8.50 GiB** |

### Fidelity (LPIPS vs BF16, 16 prompts × 2 seeds — lower is closer)

| Checkpoint | No LoRA | With `canon` | With `bloomgirls` |
|---|---|---|---|
| W4A4, no low-rank branch | 0.3954 | 0.3944 | 0.3808 |
| SVDQuant rank 16 | 0.3758 | 0.3453 | 0.3672 |
| SVDQuant rank 64 | 0.3325 | 0.3611 | 0.3684 |
| SVDQuant rank 256 | 0.3378 | **0.2993** | 0.3215 |
| SVDQuant rank 256, act-aware | **0.2825** | 0.3213 | **0.3097** |

- **Branch rank matters most under a LoRA** (`t=2.8-3.5`, wins 23–26/32 paired cells for r256 vs r64).
- **Activation-aware objective (`--act-stats`) is the single largest gain** without a LoRA (`t=4.68`, wins 27/32 paired cells).

<details>
<summary>Technical breakdown: INT8 comparison, step overhead, session drift &amp; paired t-tests</summary>

#### Speed vs INT8, low-rank cost & session drift

- **Warm vs per-step:** `-actaware` is absent from the warm table because it cannot differ in speed: identical tensor shapes, format, and kernels — only different numbers inside the branch. FP8 is *slower* than BF16 on Ampere (no FP8 tensor cores).
- **How much faster than INT8?** Measured per *sampling step* (`tools/speed_bench.py`, one ComfyUI session, three timed runs at 8 and 24 steps, taking the slope so CLIP text-encode and VAE decode stop hiding the difference): **1.18x over INT8 uncompiled, 1.23x with both compiled** — smaller at 8 steps (`5.9 s` against `7.3 s`) than the "vs BF16" column suggests. W4A4's decisive win over INT8 is **VRAM** (`8.50 GiB` resident against `12.84 GiB`, as ComfyUI reports them on load), and the speed win is real but modest.
- **The low-rank branch costs ~25% of a step at rank 256**, not 9–10% (`0.845` against noLowRank's `0.678`). The 9–10% figure came from rank 64 and does not carry to rank 256. Rank is still primarily a size and fidelity decision, but it is not free.
- **Session drift:** Numbers taken in different ComfyUI sessions drift by up to ~5% on this machine (INT8 measured `0.948` in one session and `0.993` in another). Only compare rows measured in the same run; `tools/speed_bench.py` does one arm matrix per invocation for that reason.

#### Fidelity methodology & paired t-tests

- **Non-comparable across columns:** Each column is scored against its *own* BF16 reference — a LoRA changes how seed-sensitive the model is, so the reseed floor differs per column (`0.547 / 0.519 / 0.551`) and the numbers are **not comparable across columns**, only down them.
- **Paired differences** over shared prompt+seed cells (`|t| > 3` is the bar this repo treats as claimable):

| Comparison | No LoRA | With a LoRA |
|---|---|---|
| rank 256 vs rank 64 | `t=0.39`, wins 16/32 — a coin flip | `t=2.8-3.5`, wins 23-26/32 |
| rank 64 vs no branch at all | `t=4.45`, clearly better | `t=0.73-1.72`, barely better |
| actaware vs plain rank 256 | **`t=4.68`**, wins 27/32 | `t=0.7-1.7`, no effect either way |

- **Why `tools/fidelity_bench.py` exists:** Every fidelity number comes from `tools/fidelity_bench.py` (16 prompts × 2 seeds × 5 LoRA arms). The repo's earlier quality ranking could not be defended — it came from a saturated LLM judge (9 of 12 rows at 10.00/10) and a rank claim built on one seed compared as marginal means. Both are struck through in place in [BENCHMARKS.md](BENCHMARKS.md) with the reason rather than deleted.

</details>

---

## Workflows & Custom Nodes

### Workflows ([`workflows/`](workflows/))

Eight ready-to-use workflows (see [workflows/README.md](workflows/README.md) for usage details):

| Workflow File | Purpose | Setup Type |
|---|---|---|
| [`krea2_turbo_all_in_one_t2i.json`](workflows/krea2_turbo_all_in_one_t2i.json) | 1-click generation (single 12.77 GB file) | All-in-One |
| [`krea2_turbo_svdquant_w4a4_t2i.json`](workflows/krea2_turbo_svdquant_w4a4_t2i.json) | Standard Turbo text-to-image (8 steps, `cfg 1.0`) | 3-File Modular |
| [`krea2_turbo_svdquant_w4a4_lora.json`](workflows/krea2_turbo_svdquant_w4a4_lora.json) | Turbo with LoRA/LoKr support (`bypass`, `svd delta`, `bake`) | 3-File Modular |
| [`krea2_base_svdquant_w4a4_t2i.json`](workflows/krea2_base_svdquant_w4a4_t2i.json) | Base non-turbo model (50 steps, `cfg 3.5`) | 3-File Modular |
| [`krea2_quantize_all_in_one.json`](workflows/krea2_quantize_all_in_one.json) | Bake your own All-in-One checkpoint in ComfyUI | Quantizer |
| [`krea2_quantize.json`](workflows/krea2_quantize.json) | Quantize BF16/FP8 DiT to SVDQuant/W4A4/INT8 in ComfyUI | Quantizer |
| [`krea2_quantize_calibrated.json`](workflows/krea2_quantize_calibrated.json) | Live activation capture + quantization | Quantizer |
| [`krea2_svdquant_diagnostics.json`](workflows/krea2_svdquant_diagnostics.json) | Verify environment, CUDA kernel & memory stats | Diagnostics |

### Custom Nodes (`Krea2/SVDQuant`)

Installing this repo adds nine nodes under **Krea2/SVDQuant**:

| Node | Purpose |
|---|---|
| **Krea2 SVDQuant W4A4 Loader** | Loads standalone `svdq` DiT diffusion models |
| **Krea2 SVDQuant Checkpoint Loader** | Loads unified All-in-One checkpoints (DiT + 4-bit Qwen3-VL 4B TE + VAE) |
| **Krea2 SVDQuant LoRA Loader** | LoRAs, LoKrs, and LoHas on quantized blocks — supports `bypass`, `svd delta`, and `bake` modes |
| **Krea2 SVDQuant Quantize** | Builds a quantized DiT checkpoint without leaving ComfyUI |
| **Krea2 SVDQuant Quantize All-in-One** | Bakes DiT, 4-bit text encoder, and VAE into a unified ~12 GB checkpoint from ComfyUI |
| **Krea2 SVDQuant Diagnostics** | Backend dispatch, memory accounting, per-layer timings, profiler table |
| **Krea2 SVDQuant Env Check** | Checks if the int4 kernel is available at all — needs no model, so you can ask before downloading 8 GB |
| **Krea2 SVDQuant Capture Start** / **Capture Save** | Record activation statistics for an activation-aware build |

<details>
<summary>Repository layout &amp; ComfyUI JSON dialects</summary>

| File | What it is |
|---|---|
| `quantize_krea2.py` | Converts a BF16/FP8 Krea 2 checkpoint to `int8`, `w4a4`, or `svdq` (w4a4 + low-rank). Also the CLI |
| `build_all_in_one.py` / `tools/build_all_in_one.py` | Streaming packager + CLI that bakes DiT, 4-bit text encoder (Qwen3-VL 4B), and VAE into one checkpoint (~12 GB) |
| `svdquant_w4a4.py` | The **W4A4 Loader** & **Checkpoint Loader** nodes — loads standalone or All-in-One `--format svdq` checkpoints |
| `svdquant_lora.py` | The **LoRA Loader** node — applies LoRAs as a parallel branch so the 4-bit weight is never dequantized |
| `svdquant_quantize.py` | The **Quantize** & **Quantize All-in-One** nodes — the quantizer/packager inside ComfyUI |
| `svdquant_capture.py` | The **Capture Start/Save** nodes — record per-channel activation RMS for `--act-stats` |
| `svdquant_diag.py` | The **Diagnostics** and **Env Check** nodes |
| `sage_mask_guard.py` | Guards SageAttention against unsupported float masks and short sequences (`< 64`) |
| `diagnose.py` | The same reports from a terminal, without starting ComfyUI (`--mode all` for everything) |
| `tools/bake_adapter.py` | Offline LoRA baking CLI (`svdq`, `w4a4`, `int8`, `fp8`) |
| `tools/fidelity_bench.py` | Paired multi-seed multi-LoRA LPIPS harness. Every fidelity claim in this repo comes from it |
| `tools/speed_bench.py` | Per-step speed, by timing each checkpoint at two step counts and taking the slope. Every s/step number in this repo comes from it |
| `tools/contact_sheet.py` | Builds the contact sheets in [GALLERY.md](GALLERY.md) — for looking at, not scoring |
| `tools/pixel_metrics.py` | Shared LPIPS/PSNR/SSIM implementation `fidelity_bench` imports (not a CLI) |
| `tools/build_workflows.py` | Regenerates `workflows/*.json`, both dialects. Edit this, not the JSON |
| `tests/` | CPU-only `unittest` regression suite |

ComfyUI has two JSON dialects: plain names are **UI format** (drag into the canvas — layout, titles, the READ ME note), and `*_api.json` is **API format** (POST to `/prompt`, no layout). Both come out of `tools/build_workflows.py`.

</details>

---

## LoRA Support

Use **Krea2 SVDQuant LoRA Loader**, not the stock `LoraLoaderModelOnly`. On quantized models `.weight` is a `QuantizedTensor`, so the stock loader's `weight += down @ up` dequantizes, adds, and requantizes — losing the point of keeping the 4-bit weight untouched and quantizing the LoRA delta to 4 bits along with it.

This loader instead attaches the LoRA as a parallel low-rank branch (`(W + BA)x == Wx + B(Ax)`), leaving the quantized weight alone. Chain multiple nodes to stack LoRAs; the console reports what matched, e.g. `224 quantized layers, 32 normal layers`.

- Installed as a ComfyUI *object patch*, so it belongs to that one model branch: two LoRA loader nodes on the same checkpoint loader do not contaminate each other, and nothing survives past the sampling run.
- A stack of N LoRAs on one layer folds into a single pair of GEMMs rather than N pairs, and LoRA files are cached by mtime so changing a strength does not re-read from disk.
- Adapter modes for LoKr / LoHa / OFT: `bypass`, `svd delta` (fold delta into the low-rank branch via SVD), and `bake`.
- Offline baking into a checkpoint on disk (`svdq`, `w4a4`, `int8`, or `fp8`):

```bash
python tools/bake_adapter.py /path/to/krea2_bf16.safetensors \
  --lora /path/to/lora1.safetensors:0.8 \
  --format svdq --rank 256 --variant turbo
```

<details>
<summary>Does the stock loader silently skip the quantized layers? Measured: not any more</summary>

This page used to claim "it matches only the ~32 non-quantized layers out of ~256 and misses all 224 transformer-block layers, with no error." Re-tested against ComfyUI **0.28.0** (commit `f966a2b3`) on both `W4A4-convrot` and `SVDQuant-W4A4-rank256`, by patching the same checkpoint at LoRA strength 1.0 and 4.0 and diffing every weight — a skipped layer would be bit-identical between the two:

```text
key map offers 224/224 of the quantized layers
load_lora produced 256 patches; add_patches accepted 256 keys
strength 1.0 vs 4.0:  quantized 224/224 differ,  plain 32/32 differ
```

All 224 move, so the coverage claim does not hold on current ComfyUI, and we have not bisected when that changed. The reason to use this repo's node is avoiding requantization, not missing coverage.

</details>

---

## Building Your Own Checkpoints

### In ComfyUI

1. Drag [`workflows/krea2_quantize.json`](workflows/krea2_quantize.json) (standalone DiT) or [`workflows/krea2_quantize_all_in_one.json`](workflows/krea2_quantize_all_in_one.json) (All-in-One) into ComfyUI, point `source_model` at your BF16/FP8 checkpoint, and press **Queue**.
2. Fill in `act_stats` with the matching 6.67 MB file from [`calibration/`](https://huggingface.co/AlperKTS/Krea-2-SVDQuant-ComfyUI/tree/main/calibration) placed in `ComfyUI/output/`: `krea2_act_stats_turbo.safetensors` for Turbo, `krea2_act_stats_base.safetensors` for Base.
3. For custom finetunes or merges, use [`workflows/krea2_quantize_calibrated.json`](workflows/krea2_quantize_calibrated.json) to capture activation statistics and quantize in one Queue press.

### From the CLI

```bash
cd ComfyUI/custom_nodes/krea-2-svdquant

# Standalone DiT (supports --format svdq, int8, w4a4, fp8; --variant turbo or base)
python quantize_krea2.py /path/to/krea2_bf16.safetensors \
  --format svdq --rank 256 --variant turbo \
  --act-stats krea2_act_stats_turbo.safetensors

# All-in-One checkpoint (accepts either a quantized or BF16/FP8 --dit; add --dry-run to inspect layout)
python tools/build_all_in_one.py \
  --dit models/diffusion_models/Krea2-Turbo-SVDQuant-W4A4-rank64.safetensors \
  --text-encoder models/text_encoders/qwen3vl_4b_bf16.safetensors \
  --vae models/vae/Krea2-HD-vae.safetensors \
  --te-format w4a4 --variant turbo
```

<details>
<summary>Why this exists: FP8 / W4A16 vs native INT8 / W4A4 + SVDQuant</summary>

The usual advice for making Krea 2 cheaper is FP8. That only pays off if your GPU has FP8 tensor cores — Ada, Hopper, Blackwell. On anything older, FP8 weights get cast back to BF16 before the matmul, so you save VRAM and gain no speed; on an RTX 3090, FP8 measured *slower* than plain BF16. The same trap catches weight-only 4-bit (W4A16): if activations stay 16-bit, the matmul still runs at BF16 speed.

What moves the needle is quantizing **activations too**, on hardware that has the units for it — and INT8/W4A4 tensor cores go back to Turing, far wider support than FP8. So this repo quantizes Krea 2 into formats ComfyUI already ships native kernels for (`int8_tensorwise` and `convrot_w4a4` in `comfy_kitchen`) and adds an SVDQuant-style low-rank correction branch on top of the native W4A4 kernel to claw back accuracy at 4 bits.

No calibration dataset is required: the `convrot` group-wise Hadamard rotation spreads outliers analytically, and the kernel quantizes activations at run time. `--act-stats` can use a calibration pass if you have one, but the default path needs nothing.

</details>

<details>
<summary>Quantizer internals: layer selection, reproducibility (--seed), rank vs refine_iters &amp; source formats</summary>

- **Queue & disk behavior (ComfyUI nodes):** Quantizing blocks the queue for the whole run (54 s to ~6 min), unloads any resident model to take the GPU, and writes ~8 GB (refusing rather than overwriting unless `overwrite` is ticked). The **Krea2 SVDQuant Quantize** node calls the exact same `convert()` function as `quantize_krea2.py` — the CLI and the graph never drift.
- **Formats & `--variant`:** `--format int8` and `--format w4a4` also work (`int8` is the most faithful option and still ~2x FP8 on Ampere; `w4a4` is fastest and smallest). `--variant turbo` / `--variant base` names the output and records metadata without altering quantization, since layer selection keys off shared block names.
- **Builds are reproducible, per device:** The low-rank split uses *randomized* SVD; before `--seed`, two runs of the same command on the same GPU produced weights ~1e-4 apart, compounding over 8–50 steps into visibly different images. `--seed` defaults to `0` (`--seed -1` restores non-deterministic runs). Across devices (CPU vs CUDA) outputs still differ because RNG streams and GEMM reductions differ; both `krea2_svdquant_seed` and `krea2_svdquant_device` are recorded in checkpoint metadata.
- **`rank` and `refine_iters` are one lever, not two:** With refinement off, a rank sweep is flat (rank 16 and rank 256 land within noise of each other), so raising rank with `refine_iters == 0` wastes file size. For a cheap build, lower the rank instead of skipping refinement.
- **Layer selection & source formats:** Only the **224 transformer-block linears** (attention + MLP) are quantized; norms, modulation, text-fusion, and the final layer stay at full precision (`quantized 224 layers; 206 tensors passed through; ...`). A run matching 0 layers fails loudly with the leaf names found rather than writing a broken file. An FP8 source is reconstructed to BF16 automatically; INT8 and W4A4 sources are rejected for re-quantization because unpacking them requires dimensions absent from the file alone.

</details>

<details>
<summary>Activation-aware branch (--act-stats) &amp; capturing custom statistics</summary>

Normally the low-rank branch minimizes `||W - (Q + L1 L2)||`, treating all input channels as carrying equal activation energy. `--act-stats` weights the objective by measured per-input-channel activation RMS (`d`, normalized to mean 1 and floor-clamped at `0.05` so near-dead channels cannot dominate the fit).

- **Zero inference cost:** Same shapes, same format, same kernels — only the values inside `svdq_l1`/`svdq_l2` change. It is the largest fidelity gain measured in this repo ([Test 4](BENCHMARKS.md#test-4--activation-aware-low-rank-objective)), worthwhile even without LoRAs.
- **When you need your own capture:** Only for weights the released `calibration/` stats do not describe (a finetune or merge). Note that `check_act_stats_coverage` catches foreign architectures by layer *names*, which Turbo and Base share — so make sure Turbo's file is not fed to a Base build.
- **Two capture nodes** hook all 224 branched linears on a BF16 model:
  1. **Krea2 SVDQuant Capture Start** (between model loader and sampler)
  2. **Krea2 SVDQuant Capture Save** (takes the sampler's `LATENT` so it runs after denoising; keep `keep_capturing` enabled across multiple prompts to accumulate into one file under `ComfyUI/output/`).
- In `workflows/krea2_quantize_calibrated.json`, wiring Capture Save's `act_stats_path` output into the Quantize node guarantees capture runs *first* before quantization.
- Use prompts *not* in your evaluation set. The output gains an `-actaware` tag and records `krea2_svdquant_act_stats` in metadata. Missing stats for any branched layer is a hard error checked before GPU work.

</details>

<details>
<summary>Low-rank refinement, and what the objective actually is</summary>

For `--format svdq`, a single SVD of `W` finds the largest directions in `W`, not necessarily the directions the quantizer handles worst. So the branch is refit against the *current* quantization error and requantized, repeatedly, keeping the best — the alternating scheme DeepCompressor uses.

On Krea 2 Turbo at rank 64 this cuts reconstruction error by **9.4%**, with all 224 layers improving. Because iteration one is the plain single-shot split and the best result is kept, refining can never do worse. It trades conversion time (~6 minutes instead of 40–100 seconds; `--refine-iters 0` skips it).

The default objective assumes identity input covariance (made reasonable by `convrot` outlier spreading); `--act-stats` relaxes this to a measured per-channel diagonal, without modeling full off-diagonal covariance (which takes hours).

</details>

<details>
<summary><code>--rank-alloc</code>: where the rank goes, and why it does not matter</summary>

Rank is uniform across all 224 layers by default, even though error removed per million branch parameters at rank 64 spans **6.9x** across the eight projection types — `attn.wk` returns `0.0992` against `mlp.up`'s `0.0143`. The cause is GQA: Krea 2 has 12 kv heads against 48 query heads, so `wk`/`wv` are 1536-wide and their branch costs a third of an MLP branch while absorbing twice the error.

`--rank-alloc gqa` spends the same bytes accordingly (`wk` 360, `wv` 256, `wq` 72, `wo` 64, `gate` 56, MLP 8 — 0.02% smaller than uniform rank 64, same speed). **It does not improve the images:** LPIPS `0.3523` against uniform's `0.3403`, better on 5 of 10 prompts, paired `t = +0.55` — no effect in either direction. It does halve spread across prompts (variance ratio `4.64`, F-test `p = 0.032`) and improve the worst prompt (`0.4975 → 0.4470`), which someone could re-test at more than 10 images. `uniform` stays the default.

Kept because the mechanism is sound and cheap to leave in. The transferable negative result: weight reconstruction error is a poor predictor of image outcome on this model (refinement objective, per-block depth allocation, and this all failed to move LPIPS in the predicted direction; `--act-stats` worked because it optimizes against something else).

</details>

<details>
<summary>All-in-One checkpoint internals (streaming writer, 252 Qwen3-VL projections &amp; loading)</summary>

- **Streaming Safetensors writer (`build_all_in_one.py`):** Never holds the combined 12+ GB checkpoint in memory simultaneously.
- **Quantized Text Encoder:** Quantizes the 252 linear projections of Qwen3-VL 4B (`self_attn.*_proj`, `mlp.*_proj`) to 4-bit (`convrot_w4a4`) or `int8` while leaving the vision tower and embeddings untouched.
- **Automatic DiT quantization in CLI:** `tools/build_all_in_one.py` accepts either an already-quantized `--dit` or a BF16/FP8 `--dit` (quantizing it via `convert()` using `--format`, `--rank`, `--act-stats`, `--refine-iters`, etc., or inspecting layout cleanly with `--dry-run`).
- **Loading:** `svdq` All-in-One checkpoints load with **Krea2 SVDQuant Checkpoint Loader**; branchless All-in-One checkpoints (`--format w4a4` or `int8`) load with stock **CheckpointLoaderSimple**.

</details>

---

## Troubleshooting & Testing

**[TROUBLESHOOTING.md](TROUBLESHOOTING.md)** covers every known issue: generation slower than FP8 (pre-cu130 torch build), no speedup on RTX 20-series, `Pin error.` in the console, iteration time jumping to 30–100 s past ~12 GB (fixed), LoRA renders changing after updates, out-of-memory on small cards, LoRAs matching no layer, SageAttention artifacts, and "left over keys in diffusion model" after re-saving.

Run **Krea2 SVDQuant Diagnostics** between the loader and KSampler, or run CLI diagnostics and CPU unit tests:

```bash
python diagnose.py --no-load
python -m unittest discover -s tests -v
```

---

## Attribution & License

Krea 2 is developed by [Krea AI](https://www.krea.ai). This repository contains derivative, modified weights and is licensed under the same [Krea 2 Community License Agreement](https://www.krea.ai/krea-2-licensing) as the base model — see [LICENSE.md](LICENSE.md) for the full terms and how they apply to the code here. It is a community contribution, not an official Krea product, and is not endorsed by Krea.

The quantization kernels used here (`int8_tensorwise`, `convrot_w4a4`) are native to [ComfyUI](https://github.com/comfyanonymous/ComfyUI)'s `comfy_kitchen` backend. The low-rank branch construction follows the method described in the [SVDQuant paper](https://arxiv.org/abs/2411.05007) (Li et al., MIT Han Lab), implemented here from scratch on top of ComfyUI's native kernel rather than the paper's own Nunchaku engine, which has no Krea 2 architecture support.
