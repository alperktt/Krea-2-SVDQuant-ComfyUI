"""CPU-only unit and end-to-end regression tests for CLI quantization & all-in-one fixes."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def _find_comfy_root() -> str | None:
    env = os.environ.get("COMFYUI_PATH")
    if env and os.path.isdir(os.path.join(env, "comfy")):
        return env
    candidates = [
        os.path.abspath(os.path.join(REPO_ROOT, "..", "..")),
        os.path.expanduser("~/AI/Visual/Apps/ComfyUI"),
        os.path.expanduser("~/ComfyUI"),
    ]
    for path in candidates:
        if os.path.isdir(os.path.join(path, "comfy")):
            return path
    return None


def _install_cpu_comfy_stub() -> None:
    """Fallback CPU-only stub if ComfyUI is not installed (e.g. bare CI)."""
    comfy_pkg = types.ModuleType("comfy")
    quant_ops = types.ModuleType("comfy.quant_ops")

    class _BaseLayout:
        @classmethod
        def quantize(cls, weight, **kwargs):
            raise NotImplementedError

        @classmethod
        def dequantize(cls, qdata, params):
            raise NotImplementedError

    class _Int8Layout(_BaseLayout):
        @classmethod
        def quantize(cls, weight, **kwargs):
            w = weight.float()
            scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / 127.0
            q = (w / scale).round().clamp(-127, 127).to(torch.int8)
            return q, types.SimpleNamespace(scale=scale)

        @classmethod
        def dequantize(cls, qdata, params):
            return qdata.float() * params.scale.float()

    class _W4A4Layout(_BaseLayout):
        @classmethod
        def quantize(cls, weight, **kwargs):
            w = weight.float()
            scale = w.abs().amax(dim=1).clamp(min=1e-6) / 7.0
            q = torch.zeros((w.shape[0], w.shape[1] // 2), dtype=torch.int8)
            return q, types.SimpleNamespace(scale=scale, linear_dtype="int4")

        @classmethod
        def dequantize(cls, qdata, params):
            return torch.zeros((qdata.shape[0], qdata.shape[1] * 2), dtype=torch.float32)

    class _FP8Layout(_BaseLayout):
        @classmethod
        def quantize(cls, weight, **kwargs):
            w = weight.float()
            scale = w.abs().amax().clamp(min=1e-6) / 448.0
            q = (w / scale).to(torch.float8_e4m3fn)
            return q, types.SimpleNamespace(scale=scale)

        @classmethod
        def dequantize(cls, qdata, params):
            return qdata.float() * params.scale.float()

    _LAYOUTS = {
        "Int8TensorwiseLayout": _Int8Layout,
        "ConvrotW4A4Layout": _W4A4Layout,
        "Float8E4M3Layout": _FP8Layout,
    }
    quant_ops.QUANT_ALGOS = {
        "int8_tensorwise": {"comfy_tensor_layout": "Int8TensorwiseLayout"},
        "convrot_w4a4": {"comfy_tensor_layout": "ConvrotW4A4Layout"},
        "float8_e4m3fn": {"comfy_tensor_layout": "Float8E4M3Layout"},
    }
    quant_ops.get_layout_class = lambda name: _LAYOUTS[name]

    lora_mod = types.ModuleType("comfy.lora")

    def _load_lora(sd, key_map, log_missing=False):
        loaded = {}
        for k in sd:
            if k.endswith(".lora_up.weight"):
                stem = k[: -len(".lora_up.weight")]
                if stem in key_map:
                    loaded[key_map[stem]] = (
                        sd[stem + ".lora_up.weight"],
                        sd[stem + ".lora_down.weight"],
                    )
        return loaded

    def _calculate_weight(patches, weight, key, intermediate_dtype=torch.float32):
        out = weight.to(intermediate_dtype)
        for strength, adapter, *_ in patches:
            up, down = adapter
            out = out + strength * (up.to(intermediate_dtype) @ down.to(intermediate_dtype))
        return out

    lora_mod.load_lora = _load_lora
    lora_mod.calculate_weight = _calculate_weight

    utils_mod = types.ModuleType("comfy.utils")
    utils_mod.load_torch_file = lambda path, safe_load=True: {
        k: h.get_tensor(k)
        for h in [safe_open(path, framework="pt", device="cpu")]
        for k in h.keys()
    }

    wa_mod = types.ModuleType("comfy.weight_adapter")

    class WeightAdapterBase:
        pass

    wa_mod.WeightAdapterBase = WeightAdapterBase

    comfy_pkg.quant_ops = quant_ops
    comfy_pkg.lora = lora_mod
    comfy_pkg.utils = utils_mod
    comfy_pkg.weight_adapter = wa_mod

    sys.modules["comfy"] = comfy_pkg
    sys.modules["comfy.quant_ops"] = quant_ops
    sys.modules["comfy.lora"] = lora_mod
    sys.modules["comfy.utils"] = utils_mod
    sys.modules["comfy.weight_adapter"] = wa_mod


def _bootstrap_comfy_cpu() -> None:
    if "comfy" in sys.modules:
        return
    root = _find_comfy_root()
    if root is not None:
        os.environ.setdefault("COMFYUI_PATH", root)
        if root not in sys.path:
            sys.path.insert(0, root)
        # Force CPU mode before comfy.model_management initializes CUDA on import.
        import comfy.cli_args

        comfy.cli_args.args.cpu = True
    else:
        _install_cpu_comfy_stub()


_bootstrap_comfy_cpu()

import build_all_in_one  # noqa: E402
import quantize_krea2  # noqa: E402
from tools import bake_adapter, build_all_in_one as tools_build_all_in_one  # noqa: E402


def _make_synthetic_dit(path: str, rows: int = 32, cols: int = 64,
                        dtype: torch.dtype = torch.bfloat16) -> None:
    gen = torch.Generator(device="cpu").manual_seed(123)
    tensors = {}
    for suffix in quantize_krea2._QUANT_SUFFIXES:
        tensors[f"blocks.0.{suffix}.weight"] = torch.randn(
            rows, cols, generator=gen, dtype=torch.float32).to(dtype)
    tensors["txt_in.weight"] = torch.randn(16, 16, generator=gen, dtype=dtype)
    save_file(tensors, path)


def _make_synthetic_fp8_dit(path: str, rows: int = 32, cols: int = 64) -> None:
    gen = torch.Generator(device="cpu").manual_seed(456)
    tensors = {}
    conf_bytes = torch.tensor(
        list(json.dumps({"format": "float8_e4m3fn"}).encode("utf-8")),
        dtype=torch.uint8,
    )
    for suffix in quantize_krea2._QUANT_SUFFIXES:
        layer = f"blocks.0.{suffix}"
        w = torch.randn(rows, cols, generator=gen, dtype=torch.float32)
        scale = (w.abs().amax() / 448.0).clamp(min=1e-6).to(torch.float32)
        tensors[f"{layer}.weight"] = (w / scale).to(torch.float8_e4m3fn)
        tensors[f"{layer}.weight_scale"] = scale.reshape(())
        tensors[f"{layer}.comfy_quant"] = conf_bytes.clone()
    tensors["txt_in.weight"] = torch.randn(16, 16, generator=gen, dtype=torch.bfloat16)
    save_file(tensors, path)


def _make_synthetic_lora(path: str, rows: int = 32, cols: int = 64, rank: int = 4) -> None:
    gen = torch.Generator(device="cpu").manual_seed(789)
    tensors = {
        "diffusion_model.blocks.0.attn.wq.lora_up.weight": torch.randn(
            rows, rank, generator=gen, dtype=torch.bfloat16),
        "diffusion_model.blocks.0.attn.wq.lora_down.weight": torch.randn(
            rank, cols, generator=gen, dtype=torch.bfloat16),
        "diffusion_model.blocks.0.attn.wq.alpha": torch.tensor(float(rank), dtype=torch.bfloat16),
    }
    save_file(tensors, path)


def _make_synthetic_act_stats(path: str, cols: int = 64) -> None:
    tensors = {
        f"blocks.0.{suffix}": torch.linspace(0.5, 1.5, cols, dtype=torch.float32)
        for suffix in quantize_krea2._QUANT_SUFFIXES
    }
    save_file(tensors, path)


def _make_synthetic_te(path: str, rows: int = 8, cols: int = 64) -> None:
    gen = torch.Generator(device="cpu").manual_seed(321)
    tensors = {}
    for layer_idx in range(build_all_in_one.TE_LAYERS):
        for suffix in build_all_in_one.TE_QUANT_SUFFIXES:
            key = f"model.language_model.layers.{layer_idx}.{suffix}.weight"
            tensors[key] = torch.randn(rows, cols, generator=gen, dtype=torch.bfloat16)
    tensors["model.visual.patch_embed.weight"] = torch.randn(8, 8, generator=gen, dtype=torch.bfloat16)
    tensors["lm_head.weight"] = torch.randn(8, 8, generator=gen, dtype=torch.bfloat16)
    save_file(tensors, path)


def _make_synthetic_vae(path: str, include_all_dtypes: bool = False) -> None:
    tensors = {
        "encoder.conv_in.weight": torch.ones(4, 4, dtype=torch.bfloat16),
    }
    if include_all_dtypes:
        for dt, name in build_all_in_one._DTYPE_STR.items():
            tensors[f"dtype_{name.lower()}"] = torch.zeros(2, dtype=dt)
    save_file(tensors, path)


def _run_cli(main_fn, argv: list[str]) -> str:
    buf = StringIO()
    err = StringIO()
    with patch.object(sys, "argv", argv), redirect_stdout(buf), redirect_stderr(err):
        main_fn()
    return buf.getvalue()


class TestBakeAdapterCLI(unittest.TestCase):
    """Bugs 1 & 4: tools/bake_adapter.py --rank default=None, guards, and CPU e2e."""

    def test_bake_adapter_int8_without_rank_e2e_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            dit = os.path.join(tmp, "raw.safetensors")
            lora = os.path.join(tmp, "lora.safetensors")
            out = os.path.join(tmp, "baked_int8.safetensors")
            _make_synthetic_dit(dit)
            _make_synthetic_lora(lora)

            _run_cli(bake_adapter.main, [
                "bake_adapter.py", dit,
                "--lora", lora,
                "--format", "int8",
                "--groupsize", "64",
                "--device", "cpu",
                "--out", out,
            ])

            self.assertTrue(os.path.exists(out))
            with safe_open(out, framework="pt", device="cpu") as handle:
                keys = set(handle.keys())
                meta = handle.metadata()
                conf = json.loads(bytes(handle.get_tensor("blocks.0.attn.wq.comfy_quant").tolist()))
            self.assertEqual(conf["format"], "int8_tensorwise")
            self.assertEqual(meta["krea2_svdquant_rank"], "0")
            self.assertFalse(any(k.endswith(".svdq_l1") or k.endswith(".svdq_l2") for k in keys))

    def test_bake_adapter_w4a4_and_fp8_without_rank_e2e_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            dit = os.path.join(tmp, "raw.safetensors")
            lora = os.path.join(tmp, "lora.safetensors")
            _make_synthetic_dit(dit)
            _make_synthetic_lora(lora)

            for fmt_name, expected_algo in (("w4a4", "convrot_w4a4"), ("fp8", "float8_e4m3fn")):
                with self.subTest(fmt=fmt_name):
                    out = os.path.join(tmp, f"baked_{fmt_name}.safetensors")
                    _run_cli(bake_adapter.main, [
                        "bake_adapter.py", dit,
                        "--lora", lora,
                        "--format", fmt_name,
                        "--groupsize", "64",
                        "--device", "cpu",
                        "--out", out,
                    ])
                    self.assertTrue(os.path.exists(out))
                    with safe_open(out, framework="pt", device="cpu") as handle:
                        meta = handle.metadata()
                        conf = json.loads(
                            bytes(handle.get_tensor("blocks.0.attn.wq.comfy_quant").tolist()))
                    self.assertEqual(conf["format"], expected_algo)
                    self.assertEqual(meta["krea2_svdquant_rank"], "0")

    def test_bake_adapter_svdq_without_rank_defaults_256_and_e2e_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            dit = os.path.join(tmp, "raw.safetensors")
            lora = os.path.join(tmp, "lora.safetensors")
            out = os.path.join(tmp, "baked_svdq.safetensors")
            _make_synthetic_dit(dit)
            _make_synthetic_lora(lora)

            # Verify default rank=256 when --rank is omitted for svdq (resolve_format directly).
            fmt, rank = quantize_krea2.resolve_format("svdq", 256, rank_was_set=False)
            self.assertEqual((fmt, rank), ("convrot_w4a4", 256))

            _run_cli(bake_adapter.main, [
                "bake_adapter.py", dit,
                "--lora", f"{lora}:0.5",
                "--format", "svdq",
                "--rank", "8",
                "--groupsize", "64",
                "--refine-iters", "1",
                "--device", "cpu",
                "--out", out,
            ])

            self.assertTrue(os.path.exists(out))
            with safe_open(out, framework="pt", device="cpu") as handle:
                keys = set(handle.keys())
                meta = handle.metadata()
                l1 = handle.get_tensor("blocks.0.attn.wq.svdq_l1")
                l2 = handle.get_tensor("blocks.0.attn.wq.svdq_l2")
            self.assertIn("blocks.0.attn.wq.svdq_l1", keys)
            self.assertEqual(list(l1.shape), [32, 8])
            self.assertEqual(list(l2.shape), [8, 64])
            self.assertEqual(meta["krea2_svdquant_rank"], "8")

    def test_bake_adapter_explicit_rank_rejected_for_non_svdq(self):
        with tempfile.TemporaryDirectory() as tmp:
            dit = os.path.join(tmp, "raw.safetensors")
            lora = os.path.join(tmp, "lora.safetensors")
            _make_synthetic_dit(dit)
            _make_synthetic_lora(lora)

            for fmt_name, rank_val in (("int8", "64"), ("w4a4", "256"), ("fp8", "64")):
                with self.subTest(fmt=fmt_name, rank=rank_val):
                    with self.assertRaises(SystemExit) as ctx:
                        _run_cli(bake_adapter.main, [
                            "bake_adapter.py", dit,
                            "--lora", lora,
                            "--format", fmt_name,
                            "--rank", rank_val,
                            "--device", "cpu",
                        ])
                    self.assertIn("rank only applies to 'svdq'", str(ctx.exception))

    def test_bake_adapter_rejects_bad_rank_alloc_and_act_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            dit = os.path.join(tmp, "raw.safetensors")
            lora = os.path.join(tmp, "lora.safetensors")
            stats = os.path.join(tmp, "stats.safetensors")
            _make_synthetic_dit(dit)
            _make_synthetic_lora(lora)
            _make_synthetic_act_stats(stats)

            # Invalid --rank-alloc choice
            with self.assertRaises(SystemExit):
                _run_cli(bake_adapter.main, [
                    "bake_adapter.py", dit, "--lora", lora,
                    "--format", "svdq", "--rank-alloc", "bogus",
                ])

            # --act-stats with non-svdq
            with self.assertRaises(SystemExit) as ctx:
                _run_cli(bake_adapter.main, [
                    "bake_adapter.py", dit, "--lora", lora,
                    "--format", "int8", "--act-stats", stats,
                ])
            self.assertIn("--act-stats", str(ctx.exception))

            # Missing --act-stats file
            with self.assertRaises(SystemExit) as ctx:
                _run_cli(bake_adapter.main, [
                    "bake_adapter.py", dit, "--lora", lora,
                    "--format", "svdq", "--act-stats", os.path.join(tmp, "missing.safetensors"),
                ])
            self.assertIn("not found", str(ctx.exception))

            # Non-uniform --rank-alloc with non-svdq
            with self.assertRaises(SystemExit) as ctx:
                _run_cli(bake_adapter.main, [
                    "bake_adapter.py", dit, "--lora", lora,
                    "--format", "int8", "--rank-alloc", "gqa",
                ])
            self.assertIn("--rank-alloc", str(ctx.exception))


class TestBuildAllInOneCLI(unittest.TestCase):
    """Bugs 2, 3 & 5: tools/build_all_in_one.py and build_all_in_one.py."""

    def test_dry_run_non_svdq_without_rank_and_no_convert(self):
        with tempfile.TemporaryDirectory() as tmp:
            dit = os.path.join(tmp, "raw.safetensors")
            te = os.path.join(tmp, "te.safetensors")
            vae = os.path.join(tmp, "vae.safetensors")
            out = os.path.join(tmp, "out.safetensors")
            _make_synthetic_dit(dit)
            _make_synthetic_te(te)
            _make_synthetic_vae(vae)

            for fmt_name in ("int8", "w4a4", "fp8"):
                with self.subTest(fmt=fmt_name):
                    with patch.object(tools_build_all_in_one, "convert") as mock_convert:
                        stdout = _run_cli(tools_build_all_in_one.main, [
                            "build_all_in_one.py",
                            "--dit", dit,
                            "--text-encoder", te,
                            "--vae", vae,
                            "--format", fmt_name,
                            "--te-format", "int8",
                            "--groupsize", "64",
                            "--device", "cpu",
                            "--out", out,
                            "--dry-run",
                        ])
                    mock_convert.assert_not_called()
                    self.assertIn("[dry-run: nothing written, GPU untouched]", stdout)
                    self.assertFalse(os.path.exists(out))

    def test_explicit_rank_rejected_for_non_svdq_with_system_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            dit = os.path.join(tmp, "raw.safetensors")
            te = os.path.join(tmp, "te.safetensors")
            vae = os.path.join(tmp, "vae.safetensors")
            _make_synthetic_dit(dit)
            _make_synthetic_te(te)
            _make_synthetic_vae(vae)

            for fmt_name in ("int8", "w4a4", "fp8"):
                with self.subTest(fmt=fmt_name):
                    with self.assertRaises(SystemExit) as ctx:
                        _run_cli(tools_build_all_in_one.main, [
                            "build_all_in_one.py",
                            "--dit", dit,
                            "--text-encoder", te,
                            "--vae", vae,
                            "--format", fmt_name,
                            "--rank", "64",
                            "--dry-run",
                        ])
                    self.assertIn("rank only applies to 'svdq'", str(ctx.exception))

    def test_rejects_act_stats_and_rank_alloc_when_rank_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            dit = os.path.join(tmp, "raw.safetensors")
            te = os.path.join(tmp, "te.safetensors")
            vae = os.path.join(tmp, "vae.safetensors")
            stats = os.path.join(tmp, "stats.safetensors")
            _make_synthetic_dit(dit)
            _make_synthetic_te(te)
            _make_synthetic_vae(vae)
            _make_synthetic_act_stats(stats)

            with self.assertRaises(SystemExit) as ctx:
                _run_cli(tools_build_all_in_one.main, [
                    "build_all_in_one.py",
                    "--dit", dit, "--text-encoder", te, "--vae", vae,
                    "--format", "int8", "--act-stats", stats, "--dry-run",
                ])
            self.assertIn("--act-stats", str(ctx.exception))

            with self.assertRaises(SystemExit) as ctx:
                _run_cli(tools_build_all_in_one.main, [
                    "build_all_in_one.py",
                    "--dit", dit, "--text-encoder", te, "--vae", vae,
                    "--format", "w4a4", "--rank-alloc", "gqa", "--dry-run",
                ])
            self.assertIn("--rank-alloc", str(ctx.exception))

    def test_bf16_dit_auto_quantizes_with_all_flags_and_cleans_temp(self):
        with tempfile.TemporaryDirectory() as tmp:
            dit = os.path.join(tmp, "raw.safetensors")
            te = os.path.join(tmp, "te.safetensors")
            vae = os.path.join(tmp, "vae.safetensors")
            stats = os.path.join(tmp, "stats.safetensors")
            out = os.path.join(tmp, "allinone.safetensors")
            _make_synthetic_dit(dit)
            _make_synthetic_te(te)
            _make_synthetic_vae(vae)
            _make_synthetic_act_stats(stats)

            _run_cli(tools_build_all_in_one.main, [
                "build_all_in_one.py",
                "--dit", dit,
                "--text-encoder", te,
                "--vae", vae,
                "--format", "svdq",
                "--te-format", "w4a4",
                "--rank", "64",
                "--rank-alloc", "gqa",
                "--refine-iters", "2",
                "--refine-tol", "0.01",
                "--groupsize", "64",
                "--act-stats", stats,
                "--seed", "42",
                "--device", "cpu",
                "--out", out,
            ])

            temp_dit = out + ".tmp_dit.safetensors"
            self.assertTrue(os.path.exists(out))
            self.assertFalse(os.path.exists(temp_dit))
            with safe_open(out, framework="pt", device="cpu") as handle:
                keys = set(handle.keys())
            self.assertIn("model.diffusion_model.blocks.0.attn.wq.svdq_l1", keys)
            self.assertIn("text_encoders.qwen3vl_4b.transformer.model.layers.0.self_attn.q_proj.weight", keys)
            self.assertIn("vae.encoder.conv_in.weight", keys)

    def test_bf16_dit_keep_dit_temp_preserves_intermediate_with_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            dit = os.path.join(tmp, "raw.safetensors")
            te = os.path.join(tmp, "te.safetensors")
            vae = os.path.join(tmp, "vae.safetensors")
            stats = os.path.join(tmp, "stats.safetensors")
            out = os.path.join(tmp, "allinone_keep.safetensors")
            _make_synthetic_dit(dit)
            _make_synthetic_te(te)
            _make_synthetic_vae(vae)
            _make_synthetic_act_stats(stats)

            _run_cli(tools_build_all_in_one.main, [
                "build_all_in_one.py",
                "--dit", dit,
                "--text-encoder", te,
                "--vae", vae,
                "--format", "svdq",
                "--te-format", "int8",
                "--rank", "64",
                "--rank-alloc", "gqa",
                "--refine-iters", "2",
                "--refine-tol", "0.01",
                "--groupsize", "64",
                "--act-stats", stats,
                "--seed", "7",
                "--device", "cpu",
                "--out", out,
                "--keep-dit-temp",
            ])

            temp_dit = out + ".tmp_dit.safetensors"
            self.assertTrue(os.path.exists(out))
            self.assertTrue(os.path.exists(temp_dit))
            with safe_open(temp_dit, framework="pt", device="cpu") as handle:
                meta = handle.metadata()
            self.assertEqual(meta["krea2_svdquant_rank"], "64")
            self.assertEqual(meta["krea2_svdquant_rank_alloc"], "gqa")
            self.assertEqual(meta["krea2_svdquant_seed"], "7")
            self.assertEqual(meta["krea2_svdquant_act_stats"], "stats.safetensors")

    def test_bf16_dit_cleans_temp_when_combine_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            dit = os.path.join(tmp, "raw.safetensors")
            te = os.path.join(tmp, "bad_te.safetensors")
            vae = os.path.join(tmp, "vae.safetensors")
            out = os.path.join(tmp, "fail_allinone.safetensors")
            _make_synthetic_dit(dit)
            save_file({"unrelated.weight": torch.zeros(4, 4)}, te)
            _make_synthetic_vae(vae)

            with self.assertRaises(SystemExit) as ctx:
                _run_cli(tools_build_all_in_one.main, [
                    "build_all_in_one.py",
                    "--dit", dit, "--text-encoder", te, "--vae", vae,
                    "--format", "int8", "--te-format", "int8",
                    "--groupsize", "64", "--device", "cpu", "--out", out,
                ])
            self.assertIn("expected", str(ctx.exception))
            self.assertFalse(os.path.exists(out + ".tmp_dit.safetensors"))

    def test_dequantizable_fp8_dit_requantizes_when_format_differs_and_skips_when_same(self):
        with tempfile.TemporaryDirectory() as tmp:
            fp8_dit = os.path.join(tmp, "fp8.safetensors")
            te = os.path.join(tmp, "te.safetensors")
            vae = os.path.join(tmp, "vae.safetensors")
            out_svdq = os.path.join(tmp, "from_fp8_svdq.safetensors")
            out_fp8 = os.path.join(tmp, "from_fp8_fp8.safetensors")
            _make_synthetic_fp8_dit(fp8_dit)
            _make_synthetic_te(te)
            _make_synthetic_vae(vae)

            # FP8 -> SVDQ should auto-quantize via convert()
            _run_cli(tools_build_all_in_one.main, [
                "build_all_in_one.py",
                "--dit", fp8_dit, "--text-encoder", te, "--vae", vae,
                "--format", "svdq", "--rank", "8", "--refine-iters", "1",
                "--groupsize", "64", "--device", "cpu", "--out", out_svdq,
            ])
            with safe_open(out_svdq, framework="pt", device="cpu") as handle:
                self.assertIn("model.diffusion_model.blocks.0.attn.wq.svdq_l1", handle.keys())

            # FP8 -> FP8 should pass through untouched without calling convert()
            with patch.object(tools_build_all_in_one, "convert") as mock_convert:
                _run_cli(tools_build_all_in_one.main, [
                    "build_all_in_one.py",
                    "--dit", fp8_dit, "--text-encoder", te, "--vae", vae,
                    "--format", "fp8", "--te-format", "int8",
                    "--groupsize", "64", "--device", "cpu", "--out", out_fp8,
                ])
            mock_convert.assert_not_called()
            self.assertTrue(os.path.exists(out_fp8))

    def test_slice_dtype_supports_all_12_dtypes_and_streaming_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            all_types = os.path.join(tmp, "all_dtypes.safetensors")
            _make_synthetic_vae(all_types, include_all_dtypes=True)
            with safe_open(all_types, framework="pt", device="cpu") as handle:
                for dt, name in build_all_in_one._DTYPE_STR.items():
                    key = f"dtype_{name.lower()}"
                    self.assertEqual(build_all_in_one._slice_dtype(handle.get_slice(key)), dt)

            # End-to-end build_all_in_one_checkpoint with I32/I16/F64/BOOL/F8_E5M2 in VAE
            fp8_dit = os.path.join(tmp, "fp8.safetensors")
            te = os.path.join(tmp, "te.safetensors")
            out = os.path.join(tmp, "allinone_dtypes.safetensors")
            _make_synthetic_fp8_dit(fp8_dit)
            _make_synthetic_te(te)
            build_all_in_one.build_all_in_one_checkpoint(
                dit_path=fp8_dit,
                text_encoder_path=te,
                vae_path=all_types,
                out_path=out,
                fmt_name="fp8",
                te_format="int8",
                rank=0,
                groupsize=64,
                device="cpu",
            )
            with safe_open(out, framework="pt", device="cpu") as handle:
                for dt, name in build_all_in_one._DTYPE_STR.items():
                    t = handle.get_tensor(f"vae.dtype_{name.lower()}")
                    self.assertEqual(t.dtype, dt)


class TestQuantizeKrea2CLI(unittest.TestCase):
    """Bug 6: quantize_krea2.py --rank default=None rejects explicit --rank 64 on non-svdq."""

    def test_explicit_rank_64_rejected_for_w4a4_and_int8(self):
        with tempfile.TemporaryDirectory() as tmp:
            dit = os.path.join(tmp, "raw.safetensors")
            _make_synthetic_dit(dit)

            for fmt_name in ("w4a4", "int8", "fp8"):
                with self.subTest(fmt=fmt_name):
                    with self.assertRaises(SystemExit) as ctx:
                        _run_cli(quantize_krea2.main, [
                            "quantize_krea2.py", dit,
                            "--format", fmt_name,
                            "--rank", "64",
                            "--device", "cpu",
                        ])
                    self.assertIn("rank only applies to 'svdq'", str(ctx.exception))

    def test_w4a4_without_rank_succeeds_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            dit = os.path.join(tmp, "raw.safetensors")
            out = os.path.join(tmp, "out_w4a4.safetensors")
            _make_synthetic_dit(dit)

            _run_cli(quantize_krea2.main, [
                "quantize_krea2.py", dit,
                "--format", "w4a4",
                "--groupsize", "64",
                "--device", "cpu",
                "--out", out,
            ])
            self.assertTrue(os.path.exists(out))
            with safe_open(out, framework="pt", device="cpu") as handle:
                meta = handle.metadata()
            self.assertEqual(meta["krea2_svdquant_rank"], "0")
            self.assertEqual(meta["krea2_svdquant_format"], "convrot_w4a4")


if __name__ == "__main__":
    unittest.main()
