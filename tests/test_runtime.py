"""CPU-only unit tests for verified runtime fixes in the Krea2 SVDQuant pack."""

from __future__ import annotations

import importlib
import importlib.machinery
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch
from safetensors.torch import save_file

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PKG_NAME = "_krea2_svdq_test_pkg"


def _stub_mod(name: str, is_package: bool = False) -> types.ModuleType:
    mod = types.ModuleType(name)
    if is_package:
        mod.__path__ = []
    mod.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=is_package)
    sys.modules[name] = mod
    return mod


def _ensure_stubs():
    """Register minimal ComfyUI / comfy_kitchen stubs when running outside ComfyUI."""
    if _PKG_NAME not in sys.modules:
        pkg = types.ModuleType(_PKG_NAME)
        pkg.__path__ = [REPO_ROOT]
        pkg.__package__ = _PKG_NAME
        pkg.__spec__ = importlib.machinery.ModuleSpec(_PKG_NAME, None, is_package=True)
        sys.modules[_PKG_NAME] = pkg

    if "folder_paths" not in sys.modules:
        fp = _stub_mod("folder_paths")
        fp.get_filename_list = lambda folder: []
        fp.get_full_path_or_raise = lambda folder, name: name
        fp.get_folder_paths = lambda folder: [tempfile.gettempdir()]
        fp.get_output_directory = lambda: tempfile.gettempdir()
        fp.get_temp_directory = lambda: tempfile.gettempdir()

    if "comfy" not in sys.modules:
        comfy = _stub_mod("comfy", is_package=True)

        mm = _stub_mod("comfy.model_management")
        mm.cast_to = lambda t, dtype=None, device=None: t.to(dtype=dtype, device=device)
        mm.unload_all_models = lambda: None
        mm.soft_empty_cache = lambda: None
        comfy.model_management = mm

        utils = _stub_mod("comfy.utils")

        class _ProgressBar:
            def __init__(self, total):
                self.total = total

            def update_absolute(self, value, total=None):
                pass

        utils.ProgressBar = _ProgressBar
        utils.load_torch_file = lambda path, **kw: {}
        comfy.utils = utils

        sd = _stub_mod("comfy.sd")
        sd.load_state_dict_guess_config = lambda *a, **kw: None
        comfy.sd = sd

        lora = _stub_mod("comfy.lora")
        lora.model_lora_keys_unet = lambda model, d: {}
        lora.load_lora = lambda *a, **kw: {}
        comfy.lora = lora

        wa = _stub_mod("comfy.weight_adapter")

        class _WeightAdapterBase:
            def h(self, x, y):
                return 0

            def g(self, y):
                return y

        class _LoRAAdapter(_WeightAdapterBase):
            pass

        class _DiffAdapter(_WeightAdapterBase):
            pass

        class _LoKrAdapter(_WeightAdapterBase):
            pass

        class _LoHaAdapter(_WeightAdapterBase):
            pass

        wa.WeightAdapterBase = _WeightAdapterBase
        wa.LoRAAdapter = _LoRAAdapter
        wa.DiffAdapter = _DiffAdapter
        wa.LoKrAdapter = _LoKrAdapter
        wa.LoHaAdapter = _LoHaAdapter
        comfy.weight_adapter = wa

        pe = _stub_mod("comfy.patcher_extension")

        class _WrappersMP:
            DIFFUSION_MODEL = "diffusion_model"

        pe.WrappersMP = _WrappersMP
        pe.add_wrapper_with_key = lambda *a, **kw: None
        comfy.patcher_extension = pe

        qops = _stub_mod("comfy.quant_ops")
        qops.QUANT_ALGOS = {
            "int8_tensorwise": {"comfy_tensor_layout": "TensorCoreINT8Layout"},
            "convrot_w4a4": {"comfy_tensor_layout": "TensorCoreConvRotW4A4Layout"},
            "float8_e4m3fn": {"comfy_tensor_layout": "TensorCoreFP8Layout"},
        }
        qops.get_layout_class = lambda name: None
        comfy.quant_ops = qops

    if "comfy_kitchen" not in sys.modules:
        _stub_mod("comfy_kitchen", is_package=True)

        ck_reg = _stub_mod("comfy_kitchen.registry")
        ck_reg.registry = None

        _stub_mod("comfy_kitchen.tensor", is_package=True)

        ck_w4a4 = _stub_mod("comfy_kitchen.tensor.convrot_w4a4")

        class _FakeConvRotW4A4Layout:
            @staticmethod
            def get_plain_tensors(weight):
                return weight._qdata, weight._params.scale

        ck_w4a4.TensorCoreConvRotW4A4Layout = _FakeConvRotW4A4Layout


_ensure_stubs()

quantize_krea2 = importlib.import_module(f"{_PKG_NAME}.quantize_krea2")
sage_mask_guard = importlib.import_module(f"{_PKG_NAME}.sage_mask_guard")
svdquant_lora = importlib.import_module(f"{_PKG_NAME}.svdquant_lora")
svdquant_quantize = importlib.import_module(f"{_PKG_NAME}.svdquant_quantize")
svdquant_w4a4 = importlib.import_module(f"{_PKG_NAME}.svdquant_w4a4")
build_all_in_one = importlib.import_module(f"{_PKG_NAME}.build_all_in_one")


def _conf_tensor(conf: dict) -> torch.Tensor:
    return torch.tensor(list(json.dumps(conf).encode("utf-8")), dtype=torch.uint8)


class TestLoraForwardCaching(unittest.TestCase):
    """Bug 1: branchless w4a4/int8 models must cache _krea2_forward on first touch."""

    def test_branchless_model_does_not_compound_across_queued_prompts(self):
        torch.manual_seed(0)
        module = torch.nn.Linear(4, 4, bias=False)
        orig_forward = module.forward
        self.assertFalse(hasattr(module, "_krea2_forward"))

        l1_a = torch.randn(4, 2)
        l2_a = torch.randn(2, 4)
        l1_b = torch.randn(4, 2)
        l2_b = torch.randn(2, 4)

        # Prompt 1 builds its LoRA forward while module.forward is still unpatched.
        lora1_forward = svdquant_lora._make_lora_forward(module, (l1_a, l2_a), ())
        self.assertEqual(module._krea2_forward, orig_forward)

        # Prompt 1's patcher patches module.forward during sampling and stays resident.
        module.forward = lora1_forward

        # Prompt 2 queues before Prompt 1's patcher is unpatched.
        lora2_forward = svdquant_lora._make_lora_forward(module, (l1_b, l2_b), ())

        # KSampler unpatches Prompt 1 and patches Prompt 2.
        module.forward = lora2_forward

        x = torch.randn(3, 4)
        actual = module(x)
        expected = orig_forward(x) + (x @ l2_b.T) @ l1_b.T
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))

    def test_svdq_model_preserves_existing_krea2_forward(self):
        module = torch.nn.Linear(4, 4, bias=False)
        sentinel_forward = lambda x: module.weight @ x.T
        module._krea2_forward = sentinel_forward
        module.forward = lambda x: x  # some transient patched forward

        l1 = torch.randn(4, 2)
        l2 = torch.randn(2, 4)
        svdquant_lora._make_lora_forward(module, (l1, l2), ())
        self.assertIs(module._krea2_forward, sentinel_forward)


class TestQuantizeAllInOneInspectionAndFreeBytes(unittest.TestCase):
    """Bugs 2 & 3: DiT format/rank inspection, act_stats validation, and _free_bytes."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dit_path = os.path.join(self.tmp.name, "dit.safetensors")
        self.te_path = os.path.join(self.tmp.name, "te.safetensors")
        self.vae_path = os.path.join(self.tmp.name, "vae.safetensors")
        self.ckpt_dir = os.path.join(self.tmp.name, "checkpoints")
        self.out_dir = os.path.join(self.tmp.name, "output")
        self.temp_dir = os.path.join(self.tmp.name, "temp")
        os.makedirs(self.out_dir, exist_ok=True)
        save_file({"w": torch.zeros(2, 2)}, self.te_path)
        save_file({"w": torch.zeros(2, 2)}, self.vae_path)

    def _run_node(self, format="svdq", rank=64, output_name="", act_stats="",
                  convert_side_effect=None):
        node = svdquant_quantize.Krea2SVDQuantQuantizeAllInOne()
        full_paths = {
            ("diffusion_models", "dit.safetensors"): self.dit_path,
            ("text_encoders", "te.safetensors"): self.te_path,
            ("vae", "vae.safetensors"): self.vae_path,
        }
        mock_convert = mock.MagicMock(side_effect=convert_side_effect)
        mock_build = mock.MagicMock(return_value="built summary")
        fake_disk = mock.Mock(free=100 * 1024 ** 3)

        with mock.patch.object(svdquant_quantize.folder_paths, "get_full_path_or_raise",
                               side_effect=lambda f, n: full_paths[(f, n)]), \
             mock.patch.object(svdquant_quantize.folder_paths, "get_folder_paths",
                               return_value=[self.ckpt_dir]), \
             mock.patch.object(svdquant_quantize.folder_paths, "get_output_directory",
                               return_value=self.out_dir), \
             mock.patch.object(svdquant_quantize.folder_paths, "get_temp_directory",
                               return_value=self.temp_dir), \
             mock.patch.object(svdquant_quantize.shutil, "disk_usage",
                               return_value=fake_disk), \
             mock.patch.dict(quantize_krea2.QUANT_ALGOS, {
                 "int8_tensorwise": {"comfy_tensor_layout": "TensorCoreINT8Layout"},
                 "convrot_w4a4": {"comfy_tensor_layout": "TensorCoreConvRotW4A4Layout"},
                 "float8_e4m3fn": {"comfy_tensor_layout": "TensorCoreFP8Layout"},
             }), \
             mock.patch.object(svdquant_quantize, "convert", mock_convert), \
             mock.patch.object(build_all_in_one, "build_all_in_one_checkpoint", mock_build):
            res = node.run(
                source_dit="dit.safetensors",
                text_encoder="te.safetensors",
                vae="vae.safetensors",
                format=format,
                te_format="w4a4",
                rank=rank,
                refine_iters=10,
                groupsize=256,
                variant="turbo",
                output_name=output_name,
                overwrite=True,
                act_stats=act_stats,
                seed=0,
            )
        return res, mock_convert, mock_build

    def test_scaled_fp8_dit_runs_convert_when_target_is_not_fp8(self):
        save_file({
            "blocks.0.attn.wq.weight": torch.zeros(4, 4, dtype=torch.float8_e4m3fn),
            "blocks.0.attn.wq.weight_scale": torch.ones(1, dtype=torch.float32),
            "blocks.0.attn.wq.comfy_quant": _conf_tensor({"format": "float8_e4m3fn"}),
        }, self.dit_path)

        res, mock_convert, mock_build = self._run_node(format="svdq", rank=64)
        mock_convert.assert_called_once()
        self.assertEqual(mock_convert.call_args.args[2], "convrot_w4a4")
        self.assertEqual(mock_convert.call_args.args[5], 64)
        kwargs = mock_build.call_args.kwargs
        self.assertEqual(kwargs["fmt_name"], "svdq")
        self.assertEqual(kwargs["rank"], 64)
        self.assertIn("SVDQuant-W4A4-rank64", kwargs["out_path"])
        self.assertIn("Krea2 SVDQuant Checkpoint Loader", res["result"][0])

    def test_scaled_fp8_dit_skips_convert_when_target_is_fp8(self):
        save_file({
            "blocks.0.attn.wq.weight": torch.zeros(4, 4, dtype=torch.float8_e4m3fn),
            "blocks.0.attn.wq.weight_scale": torch.ones(1, dtype=torch.float32),
            "blocks.0.attn.wq.comfy_quant": _conf_tensor({"format": "float8_e4m3fn"}),
        }, self.dit_path)

        res, mock_convert, mock_build = self._run_node(format="fp8", rank=64)
        mock_convert.assert_not_called()
        kwargs = mock_build.call_args.kwargs
        self.assertEqual(kwargs["dit_path"], self.dit_path)
        self.assertEqual(kwargs["fmt_name"], "fp8")
        self.assertEqual(kwargs["rank"], 0)
        self.assertIn("-AllInOne-FP8-", kwargs["out_path"])
        self.assertIn("CheckpointLoaderSimple", res["result"][0])

    def test_already_quantized_branchless_w4a4_not_mislabeled_as_svdq(self):
        save_file({
            "blocks.0.attn.wq.weight": torch.zeros(4, 2, dtype=torch.int8),
            "blocks.0.attn.wq.weight_scale": torch.ones(4, dtype=torch.float32),
            "blocks.0.attn.wq.comfy_quant": _conf_tensor({"format": "convrot_w4a4"}),
        }, self.dit_path)

        res, mock_convert, mock_build = self._run_node(format="svdq", rank=64)
        mock_convert.assert_not_called()
        kwargs = mock_build.call_args.kwargs
        self.assertEqual(kwargs["fmt_name"], "w4a4")
        self.assertEqual(kwargs["rank"], 0)
        self.assertIn("-AllInOne-W4A4-", kwargs["out_path"])
        self.assertNotIn("SVDQuant", kwargs["out_path"])
        self.assertIn("CheckpointLoaderSimple", res["result"][0])

    def test_already_quantized_branchless_int8_not_mislabeled_as_svdq(self):
        save_file({
            "blocks.0.attn.wq.weight": torch.zeros(4, 4, dtype=torch.int8),
            "blocks.0.attn.wq.weight_scale": torch.ones(4, 1, dtype=torch.float32),
            "blocks.0.attn.wq.comfy_quant": _conf_tensor({"format": "int8_tensorwise"}),
        }, self.dit_path)

        res, mock_convert, mock_build = self._run_node(format="svdq", rank=64)
        mock_convert.assert_not_called()
        kwargs = mock_build.call_args.kwargs
        self.assertEqual(kwargs["fmt_name"], "int8")
        self.assertEqual(kwargs["rank"], 0)
        self.assertIn("-AllInOne-INT8-", kwargs["out_path"])
        self.assertIn("CheckpointLoaderSimple", res["result"][0])

    def test_already_quantized_svdq_derives_actual_rank_from_l1(self):
        save_file({
            "blocks.0.attn.wq.weight": torch.zeros(4, 2, dtype=torch.int8),
            "blocks.0.attn.wq.weight_scale": torch.ones(4, dtype=torch.float32),
            "blocks.0.attn.wq.comfy_quant": _conf_tensor({"format": "convrot_w4a4"}),
            "blocks.0.attn.wq.svdq_l1": torch.zeros(4, 128, dtype=torch.bfloat16),
            "blocks.0.attn.wq.svdq_l2": torch.zeros(128, 4, dtype=torch.bfloat16),
        }, self.dit_path)

        res, mock_convert, mock_build = self._run_node(format="svdq", rank=64)
        mock_convert.assert_not_called()
        kwargs = mock_build.call_args.kwargs
        self.assertEqual(kwargs["fmt_name"], "svdq")
        self.assertEqual(kwargs["rank"], 128)
        self.assertIn("SVDQuant-W4A4-rank128", kwargs["out_path"])
        self.assertIn("Krea2 SVDQuant Checkpoint Loader", res["result"][0])

    def test_allinone_act_stats_validation(self):
        save_file({"blocks.0.attn.wq.weight": torch.zeros(4, 4, dtype=torch.bfloat16)},
                  self.dit_path)

        with self.assertRaises(RuntimeError) as ctx1:
            self._run_node(format="w4a4", rank=64, act_stats="stats.safetensors")
        self.assertIn("svdq", str(ctx1.exception))

        with self.assertRaises(RuntimeError) as ctx2:
            self._run_node(format="svdq", rank=64, act_stats="nonexistent.safetensors")
        self.assertIn("act_stats file not found", str(ctx2.exception))

        stats_file = os.path.join(self.out_dir, "valid_stats.safetensors")
        save_file({"blocks.0.attn.wq": torch.ones(4)}, stats_file)
        _, mock_convert, _ = self._run_node(format="svdq", rank=64,
                                            act_stats="valid_stats.safetensors")
        self.assertEqual(mock_convert.call_args.kwargs["act_stats"], stats_file)

    def test_free_bytes_walks_up_nonexistent_dirs(self):
        nested = os.path.join(self.tmp.name, "missing_a", "missing_b", "out.safetensors")
        free = svdquant_quantize._free_bytes(nested)
        self.assertIsInstance(free, int)
        self.assertGreater(free, 0)

    def test_validate_inputs_nonexistent_checkpoints_dir_and_subdir(self):
        missing_ckpts = os.path.join(self.tmp.name, "models", "checkpoints")
        full_paths = {
            ("diffusion_models", "dit.safetensors"): self.dit_path,
            ("text_encoders", "te.safetensors"): self.te_path,
            ("vae", "vae.safetensors"): self.vae_path,
        }
        fake_disk = mock.Mock(free=100 * 1024 ** 3)
        with mock.patch.object(svdquant_quantize.folder_paths, "get_full_path_or_raise",
                               side_effect=lambda f, n: full_paths[(f, n)]), \
             mock.patch.object(svdquant_quantize.folder_paths, "get_folder_paths",
                               return_value=[missing_ckpts]), \
             mock.patch.object(svdquant_quantize.shutil, "disk_usage",
                               return_value=fake_disk) as mock_du, \
             mock.patch.dict(quantize_krea2.QUANT_ALGOS, {
                 "convrot_w4a4": {"comfy_tensor_layout": "TensorCoreConvRotW4A4Layout"},
             }):
            res = svdquant_quantize.Krea2SVDQuantQuantizeAllInOne.VALIDATE_INPUTS(
                source_dit="dit.safetensors",
                text_encoder="te.safetensors",
                vae="vae.safetensors",
                output_name="sub/my_ckpt",
                overwrite=False,
                variant="turbo",
                format="svdq",
                te_format="w4a4",
                rank=64,
            )
        self.assertIs(res, True)
        mock_du.assert_called_once_with(self.tmp.name)


class TestInstallCustomOpGuardsAndBias(unittest.TestCase):
    """Bug 4: _install_custom_op checks hasattr(weight, '_qdata') and casts bias device+dtype."""

    def _make_quantized_module(self, with_bias=True):
        module = torch.nn.Linear(4, 4, bias=with_bias)
        module.weight_function = None
        module.bias_function = None
        orig_calls = []

        def orig_forward(x, *args, **kwargs):
            orig_calls.append((x, args, kwargs))
            return x + 1.0

        module.forward = orig_forward

        class _FakeParams:
            transposed = False
            convrot_groupsize = 256
            quant_group_size = 16
            linear_dtype = "int4"
            scale = torch.ones(4, dtype=torch.float32)

        class _FakeWeight:
            _params = _FakeParams()
            _qdata = torch.zeros(4, 2, dtype=torch.int8, device="cpu")

        module._parameters.pop("weight", None)
        module.weight = _FakeWeight()
        return module, orig_calls

    def test_fallback_when_weight_lacks_qdata(self):
        module, orig_calls = self._make_quantized_module(with_bias=False)
        with mock.patch.object(svdquant_w4a4, "_w4a4_op", return_value=lambda *a: None):
            self.assertTrue(svdquant_w4a4._install_custom_op(module))

        # Replace weight with a plain tensor (no _qdata) after op installation.
        module._parameters.pop("weight", None)
        module.weight = torch.nn.Parameter(torch.randn(4, 4))
        x = torch.randn(2, 4)
        out = module(x)
        self.assertEqual(len(orig_calls), 1)
        self.assertTrue(torch.equal(out, x + 1.0))

    def test_bias_cast_to_input_dtype_and_device(self):
        module, orig_calls = self._make_quantized_module(with_bias=True)
        module.bias = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))
        recorded_bias = []

        def fake_impl(x, qweight, wscales, bias=None, **kw):
            recorded_bias.append(bias)
            return torch.zeros(x.shape[0], qweight.shape[0], dtype=x.dtype, device=x.device)

        with mock.patch.object(svdquant_w4a4, "_w4a4_op", return_value=lambda *a: None), \
             mock.patch.object(svdquant_w4a4, "_resolve_impl", return_value=fake_impl), \
             mock.patch.object(svdquant_w4a4.comfy.model_management, "cast_to",
                               wraps=lambda t, dtype, device: t.to(dtype=dtype, device=device)) as spy_cast:
            self.assertTrue(svdquant_w4a4._install_custom_op(module))
            x = torch.randn(2, 4, dtype=torch.bfloat16)
            _ = module(x)

        self.assertEqual(len(orig_calls), 0)
        spy_cast.assert_called_once_with(module.bias, torch.bfloat16, x.device)
        self.assertEqual(recorded_bias[0].dtype, torch.bfloat16)
        self.assertEqual(recorded_bias[0].device, x.device)


class TestSageMaskGuardCrossAttention(unittest.TestCase):
    """Bug 5: _guard must bail to stock attention when k (args[1]) < 64 tokens."""

    def test_cross_attention_short_k_bails_to_stock(self):
        for skip_reshape in (False, True):
            with self.subTest(skip_reshape=skip_reshape):
                override_calls = []
                stock_calls = []

                def override(func, *args, **kwargs):
                    override_calls.append(args)
                    return "override"

                def stock(*args, **kwargs):
                    stock_calls.append(args)
                    return "stock"

                guarded = sage_mask_guard._guard(override)
                if skip_reshape:
                    q = torch.randn(1, 8, 128, 16)
                    k = torch.randn(1, 8, 12, 16)
                    v = torch.randn(1, 8, 12, 16)
                else:
                    q = torch.randn(1, 128, 128)
                    k = torch.randn(1, 12, 128)
                    v = torch.randn(1, 12, 128)

                out = guarded(stock, q, k, v, 8, skip_reshape=skip_reshape)
                self.assertEqual(out, "stock")
                self.assertEqual(len(stock_calls), 1)
                self.assertEqual(len(override_calls), 0)

    def test_long_q_and_k_calls_override(self):
        override_calls = []
        stock_calls = []

        def override(func, *args, **kwargs):
            override_calls.append(args)
            return "override"

        def stock(*args, **kwargs):
            stock_calls.append(args)
            return "stock"

        guarded = sage_mask_guard._guard(override)
        q = torch.randn(1, 64, 128)
        k = torch.randn(1, 64, 128)
        v = torch.randn(1, 64, 128)
        out = guarded(stock, q, k, v, 8)
        self.assertEqual(out, "override")
        self.assertEqual(len(override_calls), 1)
        self.assertEqual(len(stock_calls), 0)

    def test_short_q_or_float_mask_bails_to_stock(self):
        override_calls = []
        stock_calls = []

        guarded = sage_mask_guard._guard(lambda *a, **kw: override_calls.append(a) or "override")
        stock = lambda *a, **kw: stock_calls.append(a) or "stock"

        # Short q, long k
        out1 = guarded(stock, torch.randn(1, 12, 128), torch.randn(1, 128, 128),
                       torch.randn(1, 128, 128), 8)
        # Long q and k, float mask
        out2 = guarded(stock, torch.randn(1, 64, 128), torch.randn(1, 64, 128),
                       torch.randn(1, 64, 128), 8, mask=torch.zeros(1, 1, 64, 64))

        self.assertEqual(out1, "stock")
        self.assertEqual(out2, "stock")
        self.assertEqual(len(stock_calls), 2)
        self.assertEqual(len(override_calls), 0)


if __name__ == "__main__":
    unittest.main()
