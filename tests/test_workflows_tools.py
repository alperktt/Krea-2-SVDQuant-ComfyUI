"""CPU-only unit tests for workflow generation, contact_sheet, and fidelity_bench."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest

from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS_DIR = os.path.join(REPO_ROOT, "tools")
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import build_workflows as bw  # noqa: E402
import contact_sheet as cs  # noqa: E402
import fidelity_bench as fb  # noqa: E402


WORKFLOW_BUILDERS = (
    ("krea2_turbo_svdquant_w4a4_t2i", bw.build_turbo),
    ("krea2_turbo_all_in_one_t2i", bw.build_all_in_one_turbo),
    ("krea2_base_svdquant_w4a4_t2i", bw.build_base),
    ("krea2_turbo_svdquant_w4a4_lora", bw.build_lora),
    ("krea2_svdquant_diagnostics", bw.build_diagnostics),
    ("krea2_quantize", bw.build_quantize),
    ("krea2_quantize_all_in_one", bw.build_quantize_all_in_one),
    ("krea2_quantize_calibrated", bw.build_quantize_calibrated),
)


class TestBuildWorkflows(unittest.TestCase):
    def test_lora_ui_wiring_chains_lora1_to_lora2_to_sampler(self):
        ui_path = os.path.join(bw.OUT_DIR, "krea2_turbo_svdquant_w4a4_lora.json")
        with open(ui_path, encoding="utf-8") as fh:
            graph = json.load(fh)

        nodes = {n["id"]: n for n in graph["nodes"]}
        links = {l[0]: l for l in graph["links"]}

        loras = [n for n in graph["nodes"] if n["type"] == "Krea2SVDQuantLoraLoader"]
        self.assertEqual(len(loras), 2)
        lora1, lora2 = loras
        self.assertEqual(lora1["mode"], 0)
        self.assertEqual(lora2["mode"], 4)

        sampler = next(n for n in graph["nodes"] if n["type"] == "KSampler")

        # lora1 -> lora2
        lora2_in_lid = lora2["inputs"][0]["link"]
        self.assertIsNotNone(lora2_in_lid)
        self.assertEqual(links[lora2_in_lid][1], lora1["id"])
        self.assertEqual(links[lora2_in_lid][3], lora2["id"])

        # lora2 -> sampler (and lora1 does not bypass lora2 in the UI graph)
        sampler_model_in = next(inp for inp in sampler["inputs"] if inp["name"] == "model")
        sampler_in_lid = sampler_model_in["link"]
        self.assertIsNotNone(sampler_in_lid)
        self.assertEqual(links[sampler_in_lid][1], lora2["id"])
        self.assertEqual(links[sampler_in_lid][3], sampler["id"])
        self.assertEqual(lora2["outputs"][0]["links"], [sampler_in_lid])
        self.assertEqual(lora1["outputs"][0]["links"], [lora2_in_lid])
        self.assertIn(nodes[lora2["id"]]["id"], nodes)

    def test_lora_api_graph_resolves_through_bypassed_lora2(self):
        api_path = os.path.join(bw.OUT_DIR, "krea2_turbo_svdquant_w4a4_lora_api.json")
        with open(api_path, encoding="utf-8") as fh:
            api = json.load(fh)

        lora_ids = [nid for nid, node in api.items() if node["class_type"] == "Krea2SVDQuantLoraLoader"]
        self.assertEqual(len(lora_ids), 1)
        sampler = next(node for node in api.values() if node["class_type"] == "KSampler")
        self.assertEqual(sampler["inputs"]["model"], [lora_ids[0], 0])

    def test_serialize_api_resolves_chained_bypass_nodes(self):
        g = bw.Graph()
        src = g.add("Loader", 0, 0, outputs=[("MODEL", "MODEL")])
        b1 = g.add("BypassA", 1, 0, inputs=[("model", "MODEL")], outputs=[("model", "MODEL")],
                   mode=4, api=False)
        b2 = g.add("BypassB", 2, 0, inputs=[("model", "MODEL")], outputs=[("model", "MODEL")],
                   mode=4, api=False)
        dst = g.add("Sampler", 3, 0, inputs=[("model", "MODEL")])
        g.link(src, "MODEL", b1, "model")
        g.link(b1, "model", b2, "model")
        g.link(b2, "model", dst, "model")

        api = g.serialize_api()
        self.assertEqual(sorted(api), ["1", "2"])
        self.assertEqual(api["2"]["inputs"]["model"], ["1", 0])

    def test_committed_workflows_match_build_workflows(self):
        bw._check_adapter_constant()
        for name, build in WORKFLOW_BUILDERS:
            graph, api = build()
            for suffix, payload in ((".json", graph), ("_api.json", api)):
                path = os.path.join(bw.OUT_DIR, name + suffix)
                with open(path, encoding="utf-8") as fh:
                    committed = fh.read()
                expected = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
                self.assertEqual(committed, expected, f"stale workflow JSON: {path}")

    def test_svd_delta_documented_in_lora_note_and_docs(self):
        self.assertIn("svd delta", bw.LORA_NOTE)
        for rel in ("workflows/README.md", "TROUBLESHOOTING.md"):
            with open(os.path.join(REPO_ROOT, rel), encoding="utf-8") as fh:
                self.assertIn("svd delta", fh.read(), f"missing svd delta in {rel}")


class TestContactSheetVariant(unittest.TestCase):
    def setUp(self):
        self.addCleanup(fb.select_variant, "turbo")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _touch_png(self, subdir: str, filename: str) -> None:
        folder = os.path.join(self.tmp.name, subdir)
        os.makedirs(folder, exist_ok=True)
        Image.new("RGB", (16, 16), (120, 140, 160)).save(os.path.join(folder, filename))

    def test_variant_base_reads_fb_base_and_writes_sheets_there(self):
        self._touch_png("fb", f"base__bf16__01_dense_text__s{fb.SEEDS[0]}_00001_.png")
        self._touch_png("fb_base", f"base__bf16__01_dense_text__s{fb.SEEDS[0]}_00001_.png")
        self._touch_png("fb_base", f"base__r256aa__01_dense_text__s{fb.SEEDS[0]}_00001_.png")

        rc = cs.main(["--output-dir", self.tmp.name, "--variant", "base", "--cell", "32"])
        self.assertEqual(rc, 0)
        self.assertEqual(fb.SUBDIR, "fb_base")
        self.assertIs(fb.CHECKPOINTS, fb.CHECKPOINTS_BASE)
        self.assertTrue(
            os.path.isfile(os.path.join(self.tmp.name, "fb_base", "sheets", "sheet_base_01_dense_text.png"))
        )
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "fb", "sheets")))

    def test_variant_turbo_default_reads_fb(self):
        self._touch_png("fb", f"base__bf16__01_dense_text__s{fb.SEEDS[0]}_00001_.png")
        self._touch_png("fb_base", f"base__bf16__01_dense_text__s{fb.SEEDS[0]}_00001_.png")

        rc = cs.main(["--output-dir", self.tmp.name, "--cell", "32"])
        self.assertEqual(rc, 0)
        self.assertEqual(fb.SUBDIR, "fb")
        self.assertIs(fb.CHECKPOINTS, fb.CHECKPOINTS_TURBO)
        self.assertTrue(
            os.path.isfile(os.path.join(self.tmp.name, "fb", "sheets", "sheet_base_01_dense_text.png"))
        )

    def test_variant_base_errors_when_fb_base_missing_even_if_fb_exists(self):
        self._touch_png("fb", f"base__bf16__01_dense_text__s{fb.SEEDS[0]}_00001_.png")
        with self.assertRaises(SystemExit) as ctx:
            cs.main(["--output-dir", self.tmp.name, "--variant", "base"])
        self.assertIn("fb_base", str(ctx.exception))


class TestFidelityBenchFilters(unittest.TestCase):
    def setUp(self):
        self.addCleanup(fb.select_variant, "turbo")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        fb.select_variant("turbo")
        self.out_root = os.path.join(self.tmp.name, fb.SUBDIR)
        os.makedirs(self.out_root, exist_ok=True)
        # Only objects prompt at SEEDS[1]
        for ckpt in ("bf16", "r64"):
            path = os.path.join(
                self.out_root, f"base__{ckpt}__01_dense_text__s{fb.SEEDS[1]}_00001_.png"
            )
            Image.new("RGB", (16, 16), (80, 90, 100)).save(path)

    def _args(self, seeds=None, group=None):
        return types.SimpleNamespace(
            output_dir=self.tmp.name,
            variant="turbo",
            out=None,
            device="cpu",
            seeds=seeds,
            group=group,
        )

    def test_empty_group_filter_raises_system_exit(self):
        with self.assertRaises(SystemExit) as ctx:
            fb.score(self._args(group="people"))
        self.assertIn("group=people", str(ctx.exception))

    def test_zero_seeds_filter_raises_system_exit(self):
        with self.assertRaises(SystemExit) as ctx:
            fb.score(self._args(seeds=0))
        self.assertIn("seeds=0", str(ctx.exception))

    def test_non_matching_seed_prefix_raises_system_exit(self):
        with self.assertRaises(SystemExit) as ctx:
            fb.score(self._args(seeds=1))
        self.assertIn("seeds=1", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
