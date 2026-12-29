#!/usr/bin/env python3
"""Deterministic tests for the cyber-llama autodial / model-router scripts.

Run with:  python3 tests/test_cyber_llama_router.py
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import cyber_llama_autodial as autodial  # noqa: E402
import cyber_llama_model_router as router  # noqa: E402

MIB = 1024 * 1024
DORY2_PATTERN = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-"


def _dory2_gguf() -> dict:
    return {
        "valid": True,
        "error": None,
        "bytes": 8243634912,
        "architecture": "dory2",
        "name": "Dory2-test",
        "context_length": 262144,
        "block_count": 52,
        "embedding_length": 3072,
        "head_count": 24,
        "head_count_kv": 8,
        "key_length": 128,
        "value_length": 128,
        "layer_pattern": DORY2_PATTERN,
        "input_layer_count": 14,
        "recurrent_layer_count": 24,
        "output_layer_count": 14,
        "num_loops": 4,
        "recurrent_kv_cache_mode": "per_loop",
        "ssm_householder_count": 3,
        "ssm_inner_size": 3072,
        "ssm_state_size": 64,
        "ssm_group_count": 8,
        "ssm_conv_kernel": 4,
    }


def _fake_selected(model_path: str) -> dict:
    return {
        "ngl": 99,
        "ctx": 4096 + len(Path(model_path).name),
        "parallel": 1,
        "batch": 1024,
        "ubatch": 128,
        "kv_type": "q8_0",
        "threads": 4,
        "threads_batch": 8,
    }


class TestAutodial(unittest.TestCase):
    def test_dory2_analytic_hybrid_kv_and_fixed_state(self):
        g = _dory2_gguf()
        est = autodial.analytic_estimate(g, "q8_0")
        self.assertIsNotNone(est)
        self.assertIn("dory2", est["source"])
        # 15 logical attention KV layers (2 input + 3*4 recurrent + 1 output).
        expected_slope = 15 * 8 * (128 + 128) * 1.05 / MIB
        self.assertAlmostEqual(est["context_mib_per_token"], expected_slope, places=6)
        # 56 logical recurrent layers * (conv + state) F32.
        conv_dim = 3 * 3072 + 4 * 8 * 64
        per_layer_bytes = (64 * 3072 + 3 * conv_dim) * 4
        expected_fixed = 56 * per_layer_bytes / MIB
        self.assertAlmostEqual(est["fixed_mib"], expected_fixed, places=1)
        self.assertTrue(autodial.is_hybrid_gguf(g))
        self.assertFalse(autodial.is_hybrid_gguf({"architecture": "llama", "head_count_kv": 8}))

    def test_partial_offload_uses_two_point_calibration(self):
        g = _dory2_gguf()
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "Dory2-BF16.gguf"
            model_path.write_bytes(b"GGUF")  # only is_file() is used after patching parser

            def fake_fit(fit_bin, model, ctx, parallel, batch, ubatch, kv_type):
                if ctx == 262144:
                    context_mib = 8356
                elif ctx == 4096:
                    context_mib = 324
                else:
                    return None
                return {
                    "total_mib": 8176,
                    "free_mib": 7204,
                    "self_mib": 7481,
                    "model_mib": 7086,
                    "context_mib": context_mib,
                    "compute_mib": 134,
                    "probe_ctx": ctx,
                    "probe_parallel": parallel,
                    "probe_batch": batch,
                    "probe_ubatch": ubatch,
                    "source": "llama-fit-params:--fit-print",
                }

            args = SimpleNamespace(
                model=str(model_path), fit_bin="/nonexistent/llama-fit-params",
                kv_type="auto", workload="balanced", min_ctx=2048, max_ctx=0,
                reserve_mib=512, prefer_parallel=4, max_parallel=8,
                threads=0, threads_batch=0, batch=0, ubatch=0, profile_out="",
            )
            gpu = {
                "present": True, "state": "MEASURED:sysfs", "is_rx6600": True,
                "vram_total_bytes": 7204 * MIB, "vram_used_bytes": 0,
                "card": "card1", "pci_id": "1002:73ff",
            }
            host = {"cpu_cores": 8, "cpu_threads": 16, "vulkan_icd_dir_present": True,
                    "ram_total_bytes": 64 * 1024 * MIB, "ram_available_bytes": 32 * 1024 * MIB}
            with mock.patch.object(autodial, "parse_gguf_metadata", return_value=g), \
                 mock.patch.object(autodial, "detect_gpu", return_value=gpu), \
                 mock.patch.object(autodial, "detect_host", return_value=host), \
                 mock.patch.object(autodial, "query_fit_params", side_effect=fake_fit):
                prof = autodial.autodial(args)

            self.assertEqual(prof["state"], "OK:partial-offload-fallback")
            sel = prof["selected"]
            mem = prof["memory"]
            self.assertEqual(sel["ctx"], 2048)
            self.assertEqual(sel["parallel"], 1)
            self.assertEqual(sel["ubatch"], 128)
            self.assertEqual(sel["ngl"], 46)
            self.assertAlmostEqual(mem["fixed_mib"], 196.5, delta=0.2)
            self.assertAlmostEqual(mem["context_mib_per_token"], 0.031126, places=5)
            # Offloaded share + fixed + context + compute must fit the budget.
            self.assertGreaterEqual(mem["headroom_after_mib"], 0.0)
            self.assertLess(mem["headroom_after_mib"], 64.0)
            self.assertIn("NODATA:partial-offload-slow-on-rx6600", prof["nodata"])

    def test_dory2_analytic_fallback_partial_offload(self):
        g = _dory2_gguf()
        with tempfile.TemporaryDirectory() as td:
            model_path = Path(td) / "Dory2-BF16.gguf"
            model_path.write_bytes(b"GGUF")
            args = SimpleNamespace(
                model=str(model_path), fit_bin="/nonexistent/llama-fit-params",
                kv_type="auto", workload="balanced", min_ctx=2048, max_ctx=0,
                reserve_mib=512, prefer_parallel=4, max_parallel=8,
                threads=0, threads_batch=0, batch=0, ubatch=0, profile_out="",
            )
            gpu = {
                "present": True, "state": "MEASURED:sysfs", "is_rx6600": True,
                "vram_total_bytes": 7204 * MIB, "vram_used_bytes": 0,
                "card": "card1", "pci_id": "1002:73ff",
            }
            host = {"cpu_cores": 8, "cpu_threads": 16, "vulkan_icd_dir_present": True,
                    "ram_total_bytes": 64 * 1024 * MIB, "ram_available_bytes": 32 * 1024 * MIB}
            with mock.patch.object(autodial, "parse_gguf_metadata", return_value=g), \
                 mock.patch.object(autodial, "detect_gpu", return_value=gpu), \
                 mock.patch.object(autodial, "detect_host", return_value=host), \
                 mock.patch.object(autodial, "query_fit_params", return_value=None):
                prof = autodial.autodial(args)
            self.assertIn(prof["state"], ("OK:partial-offload-fallback", "OK:cpu-only-fallback"))
            sel = prof["selected"]
            self.assertLessEqual(sel["ctx"], 8192)
            self.assertGreaterEqual(sel["ctx"], 512)
            self.assertLess(sel["ngl"], 52)
            self.assertIn("NODATA:llama-fit-params-unavailable", prof["nodata"])


class TestRouterHelpers(unittest.TestCase):
    def test_find_models_skips_mmproj_and_later_shards(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "model-Q4_K_M.gguf").write_bytes(b"x")
            (root / "mmproj-model-BF16.gguf").write_bytes(b"x")
            (root / "big-00001-of-00004.gguf").write_bytes(b"x")
            (root / "big-00002-of-00004.gguf").write_bytes(b"x")
            (root / "big-00004-of-00004.gguf").write_bytes(b"x")
            sub = root / "nested"
            sub.mkdir()
            (sub / "nested-model.gguf").write_bytes(b"x")
            found = sorted(p.name for p in router.find_models([str(root)]))
            self.assertEqual(sorted(["model-Q4_K_M.gguf", "big-00001-of-00004.gguf", "nested-model.gguf"]), found)

    def test_parse_overrides_and_merge_preserve(self):
        sel = _fake_selected("Qwen3.5-9B-Q4_K_M.gguf")
        base = router.preset_section("Qwen3.5-9B-Q4_K_M", sel)
        self.assertIn("ctx-size = %d" % sel["ctx"], base)
        self.assertNotIn("reasoning-budget", base)

        with tempfile.TemporaryDirectory() as td:
            ov_path = Path(td) / "models.overrides.ini"
            ov_path.write_text(
                "; operator tuning\n"
                "[*]\n"
                "threads = 6\n"
                "cont-batching = false\n"
                "\n"
                "[Qwen3.5-9B-Q4_K_M]\n"
                "ctx-size = 73728\n"
                "reasoning-budget = 0\n"
                "parallel = 2\n"
                "n-gpu-layers = 80\n",
                encoding="utf-8",
            )
            ov = router.parse_overrides(ov_path)
            merged = router.preset_section("Qwen3.5-9B-Q4_K_M", sel, ov)
            self.assertIn("ctx-size = 73728", merged)
            self.assertIn("reasoning-budget = 0", merged)
            self.assertIn("parallel = 2", merged)
            self.assertIn("n-gpu-layers = 80", merged)
            self.assertIn("threads = 6", merged)
            self.assertIn("cont-batching = false", merged)
            # Non-overridden options retain autodial values.
            self.assertIn("batch-size = 1024", merged)
            self.assertIn("ubatch-size = 128", merged)
            self.assertIn("cache-type-k = q8_0", merged)
            self.assertEqual(merged.count("ctx-size ="), 1)
            self.assertEqual(merged.count("reasoning-budget ="), 1)

    def test_parse_overrides_rejects_malformed(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.ini"
            p.write_text("ctx-size = 4096\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                router.parse_overrides(p)
            p.write_text("[m]\nnot a kv line\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                router.parse_overrides(p)
            p.write_text("[m]\n1bad = 2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                router.parse_overrides(p)


class TestRouterMain(unittest.TestCase):
    def _run_main(self, argv: list[str], profiles: dict[str, dict] | None = None):
        fake = profiles or {}

        def fake_autodial(ns):
            name = Path(ns.model).stem
            if name in fake:
                if isinstance(fake[name], Exception):
                    raise fake[name]
                return fake[name]
            return {
                "state": "OK:autodialed",
                "selected": _fake_selected(ns.model),
                "memory": {"source": "test"},
                "rationale": [],
                "nodata": [],
                "model": {"n_ctx_train": 32768, "architecture": "test"},
            }

        out = io.StringIO()
        err = io.StringIO()
        with mock.patch.object(router.autodial, "autodial", side_effect=fake_autodial), \
             mock.patch.object(sys, "argv", ["cyber_llama_model_router.py"] + argv), \
             contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = router.main()
        return rc, out.getvalue(), err.getvalue()

    def test_refresh_links_all_and_preserves_overrides_then_default(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            root = td / "models_root"
            (root / "sub").mkdir(parents=True)
            qwen = root / "qwen" / "Qwen3.5-9B-Q4_K_M.gguf"
            qwen.parent.mkdir(parents=True)
            qwen.write_bytes(b"x")
            dory = root / "sub" / "Dory2-BF16.gguf"
            dory.write_bytes(b"x")

            models_dir = td / "router" / "models"
            preset_out = td / "router" / "models.ini"
            json_out = td / "router" / "models.json"
            preset_out.parent.mkdir(parents=True, exist_ok=True)
            overrides = preset_out.with_suffix(".overrides.ini")
            overrides.write_text(
                "[Qwen3.5-9B-Q4_K_M]\n"
                "ctx-size = 73728\n"
                "reasoning-budget = 0\n"
                "parallel = 2\n"
                "n-gpu-layers = 80\n",
                encoding="utf-8",
            )
            base_argv = [
                "--models-root", str(root),
                "--models-dir", str(models_dir),
                "--preset-out", str(preset_out),
                "--json-out", str(json_out),
                "--reserve-mib", "512",
                "--min-ctx", "2048",
            ]
            rc, out, err = self._run_main(base_argv)
            self.assertEqual(rc, 0, err)
            self.assertTrue((models_dir / "Qwen3.5-9B-Q4_K_M.gguf").is_symlink())
            self.assertTrue((models_dir / "Dory2-BF16.gguf").is_symlink())
            self.assertEqual(
                (models_dir / "Qwen3.5-9B-Q4_K_M.gguf").resolve(), qwen.resolve()
            )
            ini = preset_out.read_text(encoding="utf-8")
            self.assertIn("[Qwen3.5-9B-Q4_K_M]", ini)
            self.assertIn("[Dory2-BF16]", ini)
            self.assertIn("ctx-size = 73728", ini)
            self.assertIn("reasoning-budget = 0", ini)
            self.assertIn("n-gpu-layers = 80", ini)
            self.assertIn("parallel = 2", ini)
            # Dory2 gets its autodialed ctx.
            self.assertIn("ctx-size = %d" % _fake_selected(str(dory))["ctx"], ini)
            manifest = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["models"]), 2)
            self.assertEqual(manifest["overrides_file"], str(overrides))
            by_name = {m["name"]: m for m in manifest["models"]}
            self.assertIn("reasoning-budget", by_name["Qwen3.5-9B-Q4_K_M"]["overrides_applied"])
            self.assertTrue(by_name["Qwen3.5-9B-Q4_K_M"]["preset_written"])
            self.assertEqual(manifest["unmatched_overrides"], [])
            self.assertIn("overrides=ctx-size,n-gpu-layers,parallel,reasoning-budget", out)

            # Second refresh: add a model, remove one, keep overrides.
            extra = root / "extra.gguf"
            extra.write_bytes(b"x")
            dory.unlink()
            rc, out, err = self._run_main(base_argv)
            self.assertEqual(rc, 0, err)
            self.assertTrue((models_dir / "extra.gguf").is_symlink())
            self.assertFalse((models_dir / "Dory2-BF16.gguf").exists())
            self.assertFalse((models_dir / "Dory2-BF16.gguf").is_symlink())
            ini = preset_out.read_text(encoding="utf-8")
            self.assertNotIn("[Dory2-BF16]", ini)
            self.assertIn("[extra]", ini)
            self.assertIn("ctx-size = 73728", ini)

            # Remove overrides file -> default auto-dialed value comes back.
            overrides.unlink()
            rc, out, err = self._run_main(base_argv)
            self.assertEqual(rc, 0, err)
            ini = preset_out.read_text(encoding="utf-8")
            self.assertIn("ctx-size = %d" % _fake_selected(str(qwen))["ctx"], ini)
            self.assertNotIn("reasoning-budget", ini)
            self.assertNotIn("73728", ini)
            manifest = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertIsNone(manifest["overrides_file"])

    def test_sharded_model_links_managed_dir_and_errors_are_isolated(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            root = td / "root"
            root.mkdir()
            (root / "big-00001-of-00002.gguf").write_bytes(b"x")
            (root / "big-00002-of-00002.gguf").write_bytes(b"x")
            (root / "boom.gguf").write_bytes(b"x")
            models_dir = td / "models"
            preset_out = td / "models.ini"
            json_out = td / "models.json"
            profiles = {"boom": RuntimeError("synthetic failure")}
            rc, out, err = self._run_main([
                "--models-root", str(root),
                "--models-dir", str(models_dir),
                "--preset-out", str(preset_out),
                "--json-out", str(json_out),
                "--reserve-mib", "512",
            ], profiles=profiles)
            self.assertEqual(rc, 0, err)
            shard_dir = models_dir / "big"
            self.assertTrue(shard_dir.is_dir())
            self.assertTrue((shard_dir / "big-00001-of-00002.gguf").is_symlink())
            self.assertTrue((shard_dir / "big-00002-of-00002.gguf").is_symlink())
            self.assertTrue((shard_dir / router._MARKER).is_file())
            ini = preset_out.read_text(encoding="utf-8")
            self.assertIn("[big]", ini)
            self.assertNotIn("[boom]", ini)
            manifest = json.loads(json_out.read_text(encoding="utf-8"))
            states = {m["name"]: m["state"] for m in manifest["models"]}
            self.assertEqual(states["big"], "OK:autodialed")
            self.assertIn("NODATA:autodial-exception:RuntimeError:synthetic failure", states["boom"])

    def test_malformed_overrides_fail_without_mutation(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            root = td / "root"
            root.mkdir()
            (root / "m.gguf").write_bytes(b"x")
            models_dir = td / "models"
            preset_out = td / "models.ini"
            preset_out.write_text("[old]\nversion = 1\n", encoding="utf-8")
            ov = preset_out.with_suffix(".overrides.ini")
            ov.write_text("[m]\nbadline\n", encoding="utf-8")
            rc, out, err = self._run_main([
                "--models-root", str(root),
                "--models-dir", str(models_dir),
                "--preset-out", str(preset_out),
            ])
            self.assertEqual(rc, 2)
            self.assertIn("invalid overrides file", err)
            self.assertEqual(preset_out.read_text(encoding="utf-8"), "[old]\nversion = 1\n")
            self.assertFalse(models_dir.exists())


class TestLauncher(unittest.TestCase):
    def test_dry_run_does_not_refresh_or_write(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            root = td / "root"
            root.mkdir()
            (root / "m.gguf").write_bytes(b"x")
            models_dir = td / "models"
            preset = td / "models.ini"
            manifest = td / "models.json"
            env = os.environ.copy()
            env["CYBER_LLAMA_ROUTER_MANIFEST"] = str(manifest)
            env["CYBER_LLAMA_SERVER_BIN"] = str(td / "no-such-server")
            proc = subprocess.run(
                ["bash", str(SCRIPTS / "launch_cyber_llama_router.sh"),
                 "--dry-run", "--dev-mode",
                 "--models-root", str(root),
                 "--models-dir", str(models_dir),
                 "--preset-out", str(preset),
                 "--reserve-mib", "512"],
                env=env, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("DRY-RUN", proc.stdout)
            self.assertIn("skipping model/preset refresh", proc.stdout)
            self.assertFalse(preset.exists())
            self.assertFalse(manifest.exists())
            self.assertFalse(models_dir.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
