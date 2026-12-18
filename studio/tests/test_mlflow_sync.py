"""mlflow_sync without MLflow: what a run record holds, what is never logged, the YAML config, outside records and change detection."""
import json, os, sys, tempfile, time, unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import mlflow_sync as M


def make_run(root, name="r1", reader=True):
    d = Path(root) / name; (d / "curves").mkdir(parents=True); (d / "checkpoints").mkdir()
    (d / "status.json").write_text(json.dumps({"stage": "done", "detail": "pack written"}))
    (d / "trainer_args.json").write_text(json.dumps({"args": {"run_dir": f"studio/runs/{name}", "card": "anc", "config": "light", "seed": 3, "pretrained": "mixed_v3", "settings": "/tmp/x.json"},
                                                     "settings": {"preset": "light", "hp": {"lr": 3e-4, "batch": 64, "aug": {"rot": 5.0}}, "arch_name": "crnn", "arch_params": 538000,
                                                                  "arch": {"schema": 2, "backbone": [{"type": "conv2d", "out": 32, "pool": [2, 2]}]}}}))
    (d / "results.json").write_text(json.dumps({"card": "anc", "n_cells": 100, "n_pages": 12, "split_unit": "page", "minutes": 4.5,
                                                "cv_all": {"n": 100, "k": 70, "exact": 0.7, "lo": 0.6, "hi": 0.78, "cer": 0.12},
                                                "fields": [{"field": "row_02", "n": 40, "exact": 0.9, "lo": 0.77, "cer": 0.05, "status": "ship"}, {"field": "row_07", "n": 30, "exact": 0.2, "lo": 0.1, "cer": 0.4, "status": "review"}],
                                                "pack": {"id": "anc", "version": 7}}))
    (d / "curves" / "fold-0.json").write_text(json.dumps([{"epoch": 1, "loss": 2.0, "val_exact": 0.1, "lr": 3e-4}, {"epoch": 2, "loss": 1.0, "val_exact": 0.4, "lr": 3e-4}]))
    for n in ("fold-0-best.pt", "fold-0-last.pt", "fold-0-e10.pt", "fold-1-best.pt"): (d / "checkpoints" / n).write_bytes(b"w")
    for n in ("cv_predictions.json", "merged_labels.csv", "folds.json"): (d / n).write_text("patient-derived")
    if reader: (d / "reader.onnx").write_bytes(b"onnx")
    return d


class RunRecord(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.d = make_run(self.tmp.name); self.r = M.run_record(self.d)

    def tearDown(self): self.tmp.cleanup()

    def test_params_and_metrics(self):
        p, m = self.r["params"], self.r["metrics"]
        self.assertEqual((p["card"], p["seed"], p["pretrained"], p["arch_name"], p["hp.lr"], p["aug.rot"]), ("anc", 3, "mixed_v3", "crnn", 3e-4, 5.0))
        self.assertEqual((m["cv.exact"], m["cv.lo"], m["fields.shipped"], m["fields.total"], m["field.row_07.exact"]), (0.7, 0.6, 1, 2, 0.2))
        self.assertEqual(self.r["curves"]["fold0.val_exact"], [(1, 0.1), (2, 0.4)])
        self.assertEqual(self.r["tags"]["pack.version"], "7")

    def test_only_best_checkpoints_and_reader(self):
        self.assertEqual([c.name for c in self.r["checkpoints"]], ["fold-0-best.pt", "fold-1-best.pt"])
        self.assertEqual([c.name for c in self.r["readers"]], ["reader.onnx"])

    def test_labels_never_logged(self):
        logged = {f.name for f in self.r["files"]} | {c.name for c in self.r["checkpoints"]} | {c.name for c in self.r["readers"]}
        for n in ("cv_predictions.json", "merged_labels.csv", "folds.json"): self.assertNotIn(n, logged)
        self.assertTrue(M.SKIP_ARTIFACTS >= {"cv_predictions.json", "merged_labels.csv"})

    def test_train_config_yaml(self):
        cfg = self.r["config"]; self.assertNotIn("settings", cfg["args"]); self.assertNotIn("run_dir", cfg["args"])
        y = M.to_yaml(cfg)
        for line in ("card: anc", "  seed: 3", "  lr: 0.0003", "      - type: conv2d", "        pool:", "          - 2"): self.assertIn(line, y)

    def test_not_a_run(self):
        e = Path(self.tmp.name) / "empty"; e.mkdir(); self.assertIsNone(M.run_record(e))

    def test_fingerprint_changes_with_results(self):
        before = M.fingerprint(self.d); time.sleep(1.1); (self.d / "results.json").write_text("{}")
        self.assertNotEqual(before, M.fingerprint(self.d))


class Helpers(unittest.TestCase):
    def test_flatten(self):
        self.assertEqual(M.flatten({"a": {"b": 1, "c": [1, 2]}, "d": "x"}), {"a.b": 1, "a.c": "[1, 2]", "d": "x"})

    def test_yaml_quotes_ambiguous_strings(self):
        y = M.to_yaml({"a": "yes", "b": "has space", "c": None, "d": True, "e": {}})
        self.assertIn('a: "yes"', y); self.assertIn('b: "has space"', y); self.assertIn("c: null", y); self.assertIn("d: true", y); self.assertIn("e: {}", y)

    def test_outside_record(self):
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "w.pt").write_bytes(b"w"); (Path(t) / "train.json").write_text("{}")
            (Path(t) / "mlflow_record.json").write_text(json.dumps({"name": "E1", "experiment": "x", "params": {"opts": "a"}, "metrics": {"bench": {"overall": 0.5}, "flag": True, "s": "t"},
                                                                    "curves": {"loss": [[1, 2.0]]}, "artifacts": ["train.json", "missing.json"], "checkpoints": ["w.pt"]}))
            r = M.outside_record(Path(t) / "mlflow_record.json")
            self.assertEqual((r["name"], r["experiment"], r["metrics"]), ("E1", "x", {"bench.overall": 0.5}))
            self.assertEqual(([f.name for f in r["files"]], [c.name for c in r["checkpoints"]], r["curves"]), (["train.json"], ["w.pt"], {"loss": [(1, 2.0)]}))

    def test_status_shape(self):
        s = M.status(port=1)
        self.assertEqual(set(s), {"available", "running", "url", "store", "install"}); self.assertFalse(s["running"]); self.assertTrue(s["url"].startswith("http://127.0.0.1:"))


class SystemSamples(unittest.TestCase):
    def test_sampler_writes_rows_and_records_read_them(self):
        try: import psutil  # noqa: F401
        except ImportError: self.skipTest("psutil not installed")
        import sysmon
        with tempfile.TemporaryDirectory() as t:
            d = make_run(t)
            with sysmon.SysMon(d / "system.json", every=0.2): time.sleep(0.7)
            rows = M.run_record(d)["system"]
            self.assertGreaterEqual(len(rows), 2); self.assertIn("cpu_utilization_percentage", rows[0]); self.assertIn("t", rows[0])

    def test_outside_record_extras(self):
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "traces.json").write_text("[]"); (Path(t) / "reader.onnx").write_bytes(b"x")
            (Path(t) / "mlflow_record.json").write_text(json.dumps({"name": "E", "params": {}, "metrics": {}, "system": [{"t": 1, "cpu_utilization_percentage": 5}],
                                                                    "traces": "traces.json", "model": "reader.onnx", "register_as": "m"}))
            r = M.outside_record(Path(t) / "mlflow_record.json")
            self.assertEqual((len(r["system"]), r["traces"].name, r["model"].name, r["register_as"]), (1, "traces.json", "reader.onnx", "m"))


class ProxyGuard(unittest.TestCase):
    """/mlflow/ is proxied by Studio: same Host and same-origin rules as the rest of Studio, without the X-Card-Studio header."""
    def setUp(self):
        import server; self.check = server.mlflow_problem

    def test_allows_studio_page_and_embedded_ui(self):
        self.assertIsNone(self.check("GET", {"Host": "127.0.0.1:8770", "Sec-Fetch-Site": "same-origin"}, 8770))
        self.assertIsNone(self.check("POST", {"Host": "127.0.0.1:8770", "Origin": "http://127.0.0.1:8770", "Content-Length": "10"}, 8770))

    def test_refuses_other_sites(self):
        self.assertEqual(self.check("GET", {"Host": "evil.example:8770"}, 8770)[0], 421)
        self.assertEqual(self.check("GET", {"Host": "127.0.0.1:8770", "Sec-Fetch-Site": "cross-site"}, 8770)[0], 403)
        self.assertEqual(self.check("POST", {"Host": "127.0.0.1:8770", "Origin": "http://evil.example"}, 8770)[0], 403)
        self.assertEqual(self.check("DELETE", {"Host": "127.0.0.1:8770", "Origin": "http://localhost:9999"}, 8770)[0], 403)


if __name__ == "__main__":
    unittest.main()
