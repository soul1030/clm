from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import plan
from plan import build, choose
from data import formats, dump, web, wiki_rows
from train import fetch, web_count, keep_loss, train
from evaluate import repeat
from model import LanguageModel


class Conditions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.all = choose(build(Path("unused")), "full")
        cls.core = choose(cls.all, "core")

    def test_grid(self):
        self.assertEqual(len(self.all[2:]), 32)
        self.assertEqual([c.CORPUS for c in self.core[2:]], ["A2", "B2"])
        self.assertEqual(len(choose(self.all, "n1")), 10)
        self.assertEqual(len(choose(self.all, "reverse")), 6)
        for c in self.all[2:]:
            self.assertEqual(c.BASE_EXP_NAME, self.all[1].EXPERIMENT_NAME)
            self.assertEqual(c.N, c.WIKITEXT_MIX_MULTIPLIER)
            self.assertEqual(c.N, int(c.EXPERIMENT_NAME.split("^")[1]))
            self.assertEqual(c.active_lr, 2e-5)
            self.assertEqual(c.device_batch_size * c.accumulation_steps, 64)
            self.assertEqual(
                c.USE_SLM, not c.EXPERIMENT_NAME.startswith("exp_G_finetune_F")
            )

    def test_mixing(self):
        for c in self.all[2:]:
            T = c.active_eff_batch * c.MAX_STEPS
            self.assertLessEqual(abs(web_count(T, c.N) - T / (1 + c.N)), 0.5)
            fake = [np.zeros(1981), np.ones(2345)]
            b, n = fetch(fake, c, 0)
            self.assertEqual(int(b[:, 1:].sum()), (64 - n) * 1024)
            self.assertTrue(torch.equal(b, fetch(fake, c, 0)[0]))
            if c.N == 1:
                self.assertEqual(n, 32)
            if c.N == 0:
                self.assertEqual(n, 64)

    def test_changed_values(self):
        def build_with(*variants):
            s = dict(plan.settings(), variants=list(variants))
            with mock.patch.object(plan, "settings", lambda: s):
                return build(Path("unused"))

        mix = {
            "from": "exp_G_finetune_B2_Inclusive^1",
            "name": "B2_n2",
            "set": {"N": 2},
        }
        seed = {
            "from": "exp_G_finetune_A2_Inclusive^1",
            "name": "A2_seed43",
            "set": {"SEED": 43, "FINETUNE_LR": 3e-5, "SLM_KEEP_RATIO": 0.5},
        }
        runs = build_with(mix, seed)
        self.assertEqual(
            [vars(c) for c in choose(runs, "full")], [vars(c) for c in self.all]
        )
        a, b = choose(runs, "variants")[2:]
        self.assertEqual((a.CORPUS, a.N, a.WIKITEXT_MIX_MULTIPLIER), ("B2", 2, 2))
        self.assertEqual((a.active_lr, a.SEED), (2e-5, 42))
        self.assertEqual((b.CORPUS, b.N, b.active_lr), ("A2", 1, 3e-5))
        self.assertEqual((b.SLM_KEEP_RATIO, b.SEED, runs[1].SEED), (0.5, 43, 42))
        self.assertEqual(choose(runs, "B2_n2")[2:], [a])
        for bad in (
            dict(mix, **{"from": "unknown"}),
            dict(mix, name="a/b"),
            dict(mix, name=self.core[2].EXPERIMENT_NAME),
            dict(mix, set={"D_MODEL": 64}),
            dict(mix, set={"N": 0.5}),
        ):
            with self.subTest(bad), self.assertRaises(ValueError):
                build_with(bad)
        with self.assertRaises(ValueError):
            choose(self.all, "variants")

    def test_web_is_shuffled_in_one_order(self):
        rows = [
            {
                "category": "City",
                "modified_triple_sets": {"mtriple_set": [[f"S{i} | p | O{i}"]]},
                "lex": {"text": [f"S{i} one.", f"S{i} two."]},
            }
            for i in range(50)
        ]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "web.parquet"
            pq.write_table(pa.Table.from_pylist(rows), path)
            lines = web(path)[0]
            self.assertEqual(lines, web(path)[0])
        order = {
            key: [int(re.search(r"S(\d+)", x)[1]) for x in texts]
            for key, texts in lines.items()
        }
        self.assertNotEqual(order["A1"], list(range(50)))
        self.assertEqual(sorted(order["A1"]), list(range(50)))
        for key in ("A2", "B", "B2"):
            self.assertEqual(order[key], order["A1"])

    def test_wiki_text_is_cleaned(self):
        rows = ["", " = Title = \n", " a turn @-@ based game , 1 @,@ 990 units . \n"]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "wiki.parquet"
            pq.write_table(pa.table({"text": rows}), path)
            self.assertEqual(
                list(wiki_rows([path])), ["Title", "a turn-based game, 1,990 units."]
            )
            self.assertEqual(list(wiki_rows([path], 1)), ["Title"])

    def test_wrong_batch(self):
        with self.assertRaises(ValueError):
            build(Path("unused"), micro=3)

    def test_slm_selects_excess(self):
        x = torch.arange(10, dtype=torch.float, requires_grad=True)
        y = torch.tensor([0, 0, 0, 0, 0, 0, 0, 100, 100, 100], dtype=torch.float)
        a = keep_loss(x, y, 0.7)
        self.assertEqual(a.item(), 3.0)
        a.backward()
        self.assertEqual((x.grad != 0).sum().item(), 7)
        self.assertEqual(keep_loss(x, None, 0.7).item(), 4.5)

    def test_formats(self):
        d = formats(
            ["Paris | country | France"],
            ["Paris is in France.", "In France lies Paris."],
        )
        self.assertEqual(d["B2"].split("<text> ")[1].split(" </text>")[0], d["A2"])
        self.assertEqual(d["B"].split("<text> ")[1].split(" </text>")[0], d["A1"])
        self.assertEqual(repeat([]), 0)
        self.assertAlmostEqual(repeat("ababa"), 0.5)

    def test_cache_matches_full(self):
        c = build(Path("unused"), True)[1]
        m = LanguageModel(c, 8000).eval()
        x = torch.tensor([[10, 11, 12, 13, 14]])
        with torch.no_grad():
            _, past = m(x[:, :-1], use_cache=True)
            a = m(x[:, -1:], past_kv_caches=past, use_cache=True)[0][:, -1]
            b = m(x)[0][:, -1]
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)

    def test_resume_and_base_identity(self):
        from unittest.mock import patch
        from contextlib import redirect_stdout
        import io

        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            root = Path(d)
            (root / "data").mkdir()
            dump(root / "data/manifest.json", {"test": True})
            for name in [
                "wiki2-train",
                "wiki2-validation",
                "wiki103-train",
                "wiki103-validation",
                "A2-train",
                "A2-dev",
                "B2-train",
                "B2-dev",
            ]:
                np.arange(1000, dtype="<u2").tofile(root / "data" / (name + ".bin"))
            runs = choose(build(root, True), "core")
            device = torch.device("cpu")
            import train as mod

            original = mod.fetch

            def stop(arr, c, step):
                if step == 1:
                    raise InterruptedError
                return original(arr, c, step)

            with patch("train.fetch", stop), self.assertRaises(InterruptedError):
                train(root, runs, device, 0)
            train(root, runs, device, 0)
            base = mod.sha(mod.model_file(runs[1]))
            for c in runs[2:]:
                import json

                info = json.loads((Path(c.save_dir) / "run.json").read_text())
                self.assertEqual(info["parents"][runs[1].EXPERIMENT_NAME], base)
            state = torch.load(mod.model_file(runs[0]), weights_only=True)[
                "model_state"
            ]
            again = build(root / "again", True)
            mod.train_one(
                root, again[0], again, device, mod.sha(root / "data/manifest.json"), 0
            )
            other = torch.load(mod.model_file(again[0]), weights_only=True)[
                "model_state"
            ]
            for k in state:
                self.assertTrue(torch.equal(state[k], other[k]))


if __name__ == "__main__":
    unittest.main()
