import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from gpt2_study import config, dataset, models, run
from gpt2_study.common import EXPS


class DataTests(unittest.TestCase):
    def test_legacy_root(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            target = root / "paper/data/manifest.json"
            target.parent.mkdir(parents=True)
            target.write_text("legacy")
            for path in (root, root / "paper"):
                with self.assertRaisesRegex(ValueError, "旧実験"):
                    run.main(["prepare", "--offline", "--root", str(path)])
                self.assertFalse((path / "history").exists())
            self.assertEqual(target.read_text(), "legacy")

    def test_config(self):
        self.assertEqual(len(EXPS), 5)
        with TemporaryDirectory() as d:
            p = Path(d) / "x.yaml"
            for s in (
                "training: {wrong: true}",
                "data: {slm: true}",
                "training: {micro_batch: 1}",
                "generation: {frequency_penalty: 0.5}",
                "evaluation: {ppl_stride: 1024}",
            ):
                p.write_text(s)
                with self.assertRaises(ValueError):
                    config.study(p)

    def test_pair(self):
        tok, _ = models.fixture()
        n = len(tok)
        pair = dataset.formats(
            [['"New_York"', "in", "USA"], ["A", "B", "C"]], ["a", "b"]
        )
        self.assertEqual(
            pair,
            {
                "multi": "a b",
                "rdf_multi": "<triples> New York | in | USA ; A | B | C </triples> <text> a b </text>",
            },
        )
        db, _ = dataset.synthetic()
        db["web-train"][0]["modified_triple_sets"]["mtriple_set"] = [
            ["x" * 1020 + "|in|y"]
        ]
        rows, a = dataset.web_rows(db, config.study(), tok)
        self.assertEqual(len(tok), n)
        self.assertEqual(a["train"]["oversize"]["ids"], ["train-0"])
        self.assertEqual(a["dev"]["overlap"]["ids"], ["dev-0"])
        self.assertFalse(
            {r["graph_id"] for r in rows["train"]}
            & {r["graph_id"] for r in rows["dev"]}
        )
        for r in rows["train"]:
            self.assertIn(
                "<text> " + r["text"]["multi"] + " </text>", r["text"]["rdf_multi"]
            )
            self.assertTrue(
                all(ids[-1] == tok.eos_token_id for ids in r["ids"].values())
            )

    def test_labels(self):
        _, mask, y = dataset.pad([[5, 0, 8], [0, 8]], 8, "cpu")
        self.assertEqual(mask.tolist(), [[1, 1, 1], [1, 1, 0]])
        self.assertEqual(y.tolist(), [[5, 0, 8], [0, 8, -100]])

    def test_base(self):
        c = config.miniature(config.study())
        with TemporaryDirectory() as d:
            p = Path(d)
            m = dataset.prepare(p, c, None, True)
            base = models.base_model(p, m)
            self.assertEqual(base.config.n_layer, 2)
            (p / "data/train.jsonl").write_text("changed")
            with self.assertRaises(ValueError):
                dataset.verify(p, c, True)
