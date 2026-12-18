import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from gpt2_study import config, dataset, generation, scoring, perplexity
from gpt2_study.common import load, lines, sha, MODES


class Evaluation(unittest.TestCase):
    def test_development_without_test_inputs(self):
        from gpt2_study.development import inspect_dev

        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            c = config.miniature(config.study())
            m = dataset.prepare(root, c, None, True)
            for name in ("questions.jsonl", "wiki.json"):
                (root / "data" / name).unlink()
            info = inspect_dev(root, c, m, "base", None, "cpu")
            self.assertTrue(info["webnlg_dev_multi_nll"] > 0)
            self.assertEqual(info["entries"], 4)
            self.assertFalse((root / "evaluation").exists())
            path = next((root / "development").rglob("predictions.jsonl"))
            self.assertEqual(len(lines(path)), 16)

    def test_metrics(self):
        self.assertAlmostEqual(scoring.repeat([1, 2, 1, 2]), 1 / 3)
        self.assertEqual(scoring.direct_qa(0.8, 3), 0.8)
        self.assertAlmostEqual(scoring.direct_qa(0.8, 5), 0.723870, places=6)
        r = dict(token_ids=[], text=" ", finish="eos")
        self.assertEqual(
            scoring.values("direct", r, 1, 1, config.study()["evaluation"])[
                "direct_qa"
            ],
            0.0,
        )
        self.assertEqual(
            scoring.values("raw", dict(r, text="X"), 0.2, -2, {})[
                "raw_bert_f1_rescaled"
            ],
            -2,
        )

    def test_ppl(self):
        result = perplexity.compute(
            [1] * 23, 7, 3, lambda xs: torch.zeros(1, len(xs), 4)
        )
        self.assertAlmostEqual(result["ppl"], 4, places=5)
        self.assertEqual(result["targets"], 22)
        self.assertEqual(
            [i for _, b, a in perplexity.windows(23, 7, 3) for i in range(a, b)],
            list(range(1, 23)),
        )

    def test_full_index(self):
        qs = [dict(question_id=i) for i in range(576)]
        rows = [dict(q, mode=m, finish="limit") for q in qs for m in MODES]
        self.assertEqual(len(generation.index_records(rows, qs)[0]) * 5, 5760)
        self.assertTrue(generation.index_records(rows[:-1], qs)[1])
        with self.assertRaises(ValueError):
            generation.index_records(rows + rows[:1], qs)

    def test_reuse(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            c = config.miniature(config.study())
            m = dataset.prepare(root, c, None, True)
            args = (root, c, m, "base", None, "cpu")
            dest = generation.generate(*args)
            path = dest / "predictions.jsonl"
            old = sha(path)
            with patch("gpt2_study.training.load_model", side_effect=AssertionError):
                generation.generate(*args)
                a = scoring.score(*args)
                c["evaluation"]["gamma"] = 0.1
                b = scoring.score(*args)
                self.assertNotEqual(a, b)
                self.assertEqual(sha(path), old)
            self.assertTrue(load(b / "metrics.json")["complete"])
            self.assertEqual([43, 42], [r["seed"] for r in lines(path)[:2]])
            c["generation"]["raw"]["temperature"] = 0.7
            self.assertNotEqual(dest, generation.directory(*args[:-1]))
            self.assertIsNone(
                scoring.summarize([dict(domain="in", subject="x")])["all"]["means"][
                    "direct_qa"
                ]
            )
