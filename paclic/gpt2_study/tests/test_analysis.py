import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from gpt2_study.config import study, miniature
from gpt2_study.dataset import prepare
from gpt2_study.models import tokenizer
from gpt2_study.probes import encode_probe, measure, inputs, overlap, extract
from gpt2_study.similarity import js, entropy, cka, cosine, align, compare
from gpt2_study.training import initialize
from gpt2_study.common import load


class Analysis(unittest.TestCase):
    def test_measures(self):
        x = np.array([[1, 2], [3, 2], [1, 4]])
        self.assertAlmostEqual(cka(x, x), 1.0)
        self.assertIsNone(cka(x[:1], x[:1]))
        self.assertIsNone(cka(x, x * 0))
        self.assertAlmostEqual(cosine(x[0], x[0]), 1.0)
        self.assertIsNone(cosine(x[0], x[0] * 0))
        self.assertAlmostEqual(js([0, 1], [0, 1]), 0)
        self.assertAlmostEqual(js([1, 0], [0, 1]), 1)
        self.assertIsNone(entropy([1]))
        self.assertAlmostEqual(entropy([0.5, 0.5]), 1)
        with self.assertRaises(ValueError):
            align([dict(id="x")], [dict(id="y")])
        self.assertEqual(overlap([(0, 1), (1, 3), (3, 5), (5, 9)], [(2, 5)]), [1, 2])

    def test_hook(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as d:
            root = Path(d)
            c = miniature(study())
            m = prepare(root, c, None, True)
            tok = tokenizer(root, m)
            row = encode_probe(next(inputs(root, tok, "rdf_probe")), tok, True)
            self.assertNotIn(row["query"], row["keys"])
            self.assertTrue(row["tags"] and row["facts"])
            for exp in ("lora_multi", "cpt_multi"):
                model, _ = initialize(root, c, m, exp, "cpu")
                captured = []

                def hook(_, args):
                    captured.append(args[0][0, -1].clone())

                h = model.transformer.ln_f.register_forward_pre_hook(hook)
                hid, _, att = measure(model, row, "cpu", c)
                h.remove()
                self.assertEqual(hid.shape, (2, 16))
                np.testing.assert_array_equal(hid[-1], captured[0].numpy())
                self.assertEqual(att.shape, (2, 2, len(row["keys"])))
            folder = extract(root, c, m, "base", 1, "cpu", "qa_prompt") / "features"
            self_comparison = compare(
                folder, folder, load(folder / "inputs.json"), "qa_prompt"
            )
            np.testing.assert_allclose(self_comparison["curves"]["all"]["cka"], 1)
            np.testing.assert_allclose(self_comparison["heads"]["js"], 0)
