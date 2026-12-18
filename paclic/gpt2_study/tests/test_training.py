import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from gpt2_study import training as tr
from gpt2_study.common import EXPS, model_dir, lines, locked
from gpt2_study.dataset import prepare
from gpt2_study.config import miniature, study
from gpt2_study.models import base_model


def logits(m):
    with torch.inference_mode():
        return m.eval()(torch.tensor([[2, 3, 0, 256]])).logits


class Training(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.c = miniature(study())
        self.meta = prepare(self.root, self.c, None, True)
        self.base = base_model(self.root, self.meta)

    def test_accumulation(self):
        ids = [[0, 2, 256], [3, 4, 0, 5, 256], [5, 256]]

        def grad(micro):
            self.base.zero_grad()
            tr.accumulate(self.base.eval(), ids, 256, "cpu", micro)
            return self.base.transformer.wte.weight.grad.clone()

        torch.testing.assert_close(grad(1), grad(3), atol=1e-6, rtol=1e-5)

    def test_four_starts_and_reload(self):
        import unittest.mock as mock

        baseline = logits(self.base)
        original = tr.store_checkpoint
        snapshots = {}

        def capture(m, folder, name, *args):
            snapshots[name] = logits(m)
            return original(m, folder, name, *args)

        for exp in EXPS[1:]:
            m, stats = tr.initialize(self.root, self.c, self.meta, exp, "cpu")
            self.assertTrue(torch.equal(logits(m), baseline))
            lora = exp.startswith("lora")
            if lora:
                self.assertEqual(stats["trainable"], 2 * 8 * 16 * 6)
            else:
                self.assertTrue(all(p.requires_grad for p in m.parameters()))
            with mock.patch.object(tr, "store_checkpoint", capture):
                tr.train(self.root, self.c, self.meta, exp, "cpu")
            after = tr.load_model(self.root, self.c, self.meta, exp, 2, "cpu")
            self.assertTrue(torch.equal(logits(after), snapshots["epoch_2"]))
            self.assertFalse(torch.equal(logits(after), baseline))
            if lora:
                changed = []
                for (k, x), (name, y) in zip(
                    m.named_parameters(), after.named_parameters()
                ):
                    self.assertEqual(k, name)
                    if not torch.equal(x, y):
                        changed.append(k)
                self.assertTrue(changed and all("lora_" in k for k in changed))
        self.assertTrue(torch.equal(logits(base_model(self.root, self.meta)), baseline))

    def test_resume_rejects_duplicate_updates(self):
        args = (self.root, self.c, self.meta, EXPS[1], "cpu")
        tr.train(*args, stop_at=2)
        path = model_dir(self.root, self.c, EXPS[1]) / "resume.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        state["updates"][-1]["step"] = 1
        torch.save(state, path)
        with self.assertRaisesRegex(ValueError, "更新番号"):
            tr.train(*args, resume=True)

    def test_resume_and_integrity(self):
        for exp in (EXPS[1], EXPS[4]):
            self.c["training"]["snapshot_every_updates"] = 2
            other = self.root / "other"
            met = prepare(other, self.c, None, True)
            tr.train(other, self.c, met, exp, "cpu")
            args = (self.root, self.c, self.meta, exp, "cpu")
            path = model_dir(self.root, self.c, exp)
            with locked(path), self.assertRaises(RuntimeError):
                tr.train(*args)
            tr.train(*args, stop_at=3)
            self.c["training"]["lr_full"] = 0.003
            with self.assertRaisesRegex(ValueError, "lr_full"):
                tr.train(*args, resume=True)
            self.c["training"]["lr_full"] = 0.00002
            done = tr.train(*args, resume=True)
            self.assertEqual(tr.train(*args), done)
            self.assertTrue((path / "checkpoints/step_2/index.json").exists())
            a = tr.load_model(self.root, self.c, self.meta, exp, 2, "cpu")
            b = tr.load_model(other, self.c, met, exp, 2, "cpu")
            self.assertTrue(torch.equal(logits(a), logits(b)))

            def history(root):
                return [
                    {k: v for k, v in u.items() if k != "seconds"}
                    for u in lines(model_dir(root, self.c, exp) / "updates.jsonl")
                ]

            self.assertEqual(history(self.root), history(other))
