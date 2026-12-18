from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
import torch
from gpt2_study import config, dataset, run, reporting, judge, models
from gpt2_study.common import EXPS, load, jsonl


class ReportTests(unittest.TestCase):
    def test_contrasts(self):
        samples = {k: {"q": {"v": v}} for k, v in zip(EXPS, [0, 1, 3, 4, 9])}
        scores = reporting.contrast(
            samples, ["q", "missing"], reporting.CONTRASTS["interaction"], "v"
        )
        self.assertEqual(scores, [3])
        self.assertEqual(reporting.estimate(scores, 42), (3, None, None))
        self.assertEqual(reporting.estimate([2] * 4, 42), (2, 2, 2))

    def test_partial(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            c = config.miniature(config.study())
            m = dataset.prepare(root, c, None, True)
            folder = reporting.report(root, c, m, 2, config.judge_settings())
            report = load(folder / "report.json")
            self.assertFalse(
                report["qa_complete"]
                or report["judge_complete"]
                or report["ppl_complete"]
            )
            self.assertEqual(report["models"]["base"]["missing"], 8)
            self.assertIn(
                "未測定", (folder / "scores.csv").read_text(encoding="utf-8-sig")
            )

    def test_calibration(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "dev.jsonl"
            row = dict(
                question_id="x",
                public=True,
                domain="dev",
                subject="geo",
                pair=list(EXPS[1:3]),
                question="Capital?",
                reference="X",
                A="X",
                B="X",
                human="tie",
            )
            jsonl(p, [row])
            args = ["judge", "--all", "--root", d, "--dev-pairs", str(p)]
            with patch("socket.socket.connect", side_effect=AssertionError("network")):
                run.main(args + ["--dry-run"])
                self.assertFalse((Path(d) / "judge").exists())
                run.main(args + ["--execute"])
            info = load(
                next((Path(d) / "judge").glob("development_*/calibration.json"))
            )
            self.assertEqual(info["human_agreement"], 1)
            jsonl(p, [dict(row, public=False)])
            with self.assertRaises(ValueError):
                judge.development(p, config.judge_settings())

    def test_local_judge(self):
        with TemporaryDirectory() as d:
            tok, m = models.fixture()
            tok.chat_template = (
                "{% for message in messages %}{{ message['content'] }}{% endfor %}"
            )
            tok.save_pretrained(d)
            m.save_pretrained(d)
            j = config.judge_settings()
            j.update(
                backend="local", model_id=d, revision="fixture", max_output_tokens=1
            )
            with patch("socket.socket.connect", side_effect=AssertionError("network")):
                send = judge.local_backend(j, "cpu")
                text, usage = send([dict(role="user", content="test")])
                self.assertIsInstance(text, str)
                self.assertEqual(usage["completion_tokens"], 1)

    def test_gpt2_small_layout_without_weights(self):
        from transformers import GPT2Config, GPT2LMHeadModel
        from peft import get_peft_model, LoraConfig

        with torch.device("meta"):
            m = GPT2LMHeadModel(GPT2Config())
            adapter = config.study()["lora"]
            model = get_peft_model(
                m,
                LoraConfig(
                    r=adapter["r"],
                    target_modules=adapter["target_modules"],
                    task_type="CAUSAL_LM",
                    fan_in_fan_out=True,
                ),
            )
        self.assertEqual(
            sum(p.numel() for p in model.parameters() if p.requires_grad), 442368
        )
        self.assertEqual(sum(hasattr(layer, "lora_A") for layer in model.modules()), 24)
        self.assertFalse(
            any(
                "mlp" in name for name, p in model.named_parameters() if p.requires_grad
            )
        )
