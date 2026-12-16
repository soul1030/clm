import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest import mock
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import sentencepiece as spm
import torch
import plan
from plan import build, choose
from data import (
    RDF_SYMBOLS,
    add_symbols,
    dump,
    encode,
    formats,
    web,
    wiki_rows,
    wiki_documents,
    paper_formats,
)
from train import fetch, web_count, selection_mask, train
from evaluate import evaluate, generate, repeat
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
            rdf = c.CORPUS in ("B", "B2")
            self.assertEqual(c.VOCAB_SIZE, 8006 if rdf else 8000)
            self.assertEqual(
                Path(c.UNIGRAM_MODEL_PATH).name, "rdf.model" if rdf else "shared.model"
            )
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

    def test_variant_values(self):
        def with_change(name="trial", **change):
            v = {"from": "exp_G_finetune_A2_Inclusive^1", "name": name, "set": change}
            settings = dict(plan.settings(), variants=[v])
            with mock.patch.object(plan, "settings", return_value=settings):
                return build(Path("unused"))

        runs = with_change(WEIGHT_DECAY=0.05)
        self.assertEqual(runs[-1].WEIGHT_DECAY, 0.05)
        self.assertEqual(runs[2].WEIGHT_DECAY, 0.01)
        for change in (
            dict(N=True),
            dict(USE_SLM="false"),
            dict(SLM_KEEP_RATIO=0),
            dict(SLM_KEEP_RATIO=1.1),
            dict(MAX_STEPS=0),
            dict(DROPOUT=-0.01),
            dict(WEIGHT_DECAY=-1),
            dict(SEED=-1),
            dict(WARMUP_STEPS=1.5),
            dict(FINETUNE_LR=0),
            dict(name="core", N=1),
            dict(name="..", N=1),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                with_change(**change)

    def test_paper_mode(self):
        runs = build(Path("unused"), mode="paper")
        self.assertTrue(
            all(c.VOCAB_SIZE == 8000 and not c.ADD_SPECIAL_TOKENS for c in runs)
        )
        self.assertEqual(
            [
                (c.N, c.active_lr, c.active_eff_batch, c.MAX_STEPS, c.USE_SLM)
                for c in runs
            ],
            [
                (c.N, c.active_lr, c.active_eff_batch, c.MAX_STEPS, c.USE_SLM)
                for c in self.all
            ],
        )
        paper = paper_formats([["A_B", "location", "City"]], ["first", "second"])
        self.assertEqual(paper["A2"], ["first second"])
        self.assertEqual(
            paper["B2"],
            ["<triples> A B | location | City </triples> <text> first second </text>"],
        )

    def test_web_is_shuffled_and_split(self):
        rows = [
            {
                "category": category,
                "modified_triple_sets": {"mtriple_set": [[f"S{i} | p | O{i}"]]},
                "lex": {"text": [f"S{i} one.", "", f"S{i} two."]},
            }
            for i in range(50)
            for category in ("City", "Food")
        ]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "web.parquet"
            pq.write_table(pa.Table.from_pylist(rows), path)
            splits = web(path)
            self.assertEqual(splits, web(path))
        order = {k: [int(t[0][0][1:]) for t, _ in v] for k, v in splits.items()}
        # random.seed(42); random.shuffle(entries); first 80 %, next 10 %
        expected = list(range(50))
        random.Random(42).shuffle(expected)
        self.assertEqual(
            order,
            {"train": expected[:40], "dev": expected[40:45], "test": expected[45:]},
        )
        i = order["train"][0]
        self.assertEqual(
            splits["train"][0],
            ([[f"S{i}", "p", f"O{i}"]], [f"S{i} one.", f"S{i} two."]),
        )

    def test_wiki_text_is_cleaned(self):
        rows = ["", " = Title = \n", " a turn @-@ based game , 1 @,@ 990 units . \n"]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "wiki.parquet"
            pq.write_table(pa.table({"text": rows}), path)
            self.assertEqual(
                list(wiki_rows([path])), ["Title", "a turn-based game, 1,990 units."]
            )
            self.assertEqual(list(wiki_rows([path], 1)), ["Title"])

    def test_shard_boundaries(self):
        rows = [" A <ref> ", "", " x </ref> B ", " ", " C ", " D "]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.parquet"
            pq.write_table(pa.table({"text": rows}), path)
            with mock.patch("data.WIKI_ROWS_PER_SHARD", 5):
                self.assertEqual(list(wiki_documents([path])), ["A B", "C", "D"])

    def test_wrong_batch(self):
        with self.assertRaises(ValueError):
            build(Path("unused"), micro=3)

    def test_slm_selects_excess(self):
        x = torch.arange(10, dtype=torch.float, requires_grad=True)
        y = torch.tensor([0, 0, 0, 0, 0, 0, 0, 100, 100, 100], dtype=torch.float)
        a = x[selection_mask(x, y, 0.7)].mean()
        self.assertEqual(a.item(), 3.0)
        a.backward()
        self.assertEqual((x.grad != 0).sum().item(), 7)
        self.assertTrue(selection_mask(x, y, 1.0).all())

    def test_formats(self):
        # Expected strings were produced by the original prepare_finetune_data.py.
        d = formats(
            [
                ["11_Diagonal_Street", "buildingStartDate", '"1978"'],
                ["Agra Airport", "cityServed", "Agra,  Uttar Pradesh"],
            ],
            ["First text.", "Second text."],
        )
        graph = (
            "<rdf>:11_Diagonal_Street :buildingStartDate :1978 . "
            ":Agra_Airport :city :Agra,_Uttar_Pradesh .</rdf>"
        )
        self.assertEqual(d["A1"], ["First text."])
        self.assertEqual(d["A2"], ["First text.", "Second text."])
        self.assertEqual(d["B"], [graph + " First text."])
        self.assertEqual(d["B2"], [graph + " First text.", graph + " Second text."])
        self.assertEqual(repeat([]), 0)
        self.assertAlmostEqual(repeat("ababa"), 0.5)

    def test_tokenizer_and_streams(self):
        text = ["the runway of an airport", "a city in the north"] * 20
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            with (d / "plain.model").open("wb") as w:
                spm.SentencePieceTrainer.train(
                    sentence_iterator=iter(text),
                    model_writer=w,
                    vocab_size=40,
                    hard_vocab_limit=False,
                    pad_id=0,
                    unk_id=1,
                    bos_id=2,
                    eos_id=3,
                    minloglevel=2,
                )
            add_symbols(d / "plain.model", d / "rdf.model")
            plain, rdf = (
                spm.SentencePieceProcessor(model_file=str(d / f))
                for f in ("plain.model", "rdf.model")
            )
            n = len(plain)
            self.assertEqual(
                [rdf.piece_to_id(x) for x in RDF_SYMBOLS], list(range(n, n + 6))
            )
            self.assertEqual(plain.encode(text[0]), rdf.encode(text[0]))
            self.assertIn(rdf.piece_to_id("<rdf>"), rdf.encode("<rdf>the city</rdf>"))
            records = encode(plain, text, d / "a.bin")
            joined = encode(plain, [" ".join(text)], d / "b.bin", batch_size=1)
            a, b = (np.fromfile(d / f, dtype="<u2") for f in ("a.bin", "b.bin"))
            self.assertEqual(((a == 3).sum(), (b == 3).sum(), b[-1]), (40, 1, 3))
            self.assertTrue(np.array_equal(a[a != 3], b[b != 3]))
            self.assertEqual((records, joined), ((len(a), 0), (len(b), 0)))

    def test_added_symbols_keep_base(self):
        c = build(Path("unused"), True)[1]
        m = LanguageModel(c, 8000).eval()
        x = torch.tensor([[10, 11, 12]])
        with torch.no_grad():
            before = m(x)[0]
            mean = m.embedding.embedding.weight.mean(0)
            m.resize_token_embeddings(8006)
            after = m(x)[0]
        self.assertEqual(after.shape[-1], 8006)
        self.assertTrue(torch.equal(before, after[..., :8000]))
        for row in m.embedding.embedding.weight[8000:]:
            torch.testing.assert_close(row, mean)

    def test_generation_modes(self):
        model = mock.Mock()
        model.config.SEQ_LEN = 32
        model.layers = [mock.Mock()]
        model.generate.return_value = torch.tensor([[12, 13, 7, 3]])
        sp = mock.Mock()
        sp.encode.return_value = [12, 13]
        sp.eos_id.return_value = 3
        sp.decode.return_value = "word"
        for mode, eos, finish, tokens in [
            ("original", None, "limit", [7, 3]),
            ("causal", 3, "eos", [7]),
        ]:
            cfg = dict(plan.settings()["evaluation"], generation=mode)
            cfg["direct"]["max_new_tokens"] = 2
            answer = generate(model, sp, "cpu", "prompt", "direct", cfg)
            self.assertEqual(model.generate.call_args.kwargs["eos_token_id"], eos)
            self.assertEqual(model.layers[0].attention.original_prefill, eos is None)
            self.assertEqual(answer["finish"], finish)
            self.assertEqual(answer["token_ids"], tokens)
            self.assertEqual(answer["length_tokens"], len(tokens))

    def test_no_penalty_has_its_own_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            (root / "data/questions.jsonl").write_text("")
            (root / "data/manifest.json").write_text("{}")
            # Only the reference, which is never scored, so no weights are needed.
            for penalty in (True, False):
                evaluate(
                    root, self.all[:1], "cpu", "core", skip_bert=True, penalty=penalty
                )
            used = {}
            for path in (root / "evaluation").rglob("scores.json"):
                cfg = json.loads(path.read_text())["protocol"]
                used[path.parent.relative_to(root / "evaluation").as_posix()] = (
                    cfg["presence_penalty"],
                    cfg["frequency_penalty"],
                )
        self.assertEqual(
            used,
            {
                "causal/full-no-bert/core": (0.6, 0.4),
                "causal-no-penalty/full-no-bert/core": (0.0, 0.0),
            },
        )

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
