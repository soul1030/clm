from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock
import os
from gpt2_study.config import judge_settings, miniature, study
from gpt2_study import judge as j
from gpt2_study.common import dump, jsonl, sha, EXPS, load
from gpt2_study.generation import directory


def verdict(choice):
    valid = choice != "invalid_question"
    return dict(
        valid=valid,
        overall=choice,
        reason="test",
        **{k: "A" if valid else None for k in j.AXES},
    )


class Judge(unittest.TestCase):
    def test_pair(self):
        a, b = verdict("A"), verdict("B")
        self.assertEqual(j.combine(a, b)["overall"], "A")
        self.assertEqual(j.combine(a, a)["overall"], "inconsistent")
        for k in ("both_bad", "invalid_question"):
            v = j.parse_response(j.encode(verdict(k)))
            self.assertEqual(j.combine(v, v)["overall"], k)
        s = j.summary(
            [
                dict(overall=k)
                for k in (
                    "A",
                    "B",
                    "tie",
                    "inconsistent",
                    "invalid_question",
                    "error",
                    "missing",
                    "both_bad",
                )
            ]
        )
        self.assertEqual(s["win_rate"], 1 / 3)
        self.assertEqual(s["accepted"], 3)
        self.assertIsNone(j.summary([verdict("both_bad")])["win_rate"])

    @patch("time.sleep")
    def test_retry(self, _):
        cfg = judge_settings()
        self.assertIsNotNone(j.request_once(lambda msg: ("bad", {}), [], cfg)["error"])
        cfg.update(input_usd_per_million=1, output_usd_per_million=2)
        self.assertEqual(j.price(cfg, 1000000, 1_000_000), 3)
        with (
            patch.dict(
                os.environ,
                {
                    "JUDGE_API_BASE": "https://example.invalid/v1",
                    "JUDGE_API_KEY": "dummy",
                },
            ),
            patch("requests.Session.post") as post,
        ):
            send = j.api_backend(cfg)
            result = Mock(status_code=200)
            result.json.return_value = {
                "choices": [{"message": {"content": j.encode(verdict("A"))}}]
            }
            post.side_effect = [
                Mock(status_code=429),
                Mock(status_code=500),
                result,
                Mock(status_code=401),
            ]
            self.assertEqual(j.request_once(send, [], cfg)["attempts"], 3)
            with self.assertRaises(j.AuthenticationFailure):
                j.request_once(send, [], cfg)

    def test_local_server(self):
        # 同じ計算機の推論サーバーだけ http とキーなしで接続できる。
        cfg = judge_settings()
        reply = Mock(status_code=200)
        reply.json.return_value = {
            "choices": [{"message": {"content": j.encode(verdict("A"))}}]
        }
        for base, key in (
            ("http://localhost:11434/v1", None),
            ("http://127.0.0.1:8080/v1", "dummy"),
            ("http://[::1]:8000/v1", None),
        ):
            env = {
                "JUDGE_API_BASE": base,
                "HTTP_PROXY": "http://proxy.invalid:3128",
                "ALL_PROXY": "http://proxy.invalid:3128",
                **({"JUDGE_API_KEY": key} if key else {}),
            }
            with (
                patch.dict(os.environ, env, clear=True),
                patch("requests.Session.send", return_value=reply) as send,
            ):
                text, _ = j.api_backend(cfg)([])
                self.assertEqual(j.parse_response(text)["overall"], "A")
                request = send.call_args.args[0]
                self.assertEqual(request.url, base + "/chat/completions")
                self.assertFalse(send.call_args.kwargs["proxies"])
                self.assertFalse(send.call_args.kwargs["allow_redirects"])
                self.assertEqual(
                    request.headers.get("Authorization"),
                    "Bearer " + key if key else None,
                )
        for base, key in (
            ("http://example.com/v1", "dummy"),
            ("http://192.168.0.10:8000/v1", "dummy"),
            ("http://localhost.example.com/v1", "dummy"),
            ("https://example.com/v1", None),
            ("ftp://localhost/v1", None),
        ):
            env = {"JUDGE_API_BASE": base, **({"JUDGE_API_KEY": key} if key else {})}
            with patch.dict(os.environ, env, clear=True):
                with self.assertRaises(ValueError, msg=base):
                    j.api_backend(cfg)

    def test_local_server_without_ambient_credentials(self):
        with (
            patch.dict(
                os.environ, {"JUDGE_API_BASE": "http://localhost:11434/v1"}, clear=True
            ),
            patch("requests.sessions.get_netrc_auth") as auth,
            patch("requests.Session.send") as send,
        ):
            send.return_value.status_code = 401
            with self.assertRaises(j.AuthenticationFailure):
                j.api_backend(judge_settings())([])
            auth.assert_not_called()

    def test_cache(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            c = miniature(study())
            m = dict(
                pilot=True,
                base={},
                files={"questions.jsonl": "fixture", "shots.json": "x"},
            )
            qs = [
                dict(
                    question_id=str(i),
                    domain="in",
                    subject="test",
                    question=f"q{i}",
                    reference="y",
                )
                for i in range(576)
            ]
            jsonl(root / "data/questions.jsonl", qs)
            for e in EXPS[1:]:
                folder = directory(root, c, m, e, 1)
                path = folder / "predictions.jsonl"
                jsonl(
                    path,
                    [
                        dict(
                            question_id=q["question_id"],
                            mode="direct",
                            finish="limit",
                            text=e,
                        )
                        for q in qs
                    ],
                )
                dump(
                    folder / "generation.json",
                    dict(model_key=folder.name, sha256=sha(path)),
                )
            args = (root, c, m, 1, judge_settings(), "cpu")
            with patch.object(j, "api_backend", side_effect=AssertionError):
                self.assertEqual(j.judge(*args)["remaining"], 4608)
            jsonl(root / "data/questions.jsonl", qs[:1])
            for e in EXPS[1:]:
                folder = directory(root, c, m, e, 1)
                path = folder / "predictions.jsonl"
                jsonl(
                    path, [dict(question_id="0", mode="direct", finish="limit", text=e)]
                )
                dump(
                    folder / "generation.json",
                    dict(model_key=folder.name, sha256=sha(path)),
                )
            dest = j.judge(*args, dry_run=False)
            self.assertEqual(load(dest / "usage.json")["unique"], 8)
            with patch.object(j, "mock_backend", side_effect=AssertionError):
                self.assertEqual(j.judge(*args)["remaining"], 0)
                j.judge(*args, dry_run=False)
