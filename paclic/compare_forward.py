"""Compare full-size CPU forwards with a trusted original model, without training."""

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

import data
import plan
import train


@torch.inference_mode()
def forward(model_cls, config, x):
    train.initialize(config.SEED)
    model = model_cls(config, 8000).eval()
    model.resize_token_embeddings(config.VOCAB_SIZE)
    return model(x)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("runs/paper/data"))
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    folder = args.data.resolve()
    data.verify(folder, False)
    runs = plan.choose(plan.build(folder.parent), "core")
    original = args.original.resolve()
    sys.path.insert(0, str(original))
    for name in ["model", "layers", "config"]:
        sys.modules.pop(name, None)
    import model

    if Path(model.__file__).resolve() != original / "model.py":
        raise ValueError("Expected original model.py")
    torch.set_num_threads(2)
    results = {}
    for c in runs[2:]:
        ids = np.fromfile(
            folder / f"{c.CORPUS}-train.bin", dtype="<u2", count=c.TRAIN_LENGTH
        )
        if len(ids) != 1024 or c.N_LAYERS != 12 or c.D_MODEL != 768:
            raise ValueError("Expected full-size paper setting")
        x = torch.from_numpy(ids.astype(np.int64))[None, :]
        expected = forward(model.LanguageModel, c, x)
        actual = forward(train.LanguageModel, c, x)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        results[c.CORPUS] = dict(
            seed=c.SEED,
            input_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
            logits_shape=list(actual.shape),
            max_logit_diff=float((actual - expected).abs().max()),
        )
        print(c.CORPUS, results[c.CORPUS], flush=True)
    data.dump(args.report, results)


if __name__ == "__main__":
    main()
