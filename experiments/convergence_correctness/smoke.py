"""Generate labeled local inputs; training uses run.py's actual public CLI.

python -B experiments/convergence_correctness/smoke.py /new/external/inputs
"""
import json
from pathlib import Path
import random
import sys

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

import run
from test_run import tiny_model


if __name__ == "__main__":
    root = run.external(sys.argv[1])
    root.mkdir()
    model = tiny_model()
    model.save_pretrained(root / "model")
    vocabulary = {"[UNK]": 0, **{f"word{i}": i + 1 for i in range(126)}}
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]",
                           model_max_length=128).save_pretrained(root / "model")
    rng = random.Random(4073)
    directory = root / "data" / "generated-tiny-text"
    directory.mkdir(parents=True)
    for split in ("train", "validation"):
        rows = [" ".join(f"word{rng.randrange(126)}" for _ in range(40)) for _ in range(32)]
        pq.write_table(pa.table({"text": rows}), directory / f"{split}-00000-of-00001.parquet")
    (root / "FIXTURE.json").write_text(json.dumps(dict(
        label="GENERATED RANDOM TINY HYBRID QWEN3_5 AND TEXT; NOT PRETRAINED OR WIKITEXT",
        model_seed=1701, data_seed=4073, o_proj_shape=list(model.model.layers[-1].self_attn.o_proj.weight.shape),
        layer_types=model.config.layer_types), indent=2) + "\n")
    print(root / "FIXTURE.json")
