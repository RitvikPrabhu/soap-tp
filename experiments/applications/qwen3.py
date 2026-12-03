"""Provision official Qwen3 snapshots, verify offline, or run a bounded GPU forward."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
from datetime import datetime, timezone


def verify(path, source):
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig

    manifest = json.loads((path / "provision.json").read_text())
    assert manifest["source"] == source, "Snapshot revision differs from models.json"
    for name, entry in manifest["files"].items():
        file = path / name
        assert file.stat().st_size == entry["size"], f"Wrong size: {file}"
        digest = hashlib.new("sha256" if entry["lfs"] else "sha1")
        if not entry["lfs"]:
            digest.update(f"blob {entry['size']}\0".encode())
        with file.open("rb") as stream:
            while chunk := stream.read(8 * 1024 * 1024):
                digest.update(chunk)
        assert digest.hexdigest() == entry["hash"], f"Hash mismatch: {file}"

    config = AutoConfig.from_pretrained(path, local_files_only=True)
    assert config.model_type == "qwen3"
    assert config.architectures == ["Qwen3ForCausalLM"]
    GenerationConfig.from_pretrained(path, local_files_only=True)

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Hello, Qwen!"}],
        add_generation_prompt=True, enable_thinking=False,
    )
    assert ids and max(ids) < config.vocab_size
    assert "Hello, Qwen!" in tokenizer.decode(ids)

    keys = {}
    elements = 0
    for file in sorted(path.glob("*.safetensors")):
        with safe_open(file, framework="pt", device="cpu") as weights:
            for key in weights.keys():
                assert key not in keys, f"Duplicate weight: {key}"
                keys[key] = file.name
                elements += math.prod(weights.get_slice(key).get_shape())
    assert keys, "No weights"
    index = path / "model.safetensors.index.json"
    if index.exists():
        assert keys == json.loads(index.read_text())["weight_map"]

    result = dict(source=source, tensors=len(keys), stored_elements=elements,
                  tokenizer_tokens=len(ids), verified_at=datetime.now(timezone.utc).isoformat())
    print(json.dumps(result), flush=True)
    return result


def provision(path, source):
    from huggingface_hub import HfApi, snapshot_download

    info = HfApi().model_info(source["repo_id"], revision=source["revision"], files_metadata=True)
    assert info.id == source["repo_id"] and info.sha == source["revision"]

    files = {}
    for file in info.siblings:
        name = file.rfilename
        if "/" not in name and (name.endswith((".json", ".safetensors", ".txt", ".md")) or name == "LICENSE"):
            files[name] = dict(size=file.size, lfs=bool(file.lfs),
                               hash=file.lfs.sha256 if file.lfs else file.blob_id)
    required = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "LICENSE"}
    assert required <= files.keys()
    assert any(name.endswith(".safetensors") for name in files)

    missing = sum(max(0, f["size"] - ((path / name).stat().st_size if (path / name).exists() else 0))
                  for name, f in files.items())
    free = shutil.disk_usage(path.parent).free
    print(f"{source['repo_id']}: {missing / 2**30:.2f} GiB missing, {free / 2**30:.1f} GiB free", flush=True)
    if free < missing + 2 * 2**30:
        raise RuntimeError("Insufficient space for snapshot plus 2 GiB headroom; check site quota too")

    snapshot_download(source["repo_id"], revision=source["revision"], local_dir=path,
                      allow_patterns=list(files), max_workers=2)
    (path / "provision.json").write_text(json.dumps(dict(source=source, files=files), indent=2) + "\n")
    return verify(path, source)


def smoke(path, source):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert json.loads((path / "provision.json").read_text())["source"] == source
    torch.manual_seed(42)
    torch.cuda.set_device(0)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model, loading = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, torch_dtype="auto", device_map={"": "cuda:0"},
        attn_implementation="eager", output_loading_info=True,
    )
    assert not any(loading[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")), loading
    assert model.dtype == torch.bfloat16
    model.eval()

    inputs = tokenizer("The capital of France is", return_tensors="pt").to("cuda:0")
    with torch.inference_mode():
        output = model(**inputs, labels=inputs["input_ids"], use_cache=False)
    assert output.logits.shape == (*inputs["input_ids"].shape, model.config.vocab_size)
    assert torch.isfinite(output.logits).all() and torch.isfinite(output.loss)

    result = dict(source=source, seed=42, device=torch.cuda.get_device_name(0),
                  dtype=str(model.dtype), parameters=model.num_parameters(),
                  logits_shape=list(output.logits.shape), loss=output.loss.item(),
                  peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                  versions={name: importlib.metadata.version(name) for name in
                            ("torch", "transformers", "tokenizers", "huggingface-hub", "safetensors", "accelerate")},
                  tested_at=datetime.now(timezone.utc).isoformat())
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["provision", "verify", "smoke"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--models", choices=["0.6B", "8B", "both"], default="both")
    args = parser.parse_args()

    root = args.root.resolve()
    repo = Path(__file__).resolve().parents[2]
    for forbidden in (Path.home().resolve(), repo):
        if root == forbidden or forbidden in root.parents:
            parser.error("Choose storage outside home and the repository")
    if args.command == "provision" and os.environ.get("SLURM_JOB_ID"):
        parser.error("Provision on a login node, not a compute node")

    os.environ.update(HF_HOME=str(root / "cache/huggingface"),
                      XDG_CACHE_HOME=str(root / "cache"), HF_HUB_DISABLE_XET="1",
                      TOKENIZERS_PARALLELISM="false")
    sources = json.loads(Path(__file__).with_name("models.json").read_text())
    (root / "models").mkdir(parents=True, exist_ok=True)
    (root / "results").mkdir(exist_ok=True)

    for size, source in sources.items():
        if args.models not in ("both", size):
            continue
        path = root / "models" / source["repo_id"].split("/")[1]
        result = {"provision": provision, "verify": verify, "smoke": smoke}[args.command](path, source)
        (root / "results" / f"{size}-{args.command}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
