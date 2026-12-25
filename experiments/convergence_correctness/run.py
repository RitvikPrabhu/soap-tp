#!/usr/bin/env python3
"""Compare original SOAP and native TP1/TP8 on final full-attention o_proj."""
import argparse
from contextlib import contextmanager
import csv
from datetime import timedelta
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
UPSTREAM_SHA256 = "9e9021335ad02371584622fa256e73fe75f3eb74446a8d8a216e956534148f6b"


def external(value):
    path = Path(value).expanduser().resolve()
    if any((p / ".git").exists() for p in (path, *path.parents)):
        raise ValueError("Output/cache must be outside Git checkouts")
    return path


def complete_input(path, kind, config=None):
    """Reject incomplete weights/tokenizer or missing numbered Parquet shards."""
    if kind == "model":
        required = ["config.json", "tokenizer_config.json", "tokenizer.json"]
        index = path / "model.safetensors.index.json"
        required += list(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
        if any(not (path / name).is_file() for name in required):
            raise FileNotFoundError(f"Incomplete model/tokenizer snapshot: {path}")
        return path
    if config:
        path = path / config
    elif not list(path.glob("train*.parquet")):
        candidates = [p for p in path.iterdir() if p.is_dir() and list(p.glob("train*.parquet"))]
        if len(candidates) != 1:
            raise ValueError("Point --data at one WikiText config directory, not an ambiguous root")
        path = candidates[0]
    for split in ("train", "validation"):
        files = sorted(path.glob(split + "*.parquet"))
        shards = [re.fullmatch(split + r"-(\d+)-of-(\d+)\.parquet", p.name) for p in files]
        if not files:
            raise FileNotFoundError(f"Missing {split} Parquets: {path}")
        if any(shards):
            count = int(next(s for s in shards if s)[2])
            if not all(shards) or {int(s[2]) for s in shards} != {count} or {int(s[1]) for s in shards} != set(range(count)) or len(files) != count:
                raise FileNotFoundError(f"Incomplete {split} shard set: {path}")
    return path


def resolve_snapshot(value, kind, cache, offline):
    """Controller-only resolution: local files, persistent Hub cache, then download."""
    path = Path(value).expanduser()
    if path.is_dir():
        return complete_input(path.resolve(), kind)
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    config = value if kind == "dataset" else None
    patterns = (["*.json", "*.safetensors", "tokenizer*", "vocab*", "merges*", "*.model", "*.jinja"]
                if kind == "model" else [value + "/train*.parquet", value + "/validation*.parquet"])
    options = dict(repo_id=value if kind == "model" else "Salesforce/wikitext",
                   repo_type=kind, cache_dir=str(cache), allow_patterns=patterns)
    try:
        return complete_input(Path(snapshot_download(**options, local_files_only=True)), kind, config)
    except (LocalEntryNotFoundError, FileNotFoundError):
        if offline:
            raise FileNotFoundError(f"Missing/incomplete {value} in {cache}; offline download forbidden")
    # Normal main/ref semantics let later runs resolve this download offline.
    return complete_input(Path(snapshot_download(**options)), kind, config)


def token_batches(directory, split, tokenizer, batch, length, count):
    import pyarrow.parquet as pq
    pending, emitted, size = [], 0, batch * length
    for path in sorted(directory.glob(split + "*.parquet")):
        for records in pq.ParquetFile(path).iter_batches(batch_size=128, columns=["text"]):
            for text in records.column(0).to_pylist():
                pending.extend(tokenizer(text + "\n", add_special_tokens=False)["input_ids"])
                while len(pending) >= size + 1:
                    block = torch.tensor(pending[:size + 1], dtype=torch.long)
                    yield block[:-1].reshape(batch, length), block[1:].reshape(batch, length)
                    pending = pending[size:]
                    emitted += 1
                    if emitted == count:
                        return
    raise ValueError(f"{split} has only {emitted} batches; requested {count}; no recycling")


def rmsnorm(hidden, weight, eps):
    # Qwen3_5RMSNorm stores an offset, not the final multiplicative scale.
    return hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + eps) * (1 + weight)


class ActivationSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, partial):
        result = partial.clone()
        dist.all_reduce(result)
        return result

    @staticmethod
    def backward(ctx, grad):
        return grad  # Replicated loss: no backward reduction or ×world.


def frozen_tail(text, layer, head):
    if layer.block_type != "full_attention":
        raise ValueError("Last text block must be full attention")
    projections = (layer.self_attn.o_proj, layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)
    if any(p.bias is not None for p in projections) or any(
        type(n).__name__ != "Qwen3_5RMSNorm" for n in (layer.post_attention_layernorm, text.norm)
    ):
        raise ValueError("Require bias-free Qwen3_5 projections and RMSNorm")
    return dict(norm=text.norm.weight.detach().cpu(), eps=text.norm.eps,
                post_norm=layer.post_attention_layernorm.weight.detach().cpu(),
                post_eps=layer.post_attention_layernorm.eps, act=layer.mlp.config.hidden_act,
                gate=layer.mlp.gate_proj.weight.detach().cpu(), up=layer.mlp.up_proj.weight.detach().cpu(),
                down=layer.mlp.down_proj.weight.detach().cpu(), head=head.detach().cpu())


def cached_output(weight, x, residual, tail, distributed=False):
    from transformers.activations import ACT2FN
    partial = x @ weight.T
    activation = ActivationSum.apply(partial) if distributed else partial
    hidden = residual + activation
    normalized = rmsnorm(hidden, tail["post_norm"], tail["post_eps"])
    mlp = F.linear(ACT2FN[tail["act"]](F.linear(normalized, tail["gate"])) *
                   F.linear(normalized, tail["up"]), tail["down"])
    return rmsnorm(hidden + mlp, tail["norm"], tail["eps"])


def cached_loss(weight, data, tail, chunk, backward=False, distributed=False):
    total = torch.zeros((), device=weight.device)
    tokens = data["y"].numel()
    with torch.set_grad_enabled(backward):
        for start in range(0, tokens, chunk):
            x, residual, y = [data[k][start:start + chunk].to(weight.device) for k in ("x", "residual", "y")]
            hidden = cached_output(weight, x, residual, tail, distributed)
            loss = F.cross_entropy(F.linear(hidden, tail["head"]), y, reduction="sum") / tokens
            if backward:
                loss.backward()
            total += loss.detach()
    return total.item()


def capture_batch(text, layer, ids, targets):
    captured = {"y": targets.reshape(-1).cpu()}

    def residual_hook(module, args):
        captured["residual"] = args[0].detach().cpu().reshape(-1, args[0].shape[-1]).clone()

    def input_hook(module, args):
        captured["x"] = args[0].detach().cpu().reshape(-1, args[0].shape[-1]).clone()

    hooks = [layer.input_layernorm.register_forward_pre_hook(residual_hook),
             layer.self_attn.o_proj.register_forward_pre_hook(input_hook)]
    try:
        with torch.no_grad():
            text(input_ids=ids, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return captured


def sanity_check(text, layer, ids, targets, tail, chunk):
    """First sample only: true-model output/loss/dW versus the detached cache."""
    weight = layer.self_attn.o_proj.weight
    weight.requires_grad_(True)
    hidden = text(input_ids=ids, use_cache=False).last_hidden_state
    leaf = hidden.detach().reshape(-1, hidden.shape[-1]).requires_grad_(True)
    total = torch.zeros((), device=hidden.device)
    for start in range(0, targets.numel(), chunk):
        loss = F.cross_entropy(F.linear(leaf[start:start + chunk], tail["head"]),
                               targets.reshape(-1)[start:start + chunk], reduction="sum") / targets.numel()
        loss.backward()
        total += loss.detach()
    hidden.backward(leaf.grad.reshape_as(hidden))
    true_grad = weight.grad.detach().cpu().clone()
    weight.grad = None
    data = capture_batch(text, layer, ids, targets)
    copy = torch.nn.Parameter(weight.detach().to(tail["head"].device).clone())
    output = cached_output(copy, data["x"].to(copy.device), data["residual"].to(copy.device), tail)
    expected = hidden.detach().reshape_as(output).to(output.device)
    torch.testing.assert_close(output, expected, rtol=3e-5, atol=2e-6)
    cached = cached_loss(copy, data, tail, chunk, backward=True)
    torch.testing.assert_close(torch.tensor(cached), total.cpu(), rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(copy.grad.cpu(), true_grad, rtol=3e-4, atol=2e-6)
    weight.requires_grad_(False)
    return dict(true_loss=total.item(), cached_loss=cached,
                output_relative=((output - expected).norm() / expected.norm()).item(),
                grad_relative=((copy.grad.cpu() - true_grad).norm() / true_grad.norm()).item())


def prepare(a):
    from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration
    if torch.cuda.device_count() != 8:
        raise RuntimeError("Preparation requires one task seeing eight GCDs")
    config = AutoConfig.from_pretrained(a.model, local_files_only=True)
    text_config = config.text_config if config.model_type == "qwen3_5" else config
    if text_config.model_type != "qwen3_5_text" or getattr(text_config, "num_experts", 0):
        raise ValueError("Require a dense Qwen3_5 text model")
    cls = Qwen3_5ForConditionalGeneration if config.model_type == "qwen3_5" else Qwen3_5ForCausalLM
    model = cls.from_pretrained(a.model, local_files_only=True, dtype=torch.float32,
                               attn_implementation="eager", use_kernels=False, device_map="auto",
                               max_memory={**{i: "20GiB" for i in range(8)}, "cpu": "64GiB"},
                               offload_folder=str(a.output / "offload"))
    model.eval().requires_grad_(False)
    text = model.model.language_model if config.model_type == "qwen3_5" else model.model
    layer = text.layers[-1]
    tail = frozen_tail(text, layer, model.lm_head.weight)
    tail["W"] = layer.self_attn.o_proj.weight.detach().cpu()
    if max(tail["W"].shape) > 10000:
        raise ValueError("o_proj exceeds original SOAP's default max_precond_dim=10000")
    torch.save(tail, a.output / "tail.pt")
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    for split, count in (("train", a.steps + 1), ("validation", a.validation_batches)):
        (a.output / split).mkdir()
        for index, (ids, targets) in enumerate(token_batches(Path(a.data), split, tokenizer, a.batch_size, a.sequence_length, count)):
            ids = ids.to(text.embed_tokens.weight.device)
            if split == "train" and index == 0:
                device = layer.self_attn.o_proj.weight.device
                if device.type != "cuda":
                    raise RuntimeError("Final block must be GPU-resident for true dW check")
                # Transfer the frozen head once, never once per cached batch.
                check_tail = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in tail.items() if k != "W"}
                sanity = sanity_check(text, layer, ids[:1, :8], targets[:1, :8].to(device), check_tail, a.token_chunk)
                (a.output / "sanity.json").write_text(json.dumps(sanity, indent=2) + "\n")
                del check_tail
            torch.save(capture_batch(text, layer, ids, targets), a.output / split / f"{index:05d}.pt")
    # Process exit releases the prefix before any optimizer starts.


@contextmanager
def fp32_eigh():
    eigh = torch.linalg.eigh

    def checked(matrix, *args, **kwargs):
        if matrix.dtype != torch.float32:
            raise RuntimeError("Upstream SOAP FP64 retry forbidden")
        return eigh(matrix, *args, **kwargs)

    torch.linalg.eigh = checked
    try:
        yield
    finally:
        torch.linalg.eigh = eigh


def optimizer(a, weight, shape, comm):
    if max(shape) > 10000:
        raise ValueError("o_proj exceeds original SOAP's default max_precond_dim=10000")
    common = dict(lr=a.lr, betas=(.95, .95), shampoo_beta=.95, eps=1e-8, weight_decay=.01, correct_bias=True)
    if a.worker == "original":
        spec = importlib.util.spec_from_file_location("original_soap", a.upstream_soap)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.SOAP([weight], **common, precondition_frequency=10,
                           merge_dims=False, normalize_grads=False)
    from soap_tp import DistributedSOAP
    return DistributedSOAP([weight], **common, layouts={weight: (shape, 1)}, mpi_comm=comm,
                           elpa_library=os.environ["ELPA_LIBRARY"], refresh_interval=10,
                           block_size=32, rotation_width=32, process_grid=(1, 1) if comm.size == 1 else (4, 2),
                           rank_reduction=False, coupled_gram=False, direct_init=True,
                           batch_collectives=False, shape_aware_rotation=False)


def train(a):
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank, world = comm.rank, comm.size
    if world != (8 if a.worker == "tp8" else 1) or torch.cuda.device_count() != 1:
        raise RuntimeError("Require matching ranks and exactly one visible GCD per rank")
    torch.cuda.set_device(0)
    timeout = timedelta(minutes=30)
    host = comm.bcast(os.uname().nodename if rank == 0 else None)
    store = dist.TCPStore(host, 0, world, True, timeout, wait_for_workers=False) if rank == 0 else None
    port = comm.bcast(store.port if rank == 0 else None)
    if rank:
        store = dist.TCPStore(host, port, world, False, timeout)
    dist.init_process_group("nccl", store=store, rank=rank, world_size=world, timeout=timeout,
                            device_id=torch.device("cuda", 0))
    tail = torch.load(a.output / "tail.pt", map_location="cpu", weights_only=True)
    shape = tuple(tail["W"].shape)
    if shape[1] % world:
        raise ValueError("W columns must divide TP size")
    lo, hi = rank * shape[1] // world, (rank + 1) * shape[1] // world
    weight = torch.nn.Parameter(tail.pop("W")[:, lo:hi].contiguous().cuda())
    tail = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in tail.items()}
    opt = optimizer(a, weight, shape, comm)

    def loss(split, index, backward=False):
        data = torch.load(a.output / split / f"{index:05d}.pt", map_location="cpu", weights_only=True)
        data["x"] = data["x"][:, lo:hi].contiguous()
        return cached_loss(weight, data, tail, a.token_chunk, backward, world > 1)

    def validation():
        return sum(loss("validation", i) for i in range(a.validation_batches)) / a.validation_batches

    output = (a.output / f"{a.worker}.csv").open("x", buffering=1) if rank == 0 else None
    writer = csv.writer(output) if output else None
    if writer:
        writer.writerow(["update", "train_weight_update", "train_loss_before_update", "validation_loss"])
    initial = validation()
    with fp32_eigh():
        for update in range(a.steps + 1):
            weight.grad = None
            train_loss = loss("train", update, backward=True)
            if not torch.isfinite(weight.grad).all():
                raise RuntimeError("Nonfinite gradient")
            opt.step()  # Batch 0 initializes; batches 1..steps update W.
            if int(opt.state[weight]["step"]) != update or not torch.isfinite(weight).all():
                raise RuntimeError("Invalid optimizer step/weights")
            val = initial if update == 0 else validation() if update % a.eval_every == 0 or update == a.steps else None
            if writer:
                writer.writerow([update, max(0, update - 1), train_loss, val])
    if a.worker != "original":
        opt.close()
    if output:
        output.close()
    dist.destroy_process_group()


def plot(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    styles = (("original", "Original SOAP", "-", "o"), ("tp1", "Native TP1", "--", "x"), ("tp8", "Native TP8", ":", "+"))
    for index, (arm, label, style, marker) in enumerate(styles):
        with (output / f"{arm}.csv").open() as f:
            rows = list(csv.DictReader(f))
        val = [r for r in rows if r["validation_loss"]]
        for ax, data, x, y in ((axes[0], rows[1:], "train_weight_update", "train_loss_before_update"),
                               (axes[1], val, "update", "validation_loss")):
            ax.plot([int(r[x]) for r in data], [float(r[y]) for r in data], label=label,
                    linestyle=style, marker=marker, markevery=(index, max(3, len(data) // 12)), fillstyle="none")
    for ax, title in zip(axes, ("Own minibatch training loss (before update)", "Fixed validation loss (after update)")):
        ax.set(xlabel="Actual updates in current weights", ylabel="Next-token NLL (nats/token)", title=title)
        ax.legend()
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "loss.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3.8-27B", help="Dense Qwen3_5 Hub ID or local snapshot")
    p.add_argument("--data", default="wikitext-103-raw-v1", help="WikiText config or local Parquet/config directory")
    for name, default in (("steps", 512), ("batch-size", 4), ("sequence-length", 512), ("token-chunk", 32), ("validation-batches", 8), ("eval-every", 10)):
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--upstream-soap", type=Path, required=True, help="Pinned original soap.py (README)")
    p.add_argument("--cache", type=external, help="Persistent Hub cache; default follows HF_HUB_CACHE/HF_HOME")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--output", type=external, required=True, help="New external output directory")
    p.add_argument("--worker", choices=("prepare", "original", "tp1", "tp8"), help=argparse.SUPPRESS)
    a = p.parse_args()
    if min(a.steps, a.batch_size, a.sequence_length, a.token_chunk, a.validation_batches, a.eval_every) < 1 or not math.isfinite(a.lr) or a.lr <= 0:
        p.error("Counts and learning rate must be positive and finite")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.worker:
        prepare(a) if a.worker == "prepare" else train(a)
        return
    if not os.environ.get("SLURM_JOB_ID") or int(os.environ.get("SLURM_JOB_NUM_NODES", "0")) != 1:
        p.error("Run one controller inside a one-node eight-GCD Slurm allocation")
    if a.output.exists():
        p.error("Output exists; use a new directory")
    a.upstream_soap = a.upstream_soap.resolve()
    if hashlib.sha256(a.upstream_soap.read_bytes()).hexdigest() != UPSTREAM_SHA256:
        p.error("Original SOAP does not match the pinned source")
    from huggingface_hub.constants import HF_HUB_CACHE
    a.cache = a.cache or external(HF_HUB_CACHE)
    a.model = resolve_snapshot(a.model, "model", a.cache, a.offline)
    a.data = resolve_snapshot(a.data, "dataset", a.cache, a.offline)
    a.output.mkdir(parents=True)
    (a.output / "arguments.json").write_text(json.dumps(vars(a), default=str, indent=2) + "\n")
    for name in ("MPLCONFIGDIR", "TORCH_EXTENSIONS_DIR"):
        path = a.output / name.lower()
        path.mkdir()
        os.environ[name] = str(path)
    os.environ["PYTHONPATH"] = str(REPO / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
    options = []
    for key, value in vars(a).items():
        if key not in ("worker", "offline", "cache"):
            options.extend(["--" + key.replace("_", "-"), str(value)])
    for arm, tasks in (("prepare", 1), ("original", 1), ("tp1", 1), ("tp8", 8)):
        command = ["srun", "--input=none", "--nodes=1", f"--ntasks={tasks}", f"--ntasks-per-node={tasks}",
                   f"--gpus-per-task={8 if arm == 'prepare' else 1}", "--gpu-bind=none" if arm == "prepare" else "--gpu-bind=closest",
                   "--kill-on-bad-exit=1", sys.executable, "-B", "-u", "-m", "mpi4py", str(Path(__file__).resolve()),
                   *options, "--offline", "--worker", arm]
        with (a.output / "launches.jsonl").open("a") as log:
            log.write(json.dumps(command) + "\n")
        with (a.output / f"{arm}.log").open("x") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    plot(a.output)


if __name__ == "__main__":
    main()
