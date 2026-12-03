"""Bounded FP32 Qwen3 training with Megatron TP; no framework training wrapper."""

import argparse
import hashlib
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from megatron.core import parallel_state as ps
from transformers import AutoTokenizer

from model import load_qwen, parameter_layouts


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("0.6B", "8B"), required=True)
    p.add_argument("--models-root", type=Path, required=True)
    p.add_argument("--optimizer", choices=("original", "canzona", "tp-rekls", "native"), required=True)
    p.add_argument("--train-data", type=Path, required=True, help="UTF-8 plain text; not chat-templated")
    p.add_argument("--eval-data", type=Path, required=True, help="Separate fixed UTF-8 evaluation text")
    p.add_argument("--target-loss", type=float, required=True, help="Fixed evaluation mean next-token NLL, nats/token")
    p.add_argument("--max-steps", type=int, required=True)
    p.add_argument("--tensor-parallel", type=int, default=1, help="Must equal the entire launcher world; no DP/PP")
    p.add_argument("--precision", choices=("fp32",), default="fp32")
    p.add_argument("--sequence-length", type=int, default=128)
    p.add_argument("--micro-batch-size", type=int, default=1)
    p.add_argument("--accumulation-steps", type=int, default=1)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--refresh-interval", type=int, default=10, help="Original/Canzona/native SOAP; TpRekls uses upstream eigh each step")
    p.add_argument("--clip-norm", type=float, default=1.0)
    p.add_argument("--rotation-width", type=int, default=128, help="Native SOAP panel width")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, required=True, help="New JSON file outside the checkout")
    p.add_argument("--check-pretrained", action="store_true", help="Smoke validation: compare logits/loss and representative gradients against FP32 HF")
    p.add_argument("--check-update", action="store_true", help="Smoke validation: require a changed projection after >=2 steps")
    a = p.parse_args()

    for key in ("max_steps", "tensor_parallel", "sequence_length", "micro_batch_size", "accumulation_steps", "eval_every", "refresh_interval", "rotation_width"):
        if getattr(a, key) < 1:
            p.error(f"--{key.replace('_', '-')} must be positive")
    if not math.isfinite(a.target_loss) or a.target_loss < 0:
        p.error("--target-loss must be finite and nonnegative")
    for key in ("lr", "clip_norm"):
        if not math.isfinite(getattr(a, key)) or getattr(a, key) <= 0:
            p.error(f"{key} must be finite and positive")
    if not math.isfinite(a.weight_decay) or a.weight_decay < 0:
        p.error("--weight-decay must be finite and nonnegative")

    if a.optimizer == "original" and (a.tensor_parallel != 1 or int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", 1))) != 1):
        p.error("Original SOAP requires exactly one GPU/rank and TP=1")
    if a.optimizer == "native" and a.tensor_parallel not in (2, 4, 8):
        p.error("Native SOAP requires FP32 ROCm and WORLD=TP=2, 4 or 8 with matching MPI ranks")

    if a.train_data.resolve() == a.eval_data.resolve():
        p.error("Training and fixed evaluation must use separate files")
    if a.output.exists():
        p.error("Output already exists; choose a new run filename")
    return a


def data_blocks(path, tokenizer, length):
    raw = path.read_bytes()
    tokens = tokenizer(raw.decode("utf-8"), add_special_tokens=False)["input_ids"]

    # Non-overlapping input blocks, each with its own next-token labels; discard only tail.
    count = (len(tokens) - 1) // length
    if count < 1:
        raise ValueError(f"{path}: need at least {length+1} tokens")
    tokens = torch.tensor(tokens[:count*length+1], dtype=torch.long)
    return tokens, count, dict(path=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest(),
                               tokens=len(tokens), blocks=count, scored_tokens=count*length)


def batch(tokens, count, indices, length):
    starts = [int(i) % count * length for i in indices]
    x = torch.stack([tokens[s:s+length] for s in starts]).cuda()
    y = torch.stack([tokens[s+1:s+length+1] for s in starts]).cuda()
    positions = torch.arange(length, device="cuda").expand_as(x)
    return x, positions, y


def make_optimizer(a, matrices, layouts):
    common = dict(lr=a.lr, betas=(0.95, 0.95), eps=1e-8, weight_decay=a.weight_decay)
    # Do not silently skip 8B's 24576-wide fused FC1 factor at the upstream 10000 cap.
    full_factor_limit = max(max(shape) for shape, _ in layouts.values())

    if a.optimizer == "original":
        from soap import SOAP

        return SOAP(matrices, **common, precondition_frequency=a.refresh_interval,
                    max_precond_dim=full_factor_limit)

    if a.optimizer == "canzona":
        from megatron.core.optimizer.matrix_based_optimizer.optimizers.soap import SOAP

        return SOAP([dict(params=[p], is_tensor_parallel=True) for p in matrices],
                    **common, precondition_frequency=a.refresh_interval, async_tp=False,
                    max_precond_dim=full_factor_limit)

    if a.optimizer == "tp-rekls":
        from emerging_optimizers.legacy_soap.tp_rekls import TpRekls

        return TpRekls([dict(params=[p], partition_dim=layouts[p][1]) for p in matrices],
                       **common, tp_group=ps.get_tensor_model_parallel_group(), fp32_matmul_prec="highest")

    from mpi4py import MPI  # Torch must load first on Frontier.
    from soap_tp import DistributedSOAP

    return DistributedSOAP(matrices, layouts=layouts, **common, mpi_comm=MPI.COMM_WORLD,
                           elpa_library=os.environ["ELPA_LIBRARY"],
                           refresh_interval=a.refresh_interval, rotation_width=a.rotation_width)


def synchronize_and_clip(model, clip_norm):
    # Column-parallel backward already sums input gradients. Shared Q/K norm weights,
    # however, see only this rank's attention heads: their gradients need a SUM, not mean.
    squared = torch.zeros((), device="cuda")
    for name, p in model.named_parameters():
        if p.grad is None:
            raise RuntimeError(f"Missing training gradient: {name}")
        if name.endswith(("q_layernorm.weight", "k_layernorm.weight")):
            dist.all_reduce(p.grad)
        replicated = not getattr(p, "tensor_model_parallel", False)
        squared += p.grad.square().sum() / (dist.get_world_size() if replicated else 1)

    dist.all_reduce(squared)
    if not torch.isfinite(squared):
        raise FloatingPointError("Nonfinite global gradient norm")
    coefficient = (clip_norm / (squared.sqrt() + 1e-6)).clamp(max=1)
    for p in model.parameters():
        p.grad.mul_(coefficient)
    return squared.sqrt().item()


@torch.no_grad()
def evaluate(model, tokens, count, a):
    model.eval()
    total = torch.zeros((), device="cuda", dtype=torch.float64)
    for start in range(0, count, a.micro_batch_size):
        x, pos, y = batch(tokens, count, range(start, min(start+a.micro_batch_size, count)), a.sequence_length)
        total += model(x, pos, None, labels=y).double().sum()

    loss = total / (count * a.sequence_length)
    # Every TP rank evaluates the same tokens with vocab-parallel cross entropy.
    dist.all_reduce(loss)
    loss /= dist.get_world_size()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite evaluation loss")
    return loss.item()


def check_pretrained(model, path, tokens, count, a):
    from transformers import AutoModelForCausalLM
    from megatron.core.tensor_parallel import gather_from_tensor_model_parallel_region

    model.eval()
    x, pos, y = batch(tokens, count, [0], min(a.sequence_length, 16))
    with torch.no_grad():
        logits = gather_from_tensor_model_parallel_region(model(x, pos, None))
    model_loss = model(x, pos, None, labels=y).mean()
    model_loss.backward()
    synchronize_and_clip(model, torch.finfo(torch.float32).max)

    # All ranks participate in Megatron collectives; only rank zero needs the HF copy.
    errors = torch.zeros(3, device="cuda")
    if dist.get_rank() == 0:
        hf = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32,
                                                local_files_only=True, attn_implementation="eager").cuda().eval()
        expected = hf(x, use_cache=False).logits
        errors[0] = (logits - expected.detach()).abs().max()
        torch.testing.assert_close(logits, expected, atol=3e-3, rtol=3e-3)
        expected_loss = torch.nn.functional.cross_entropy(expected.reshape(-1, expected.shape[-1]), y.reshape(-1))
        errors[1] = (model_loss.detach() - expected_loss.detach()).abs()
        torch.testing.assert_close(model_loss, expected_loss, atol=2e-5, rtol=2e-5)
        expected_loss.backward()

        # Check shared-head reductions as well as row/column/gated-MLP sharding.
        for index in (0, hf.config.num_hidden_layers-1):
            mg, ref = model.decoder.layers[index], hf.model.layers[index]
            pairs = [(mg.self_attention.q_layernorm.weight.grad, ref.self_attn.q_norm.weight.grad),
                     (mg.self_attention.k_layernorm.weight.grad, ref.self_attn.k_norm.weight.grad),
                     (mg.input_layernorm.weight.grad, ref.input_layernorm.weight.grad),
                     (mg.self_attention.linear_proj.weight.grad, ref.self_attn.o_proj.weight.grad.chunk(a.tensor_parallel, 1)[0]),
                     (mg.mlp.linear_fc2.weight.grad, ref.mlp.down_proj.weight.grad.chunk(a.tensor_parallel, 1)[0]),
                     (mg.mlp.linear_fc1.weight.grad, torch.cat([p.weight.grad.chunk(a.tensor_parallel, 0)[0]
                                                               for p in (ref.mlp.gate_proj, ref.mlp.up_proj)]))]
            for actual, wanted in pairs:
                torch.testing.assert_close(actual, wanted, atol=3e-5, rtol=3e-3)
                errors[2] = torch.maximum(errors[2], (actual-wanted).abs().max())
        del hf

    dist.broadcast(errors, 0)
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    return dict(zip(("logits_max_error", "loss_error", "gradient_max_error"), errors.tolist()))


def main():
    a = arguments()

    os.environ["USE_CUDA_GRAPH_OPTIM"] = "0"
    assert torch.cuda.is_available() and torch.version.hip, "This harness supports ROCm GPUs only"
    if "SLURM_PROCID" in os.environ and "RANK" not in os.environ:
        os.environ.update(RANK=os.environ["SLURM_PROCID"], WORLD_SIZE=os.environ["SLURM_NTASKS"], LOCAL_RANK="0")
    assert int(os.environ["WORLD_SIZE"]) == a.tensor_parallel, "Require WORLD=TP; DP, PP, CP and sequence parallelism are not implemented"
    local = int(os.environ.get("LOCAL_RANK", 0))
    if a.optimizer == "native":
        assert torch.cuda.device_count() == 1 and local == 0, "Native ELPA needs exactly one visible GPU per MPI rank (device 0); use launch.slurm"
    torch.cuda.set_device(local)
    torch.set_float32_matmul_precision("highest")
    dist.init_process_group("nccl", timeout=timedelta(minutes=10), device_id=torch.device("cuda", local))
    ps.initialize_model_parallel(tensor_model_parallel_size=a.tensor_parallel)
    started = time.monotonic()

    path = a.models_root / f"Qwen3-{a.model}"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    train, ntrain, train_info = data_blocks(a.train_data, tokenizer, a.sequence_length)
    valid, nvalid, eval_info = data_blocks(a.eval_data, tokenizer, a.sequence_length)
    assert train_info["sha256"] != eval_info["sha256"], "Train and eval contents must differ"
    model, config = load_qwen(path, a.seed)
    assert a.sequence_length <= config["max_position_embeddings"]
    matrices, auxiliary, layouts, metadata = parameter_layouts(model, a.tensor_parallel)

    pretrained_error = check_pretrained(model, path, valid, nvalid, a) if a.check_pretrained else None
    optimizer = make_optimizer(a, matrices, layouts)
    adam = torch.optim.AdamW(auxiliary, lr=a.lr, betas=(0.95, 0.95), eps=1e-8,
                             weight_decay=a.weight_decay, foreach=False)
    probe = matrices[0].detach().clone() if a.check_update else None

    history, step, cursor = [], 0, 0
    loss = evaluate(model, valid, nvalid, a)
    history.append(dict(step=0, eval_loss=loss, elapsed_seconds=time.monotonic()-started))
    if dist.get_rank() == 0:
        print(json.dumps(history[-1]), flush=True)
    reason = "target_loss" if loss <= a.target_loss else "max_steps"

    while loss > a.target_loss and step < a.max_steps:
        model.train()
        model.zero_grad(set_to_none=True)
        train_loss = 0.0
        for _ in range(a.accumulation_steps):
            x, pos, y = batch(train, ntrain, range(cursor, cursor+a.micro_batch_size), a.sequence_length)
            cursor += a.micro_batch_size
            objective = model(x, pos, None, labels=y).mean()
            if not torch.isfinite(objective):
                raise FloatingPointError("Nonfinite training loss")
            (objective / a.accumulation_steps).backward()
            train_loss += objective.item() / a.accumulation_steps

        norm = synchronize_and_clip(model, a.clip_norm)
        # Canzona's direct optimizer API relies on the caller disabling autograd.
        with torch.no_grad():
            if a.optimizer == "native":
                # Already clipped globally, including the shared AdamW parameters.
                optimizer.step(clip_norm=torch.finfo(torch.float32).max)
                if optimizer.last_step["skipped"]:
                    raise FloatingPointError(str(optimizer.last_step))
            else:
                optimizer.step()
            adam.step()
        step += 1

        if step % a.eval_every == 0 or step == a.max_steps:
            loss = evaluate(model, valid, nvalid, a)
            history.append(dict(step=step, train_loss=train_loss, eval_loss=loss,
                                gradient_norm=norm, elapsed_seconds=time.monotonic()-started))
            if dist.get_rank() == 0:
                print(json.dumps(history[-1]), flush=True)
            if loss <= a.target_loss:
                reason = "target_loss"

        # Rank zero alone chooses termination; all ranks leave the loop together.
        stop = torch.tensor(int(loss <= a.target_loss), device="cuda")
        dist.broadcast(stop, 0)
        if stop.item():
            break

    update = None
    if probe is not None:
        update = (matrices[0].detach() - probe).abs().max()
        dist.all_reduce(update, op=dist.ReduceOp.MAX)
        update = update.item()
        assert step >= 2 and math.isfinite(update) and update > 0, (step, update)

    torch.cuda.synchronize()
    result = dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                  loss_definition="Mean next-token negative log likelihood in nats/token over all complete fixed eval blocks; no padding/chat template; tail discarded",
                  optimizer_policy="Selected optimizer on decoder projection matrices; AdamW on embedding/output and norm parameters",
                  dtype="FP32 parameters, gradients, optimizer tensors and forward; pretrained BF16 values cast to FP32; no autocast",
                  train_data=train_info, eval_data=eval_info, model_config=config,
                  provision=json.loads((path / "provision.json").read_text()),
                  steps=step, eval_loss=loss, stop_reason=reason, elapsed_seconds=time.monotonic()-started,
                  history=history, pretrained_check=pretrained_error, projection_max_update=update,
                  torch_version=torch.__version__, hip_version=torch.version.hip,
                  gpu=torch.cuda.get_device_name(), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  parameters=metadata)

    if dist.get_rank() == 0:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        with a.output.open("x") as file:
            json.dump(result, file, indent=2)
        print(json.dumps({k: result[k] for k in ("steps", "eval_loss", "stop_reason", "elapsed_seconds", "pretrained_check", "projection_max_update")}), flush=True)

    if a.optimizer == "native":
        optimizer.close()
    dist.barrier()
    ps.destroy_model_parallel()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
