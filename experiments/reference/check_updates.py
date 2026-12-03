"""Tiny real updates; launch with two GPU ranks through experiments/reference/check.slurm."""

import sys
from datetime import timedelta

import torch
import torch.distributed as dist


def main():
    implementation = sys.argv[1]

    torch.cuda.set_device(0)
    assert torch.version.hip, "These checks target the verified Frontier ROCm stack"
    assert torch.cuda.device_count() == 1, "Expose one distinct GPU per rank"
    torch.set_float32_matmul_precision("highest")
    dist.init_process_group("nccl", timeout=timedelta(seconds=120), device_id=torch.device("cuda", 0))
    rank, size = dist.get_rank(), dist.get_world_size()
    assert size == 2, "Run with exactly two ranks, one GPU visible to each"

    torch.manual_seed(42)
    device = torch.device("cuda", 0)
    initial = [torch.randn(8, 12, device=device), torch.randn(12, 8, device=device),
               torch.randn(6, 10, device=device)]
    targets = [torch.randn_like(p) for p in initial]
    axes = [0, 1, None]
    full = [torch.nn.Parameter(p.clone()) for p in initial]
    local = [torch.nn.Parameter(p.clone() if axis is None else p.chunk(size, axis)[rank].clone())
             for p, axis in zip(initial, axes)]

    if implementation == "soap":
        from soap import SOAP

        optimizer = SOAP(full, lr=0.01, weight_decay=0, precondition_frequency=2)
    elif implementation == "canzona":
        from megatron.core import parallel_state
        from megatron.core.optimizer.matrix_based_optimizer.optimizers.soap import SOAP

        parallel_state.initialize_model_parallel(tensor_model_parallel_size=size)
        for p, axis in zip(local, axes):
            p.partition_dim = axis
        groups = [{"params": [p], "is_tensor_parallel": axis is not None}
                  for p, axis in zip(local, axes)]
        optimizer = SOAP(groups, lr=0.01, weight_decay=0, precondition_frequency=2, async_tp=False)
        baseline = SOAP([{"params": full, "is_tensor_parallel": False}],
                        lr=0.01, weight_decay=0, precondition_frequency=2, async_tp=False)
    elif implementation == "tp_rekls":
        from emerging_optimizers.legacy_soap.rekls import REKLS
        from emerging_optimizers.legacy_soap.tp_rekls import TpRekls

        optimizer = TpRekls([{"params": [p], "partition_dim": axis}
                            for p, axis in zip(local, axes)],
                           lr=0.01, weight_decay=0, tp_group=dist.group.WORLD,
                           fp32_matmul_prec="highest")
        baseline = REKLS(full, lr=0.01, weight_decay=0)
    else:
        raise ValueError(implementation)

    before = sum((p - target).square().sum().item() for p, target in zip(initial, targets))
    max_error = 0.0
    with torch.no_grad():
        for step in range(5):
            for p, shard, target, axis in zip(full, local, targets, axes):
                p.grad = p - target
                shard.grad = p.grad.clone() if axis is None else p.grad.chunk(size, axis)[rank].contiguous()

            if implementation == "soap":
                optimizer.step()
            else:
                baseline.step()
                optimizer.step()
                for p, shard, axis in zip(full, local, axes):
                    expected = p if axis is None else p.chunk(size, axis)[rank]
                    torch.testing.assert_close(shard, expected, atol=2e-5, rtol=2e-5)
                    max_error = max(max_error, (shard - expected).abs().max().item())

            if step == 0 and implementation in ("soap", "canzona"):
                for p, start in zip(full, initial):
                    torch.testing.assert_close(p, start, atol=0, rtol=0)

        after = sum((p - target).square().sum().item() for p, target in zip(full, targets))
        assert after < before, (before, after)
        for p, start in zip(full, initial):
            assert torch.isfinite(p).all() and not torch.equal(p, start)
        for state in optimizer.state.values():
            for value in state.values():
                if isinstance(value, torch.Tensor):
                    assert torch.isfinite(value).all()

    torch.cuda.synchronize()
    print(f"PASS {implementation} rank={rank}/{size} torch={torch.__version__} hip={torch.version.hip} "
          f"device={torch.cuda.get_device_name()} steps=5 loss={before:.8f}->{after:.8f} "
          f"max_shard_error={max_error:.8g}", flush=True)

    dist.barrier(device_ids=[0])
    if implementation == "canzona":
        parallel_state.destroy_model_parallel()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
