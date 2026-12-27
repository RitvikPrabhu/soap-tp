# Single-matrix SOAP baselines

From the repository root, run `git submodule update --init -- experiments/reference/Megatron-Canzona`.
Both modes use [Megatron-Canzona](https://github.com/liangyuwang/Megatron-Canzona/tree/a892689c51f5e6cfce29340e7fc3f5fcaed5672a/megatron/core/optimizer/matrix_based_optimizer) with tensor parallelism enabled.

| Mode | Megatron arguments | Equivalent settings in `scripts/canzona/train.sh` |
| --- | --- | --- |
| All-Gather SOAP | `--optimizer soap --use-tp-sync-opt` | `USE_SOAP=1 USE_TP_ASYNC_OPT=0` |
| Canzona (one owner) | `--optimizer soap` | `USE_SOAP=1 USE_TP_ASYNC_OPT=1` |

The upstream script trains a BF16 model. For a single FP32 matrix, keep optimizer
splitting and CUDA graphs off. Set `--soap-precondition-frequency 10` and
`--soap-max-precond-dim` to at least the longer side. Check both factors and reject FP64 retries.

Before timing, compare every shard against a one-rank reference through the first refresh
and the following update. The first call only initializes SOAP. With one matrix, Canzona's
rank-local `group["updated"]` flag may cause non-owners to skip applying the returned update.

## Blockwise SOAP

Run `git submodule update --init -- experiments/reference/SOAP` from the repository root.
Each TP rank preconditions its own FP32 weight shard independently. This changes the
update because the optimizer omits correlations between shards.

```python
from experiments.reference.SOAP.soap import SOAP

# Once per rank, using that rank's local parameter and the same learning rate.
optimizer = SOAP([local_weight], lr=lr, precondition_frequency=10,
                 max_precond_dim=max(local_weight.shape))
# After each backward pass populates local_weight.grad
optimizer.step()
```
