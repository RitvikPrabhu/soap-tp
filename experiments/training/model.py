"""Official HF Qwen3 weights in Megatron-Core's unfused local GPT implementation."""

import json
from pathlib import Path

import torch
from safetensors import safe_open

from megatron.core import parallel_state as ps
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear, VocabParallelEmbedding
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig


def load_qwen(path, seed):
    path = Path(path)
    c = json.loads((path / "config.json").read_text())
    assert c["model_type"] == "qwen3" and c["hidden_act"] == "silu"
    assert not c.get("use_sliding_window") and c.get("rope_scaling") is None
    assert not c["attention_bias"], "Only the provisioned dense Qwen3 configs are supported"

    tp, rank = ps.get_tensor_model_parallel_world_size(), ps.get_tensor_model_parallel_rank()
    for n in (c["num_attention_heads"], c["num_key_value_heads"], c["intermediate_size"], c["vocab_size"]):
        assert n % tp == 0, f"Qwen3 dimension {n} is not divisible by TP={tp}"

    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)
    config = TransformerConfig(
        num_layers=c["num_hidden_layers"], hidden_size=c["hidden_size"],
        num_attention_heads=c["num_attention_heads"], num_query_groups=c["num_key_value_heads"],
        kv_channels=c["head_dim"], ffn_hidden_size=c["intermediate_size"],
        tensor_model_parallel_size=tp, pipeline_model_parallel_size=1,
        params_dtype=torch.float32, fp16=False, bf16=False,
        normalization="RMSNorm", layernorm_epsilon=c["rms_norm_eps"],
        qk_layernorm=True, gated_linear_unit=True, activation_func=torch.nn.functional.silu,
        add_bias_linear=False, hidden_dropout=0.0, attention_dropout=0.0,
        attention_softmax_in_fp32=True, apply_query_key_layer_scaling=False,
        masked_softmax_fusion=False, bias_activation_fusion=False, bias_dropout_fusion=False,
        apply_rope_fusion=False, gradient_accumulation_fusion=False,
        persist_layer_norm=False, sequence_parallel=False,
        perform_initialization=False, use_cpu_initialization=True,
    )
    model = GPTModel(
        config, get_gpt_layer_local_spec(qk_layernorm=True, normalization="RMSNorm"),
        vocab_size=c["vocab_size"], max_sequence_length=c["max_position_embeddings"],
        share_embeddings_and_output_weights=c["tie_word_embeddings"],
        position_embedding_type="rope", rotary_base=c["rope_theta"], parallel_output=True,
    ).cuda().float()

    # Megatron assigns these attributes inside random initialization, which we skip.
    # Recover ownership from the actual layer classes, not parameter-name guesses.
    for module in model.modules():
        if isinstance(module, (ColumnParallelLinear, RowParallelLinear, VocabParallelEmbedding)) and module.weight is not None:
            module.weight.tensor_model_parallel = True
            module.weight.partition_dim = 1 if isinstance(module, RowParallelLinear) else 0
            module.weight.partition_stride = 1

    files = {}
    for file in sorted(path.glob("*.safetensors")):
        with safe_open(file, framework="pt", device="cpu") as reader:
            for key in reader.keys():
                assert key not in files, key
                files[key] = file
    used = set()

    def read(key):
        used.add(key)
        with safe_open(files[key], framework="pt", device="cpu") as reader:
            return reader.get_tensor(key).float()

    def shard(x, axis):
        return x.chunk(tp, dim=axis)[rank].contiguous()

    loaded = set()

    def put(name, value):
        p = dict(model.named_parameters())[name]
        assert p.shape == value.shape, (name, p.shape, value.shape)
        with torch.no_grad():
            p.copy_(value)
        loaded.add(name)

    put("embedding.word_embeddings.weight", shard(read("model.embed_tokens.weight"), 0))
    if c["tie_word_embeddings"]:
        # The official snapshot includes both names despite the tied architecture.
        # Account for the alias and reject conflicting stored values.
        assert torch.equal(read("lm_head.weight"), read("model.embed_tokens.weight")), "Conflicting tied embedding/head weights"
    else:
        put("output_layer.weight", shard(read("lm_head.weight"), 0))
    put("decoder.final_layernorm.weight", read("model.norm.weight"))

    d, groups = c["head_dim"], c["num_key_value_heads"]
    q_per_group = c["num_attention_heads"] // groups
    for i in range(c["num_hidden_layers"]):
        hf, mg = f"model.layers.{i}.", f"decoder.layers.{i}."
        for src, dst in (("input_layernorm.weight", "input_layernorm.weight"),
                         ("post_attention_layernorm.weight", "pre_mlp_layernorm.weight"),
                         ("self_attn.q_norm.weight", "self_attention.q_layernorm.weight"),
                         ("self_attn.k_norm.weight", "self_attention.k_layernorm.weight")):
            put(mg + dst, read(hf + src))

        # Megatron packs [queries in group, key, value] for each KV group.
        q = read(hf + "self_attn.q_proj.weight").reshape(groups, q_per_group*d, -1)
        k = read(hf + "self_attn.k_proj.weight").reshape(groups, d, -1)
        v = read(hf + "self_attn.v_proj.weight").reshape(groups, d, -1)
        qkv = torch.cat((q, k, v), dim=1).reshape(-1, c["hidden_size"])
        put(mg + "self_attention.linear_qkv.weight", shard(qkv, 0))
        put(mg + "self_attention.linear_proj.weight", shard(read(hf + "self_attn.o_proj.weight"), 1))

        # Each rank needs both its gate and up shard, not a chunk of [all gate; all up].
        gate, up = (shard(read(hf + "mlp." + key + ".weight"), 0)
                    for key in ("gate_proj", "up_proj"))
        put(mg + "mlp.linear_fc1.weight", torch.cat((gate, up), dim=0))
        put(mg + "mlp.linear_fc2.weight", shard(read(hf + "mlp.down_proj.weight"), 1))

    assert loaded == set(dict(model.named_parameters())), set(dict(model.named_parameters())) - loaded
    assert used == set(files), set(files) - used
    return model, c


def parameter_layouts(model, tp):
    """Only decoder projection matrices get the selected matrix optimizer."""
    matrices, auxiliary, layouts, metadata = [], [], {}, []
    for name, p in model.named_parameters():
        axis = p.partition_dim if getattr(p, "tensor_model_parallel", False) else None
        shape = list(p.shape)
        if axis is not None:
            shape[axis] *= tp

        if p.ndim == 2 and name.startswith("decoder.layers."):
            assert axis in (0, 1) and getattr(p, "partition_stride", 1) == 1, name
            matrices.append(p)
            layouts[p] = (tuple(shape), axis)
        else:
            auxiliary.append(p)

        metadata.append(dict(name=name, local_shape=list(p.shape), global_shape=shape,
                             partition_dim=axis, matrix_optimizer=p in layouts))
    return matrices, auxiliary, layouts, metadata
