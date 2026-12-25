"""Offline numerical/input tests; generated data stays in external TMPDIR."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import run


def tiny_model():
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
    torch.manual_seed(1701)
    config = Qwen3_5TextConfig(vocab_size=127, hidden_size=256, intermediate_size=384,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                             head_dim=96, layer_types=["linear_attention", "full_attention"],
                             linear_num_key_heads=4, linear_num_value_heads=4,
                             linear_key_head_dim=32, linear_value_head_dim=32,
                             max_position_embeddings=128,
                             rope_parameters=dict(rope_type="default", rope_theta=10000.,
                                                  partial_rotary_factor=1., mrope_section=[12, 18, 18]))
    config._attn_implementation = "eager"
    model = Qwen3_5ForCausalLM(config).float().eval().requires_grad_(False)
    with torch.no_grad():
        model.model.norm.weight.copy_(torch.linspace(-.2, .3, 256))
        model.model.layers[-1].post_attention_layernorm.weight.copy_(torch.linspace(.1, -.15, 256))
    return model


class Offline(unittest.TestCase):
    def test_true_hybrid_qwen_loss_gradient_chunks_and_tp_sum(self):
        model = tiny_model()
        # Exercise actual local from_pretrained, not just direct construction.
        # The chosen Torch path must not auto-load external Hub kernels.
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp:
            model.save_pretrained(tmp)
            with patch("transformers.modeling_utils.kernelize", side_effect=AssertionError("Unexpected Hub kernel loading")):
                model = type(model).from_pretrained(tmp, local_files_only=True, dtype=torch.float32,
                                                  attn_implementation="eager", use_kernels=False)
            model.eval().requires_grad_(False)
        layer, text = model.model.layers[-1], model.model
        tail = run.frozen_tail(text, layer, model.lm_head.weight)
        ids = torch.tensor([[5, 3, 20, 18, 7, 99, 4], [8, 31, 60, 72, 19, 21, 50]])
        x, y = ids[:, :-1], ids[:, 1:]
        weight = layer.self_attn.o_proj.weight
        self.assertEqual(tuple(weight.shape), (256, 384))
        data = run.capture_batch(text, layer, x, y)
        # Observe the real gates, not a fixture substitute for attention or MLP.
        observed = {}
        hooks = [layer.self_attn.q_proj.register_forward_hook(lambda m, a, out: observed.update(q=out.detach())),
                 layer.mlp.gate_proj.register_forward_hook(lambda m, a, out: observed.update(mlp=out.detach()))]
        with torch.no_grad():
            text(input_ids=x, use_cache=False)
        for hook in hooks:
            hook.remove()
        attention_gate = observed["q"].reshape(2, 6, 4, 192).chunk(2, -1)[1].sigmoid()
        self.assertGreater(attention_gate.std().item(), .01)
        self.assertGreater(observed["mlp"].std().item(), .01)
        print("gates:", attention_gate.min().item(), attention_gate.max().item(),
              "MLP preactivation std:", observed["mlp"].std().item())
        for state in ("initial", "perturbed"):
            if state == "perturbed":
                with torch.no_grad():
                    weight.add_(.03 * torch.sin(torch.arange(weight.numel()).reshape_as(weight)))
            sanity = run.sanity_check(text, layer, x, y, tail, 3)
            self.assertLess(sanity["grad_relative"], 3e-5)
            weight.requires_grad_(True)
            self.assertEqual([n for n, p in model.named_parameters() if p.requires_grad],
                             ["model.layers.1.self_attn.o_proj.weight"])
            logits = model(input_ids=x, use_cache=False).logits
            true_loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 127), y.reshape(-1))
            true_loss.backward()
            expected = weight.grad.detach().clone()
            weight.grad = None
            weight.requires_grad_(False)
            output = run.cached_output(weight, data["x"], data["residual"], tail)
            torch.testing.assert_close(torch.nn.functional.linear(output, tail["head"]),
                                       logits.reshape(-1, 127), rtol=3e-5, atol=2e-6)
            for chunk in (1, 5, 32):
                copy = torch.nn.Parameter(weight.detach().clone())
                value = run.cached_loss(copy, data, tail, chunk, backward=True)
                self.assertAlmostEqual(value, true_loss.item(), places=5)
                torch.testing.assert_close(copy.grad, expected, rtol=3e-4, atol=2e-6)
            # Mock only the SUM; backward must preserve each dense gradient slice.
            errors = []
            for rank in range(8):
                lo, hi = rank * 48, (rank + 1) * 48
                shard = torch.nn.Parameter(weight[:, lo:hi].detach().clone())
                local = dict(data, x=data["x"][:, lo:hi])
                summed = data["x"] @ weight.detach().T
                with patch("torch.distributed.all_reduce", side_effect=lambda result: result.copy_(summed)):
                    run.cached_loss(shard, local, tail, 100, backward=True, distributed=True)
                torch.testing.assert_close(shard.grad, expected[:, lo:hi], rtol=3e-4, atol=2e-6)
                errors.append(((shard.grad - expected[:, lo:hi]).norm() / expected[:, lo:hi].norm()).item())
            copy = torch.nn.Parameter(weight.detach().clone())
            a = SimpleNamespace(worker="original", upstream_soap=Path(os.environ["UPSTREAM_SOAP"]), lr=3e-4)
            opt = run.optimizer(a, copy, copy.shape, SimpleNamespace(size=1))
            copy.grad = expected.clone()
            with run.fp32_eigh():
                opt.step()
            self.assertEqual(opt.param_groups[0]["max_precond_dim"], 10000)
            for key in ("GG", "Q"):
                self.assertEqual([tuple(t.shape) for t in opt.state[copy][key]], [(256, 256), (384, 384)])
            print(state, sanity, "full_model_loss:", true_loss.item(), "shard_relative:", errors,
                  "active GG/Q: 256x256,384x384; default limit=10000")
        with self.assertRaisesRegex(ValueError, "full attention"):
            run.frozen_tail(text, text.layers[0], model.lm_head.weight)

    def test_token_shift_parquet_and_no_recycling(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        tokenizer = lambda text, **kw: {"input_ids": list(text.encode())}
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp:
            path = Path(tmp)
            pq.write_table(pa.table({"text": ["abcdefghijk", "lmnopqrstuv"]}), path / "train-00000.parquet")
            batches = list(run.token_batches(path, "train", tokenizer, 2, 3, 2))
            stream = torch.tensor(list(b"abcdefghijk\nlmnopqrstuv\n"))
            for i, (x, y) in enumerate(batches):
                torch.testing.assert_close(x.flatten(), stream[i * 6:i * 6 + 6])
                torch.testing.assert_close(y.flatten(), stream[i * 6 + 1:i * 6 + 7])
            with self.assertRaisesRegex(ValueError, "no recycling"):
                list(run.token_batches(path, "train", tokenizer, 2, 3, 100))

    def test_persistent_cache_refs_and_incomplete_model_download(self):
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp:
            cache = Path(tmp)
            repo = cache / "models--Test--DenseQwen"
            snapshot = repo / "snapshots" / ("a" * 40)
            snapshot.mkdir(parents=True)
            (repo / "refs").mkdir()
            (repo / "refs/main").write_text("a" * 40)
            for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors"):
                (snapshot / name).write_text("{}")
            with patch("huggingface_hub.HfApi", side_effect=AssertionError("No network for complete cache")):
                for _ in range(2):
                    self.assertEqual(run.resolve_snapshot("Test/DenseQwen", "model", cache, True), snapshot)
                self.assertEqual(run.resolve_snapshot(str(snapshot), "model", cache, False), snapshot)
            (snapshot / "model.safetensors").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "offline"):
                run.resolve_snapshot("Test/DenseQwen", "model", cache, True)

            def download(**kwargs):
                self.assertNotIn("revision", kwargs)  # Preserve normal main/ref semantics.
                self.assertEqual(kwargs["cache_dir"], str(cache))
                if not kwargs.get("local_files_only"):
                    (snapshot / "model.safetensors").write_text("{}")
                return str(snapshot)

            with patch("huggingface_hub.snapshot_download", side_effect=download) as mocked:
                self.assertEqual(run.resolve_snapshot("Test/DenseQwen", "model", cache, False), snapshot)
                self.assertEqual(mocked.call_count, 2)
            (snapshot / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "a.safetensors", "b": "b.safetensors"}}))
            (snapshot / "a.safetensors").touch()
            with self.assertRaisesRegex(FileNotFoundError, "Incomplete model"):
                run.complete_input(snapshot, "model")

    def test_wikitext_complete_config_selection(self):
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp:
            root = Path(tmp)
            for config in ("wikitext-2-raw-v1", "wikitext-103-raw-v1"):
                path = root / config
                path.mkdir()
                for name in ("train-00000-of-00002.parquet", "validation-00000-of-00001.parquet"):
                    (path / name).touch()
            with patch("huggingface_hub.snapshot_download", return_value=str(root)) as download:
                with self.assertRaisesRegex(FileNotFoundError, "offline"):
                    run.resolve_snapshot("wikitext-2-raw-v1", "dataset", root / "cache", True)
                (root / "wikitext-2-raw-v1/train-00001-of-00002.parquet").touch()
                expected = root / "wikitext-2-raw-v1"
                self.assertEqual(run.resolve_snapshot("wikitext-2-raw-v1", "dataset", root / "cache", True), expected)
                self.assertEqual(download.call_args.kwargs["allow_patterns"], ["wikitext-2-raw-v1/train*.parquet", "wikitext-2-raw-v1/validation*.parquet"])
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                run.resolve_snapshot(tmp, "dataset", root / "cache", True)
            self.assertEqual(run.resolve_snapshot(str(expected), "dataset", root / "cache", True), expected)
            (expected / "validation-00000-of-00001.parquet").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "Missing validation"):
                run.resolve_snapshot(str(expected), "dataset", root / "cache", True)

    def test_controller_passes_resolved_paths_and_keeps_hub_cache(self):
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp:
            root = Path(tmp)
            model, data = root / "model", root / "data"
            model.mkdir()
            data.mkdir()
            env = dict(SLURM_JOB_ID="test", SLURM_JOB_NUM_NODES="1", HF_HUB_CACHE=str(root / "persistent"))
            temporary = os.environ["TMPDIR"]
            for index in range(2):
                out = root / f"output{index}"
                argv = ["run.py", "--output", str(out), "--upstream-soap", os.environ["UPSTREAM_SOAP"], "--model", "Test/DenseQwen", "--data", "wikitext-2-raw-v1"]
                with patch.dict(os.environ, env), patch.object(sys, "argv", argv):
                    with patch("run.resolve_snapshot", side_effect=[model, data]) as resolve, patch("run.subprocess.run") as launch, patch("run.plot"):
                        run.main()
                        self.assertEqual(resolve.call_count, 2)
                        self.assertEqual(launch.call_count, 4)
                        self.assertEqual(os.environ["HF_HUB_CACHE"], env["HF_HUB_CACHE"])
                        self.assertEqual(os.environ["TMPDIR"], temporary)
                        for call in launch.call_args_list:
                            command = call.args[0]
                            self.assertEqual(command[command.index("--model") + 1], str(model))
                            self.assertEqual(command[command.index("--data") + 1], str(data))
                            self.assertEqual(command[command.index("--output") + 1], str(out))
                            self.assertIn("--offline", command)

    def test_hub_default_environment_precedence(self):
        for values, expected in ((dict(HF_HUB_CACHE="/tmp/explicit", HF_HOME="/tmp/home"), "/tmp/explicit"),
                                 (dict(HF_HOME="/tmp/home"), "/tmp/home/hub"),
                                 (dict(XDG_CACHE_HOME="/tmp/xdg"), "/tmp/xdg/huggingface/hub")):
            env = {k: v for k, v in os.environ.items() if k not in ("HF_HUB_CACHE", "HF_HOME", "HUGGINGFACE_HUB_CACHE", "XDG_CACHE_HOME")}
            result = subprocess.check_output([sys.executable, "-B", "-c", "from huggingface_hub.constants import HF_HUB_CACHE; print(HF_HUB_CACHE)"], env=dict(env, **values), text=True)
            self.assertEqual(result.strip(), expected)

    def test_original_bootstrap_updates_and_fp64_retry_rejection(self):
        spec = importlib.util.spec_from_file_location("original_test", os.environ["UPSTREAM_SOAP"])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        w = torch.nn.Parameter(torch.arange(15).reshape(3, 5).float() / 20)
        a = SimpleNamespace(worker="original", upstream_soap=Path(os.environ["UPSTREAM_SOAP"]), lr=3e-4)
        opt = run.optimizer(a, w, w.shape, SimpleNamespace(size=1))
        initial = w.detach().clone()
        torch.manual_seed(711)
        with run.fp32_eigh():
            for i in range(13):
                w.grad = torch.randn_like(w)
                opt.step()
                self.assertEqual(opt.state[w]["step"], i)
                if i == 0:
                    torch.testing.assert_close(w, initial, rtol=0, atol=0)
                for key in ("GG", "Q"):
                    self.assertEqual([tuple(t.shape) for t in opt.state[w][key]], [(3, 3), (5, 5)])
        self.assertFalse(torch.equal(w, initial))
        with self.assertRaisesRegex(ValueError, "default max_precond_dim"):
            run.optimizer(a, w, (5120, 10001), SimpleNamespace(size=1))
        with patch("torch.linalg.eigh", side_effect=RuntimeError("injected FP32 failure")):
            with run.fp32_eigh(), self.assertRaisesRegex(RuntimeError, "FP64 retry forbidden"):
                opt.get_orthogonal_matrix([torch.eye(3)])

    def test_external_output_guard(self):
        with self.assertRaisesRegex(ValueError, "outside Git"):
            run.external(run.REPO / "generated")


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
