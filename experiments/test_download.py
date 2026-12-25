"""Offline public CLI tests. Set TMPDIR to a fresh directory outside Git checkouts."""

import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import urllib.error

import download as cli


SHA = "a" * 40
MODEL = "Qwen/Qwen3.8-27B"
FP8 = "Qwen/Qwen3.8-27B-FP8"
DATA = "Salesforce/wikitext"


def sibling(name, data=b"{}", lfs=False):
    value = {"rfilename": name, "size": len(data),
             "blobId": hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()}
    if lfs:
        value["lfs"] = {"sha256": hashlib.sha256(data).hexdigest()}
    return value


class FakeHub:
    def __init__(self):
        self.models = list(cli.BASELINE)
        self.info_data = {repo: {"id": repo, "sha": SHA, "gated": False, "siblings": [
            sibling("config.json"), sibling("tokenizer.json"), sibling("model.safetensors", lfs=True)]}
            for repo in self.models}
        self.info_data[DATA] = {"id": DATA, "sha": "b" * 40, "siblings": [
            sibling(config + "/" + name, b"parquet", True)
            for config in ("wikitext-103-raw-v1", "wikitext-2-raw-v1")
            for name in ("train-00000-of-00002.parquet", "train-00001-of-00002.parquet",
                         "validation-00000-of-00001.parquet", "test-00000-of-00001.parquet")]}
        self.indices = {}
        self.index_calls = []

    def discover(self):
        return self.models.copy(), 2

    def info(self, kind, repo):
        value = self.info_data.get(repo)
        if value is None:
            raise cli.PlanError("HF metadata HTTP 404")
        return copy.deepcopy(value)

    def index(self, repo, revision, name):
        self.index_calls.append((repo, revision, name))
        return self.indices[name]


class DownloaderTests(unittest.TestCase):
    def setUp(self):
        root = cli.external(os.environ["TMPDIR"])
        self.temp = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.hub = FakeHub()
        self.hub_patch = patch.object(cli, "Hub", return_value=self.hub)
        self.mock_hub = self.hub_patch.start()
        self.addCleanup(self.hub_patch.stop)
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(args))
        return code, json.loads(out.getvalue()) if out.getvalue() else None, err.getvalue()

    def test_discovery_exhausts_pages_exact_filter_and_extra_variant(self):
        self.hub_patch.stop()
        hub = cli.Hub(None)
        pages = [([{"id": MODEL}, {"id": "Other/Qwen3.8-27B"}, {"id": "Qwen/Qwen3.80-27B"}],
                  '<https://huggingface.co/api/models?cursor=next>; rel="next"'),
                 ([{"id": "Qwen/Qwen3.8-Flash-Next-FP8"}, {"id": "Qwen/Qwen3.8-New"}], "")]
        with patch.object(hub, "get", side_effect=pages) as get:
            models, count = hub.discover()
        self.assertEqual(count, 2)
        self.assertEqual(get.call_count, 2)
        self.assertEqual(models, sorted([MODEL, "Qwen/Qwen3.8-Flash-Next-FP8", "Qwen/Qwen3.8-New"]))

    def test_pagination_loop_and_failure_never_claim_all(self):
        self.hub_patch.stop()
        hub = cli.Hub(None)
        url = cli.HUB + "/api/models?author=Qwen&limit=100"
        with patch.object(hub, "get", return_value=([], '<' + url + '>; rel="next"')):
            with self.assertRaises(cli.PlanError):
                hub.discover()
        self.hub_patch.start()
        with patch.object(self.hub, "discover", side_effect=cli.PlanError("HTTP 429")):
            code, plan, _ = self.run_cli("--all")
        self.assertEqual(code, 2)
        self.assertEqual(plan["discovery"]["status"], "incomplete")

    def test_all_includes_extra_release_and_data(self):
        extra = "Qwen/Qwen3.8-New"
        self.hub.models.append(extra)
        self.hub.info_data[extra] = {**self.hub.info_data[MODEL], "id": extra}
        code, plan, _ = self.run_cli("--all")
        self.assertEqual(code, 0)
        self.assertEqual(len(plan["repositories"]), 8)
        self.assertIn(extra, [r["repo"] for r in plan["repositories"]])

    def test_66_unconventional_fp8_weights_even_if_index_omits_ancillary(self):
        names = ["layers-" + str(i) + ".safetensors" for i in range(64)] + ["outside.safetensors", "mtp.safetensors"]
        self.hub.info_data[FP8]["siblings"] = [sibling("config.json"), sibling("tokenizer.json")]
        self.hub.info_data[FP8]["siblings"] += [sibling(n, lfs=True) for n in names]
        self.hub.info_data[FP8]["siblings"].append(sibling("model.safetensors.index.json"))
        self.hub.indices["model.safetensors.index.json"] = {"weight_map": {"tensor": names[0]}}
        code, plan, _ = self.run_cli("--models", FP8)
        self.assertEqual(code, 0)
        entry = plan["repositories"][0]
        self.assertEqual(entry["weight_files"], 66)
        self.assertEqual({f["path"] for f in entry["files"] if cli.is_weight(f["path"])}, set(names))
        self.hub.index_calls.clear()
        code, plan, _ = self.run_cli("--models", FP8, "--configs-only")
        self.assertEqual(code, 0)
        self.assertEqual([f["path"] for f in plan["repositories"][0]["files"]], ["config.json", "tokenizer.json"])
        self.assertEqual(plan["repositories"][0]["weight_files"], 0)
        self.assertEqual(self.hub.index_calls, [])

    def test_missing_weights_and_inaccessible_baseline_are_reported(self):
        self.hub.info_data[MODEL]["siblings"].pop()
        del self.hub.info_data[FP8]
        code, plan, _ = self.run_cli("--all")
        self.assertEqual(code, 2)
        self.assertEqual(plan["baseline"][FP8]["status"], "unavailable_or_inaccessible")
        self.assertTrue(any("Missing weights" in e for e in plan["errors"]))

    def test_unlisted_explicit_id_is_verified_not_assumed(self):
        code, plan, _ = self.run_cli("--models", "Qwen/Qwen3.8-NotPublished")
        self.assertEqual(code, 2)
        self.assertEqual(plan["repositories"], [])
        self.assertIn("404", plan["errors"][0])

    def test_gated_repository_blocks_payloads(self):
        self.hub.info_data[MODEL]["gated"] = "auto"
        with patch.object(cli, "download") as download:
            code, plan, _ = self.run_cli("--models", MODEL, "--download", "--destination", str(self.root))
        self.assertEqual(code, 2)
        self.assertIn("Gated", plan["errors"][0])
        download.assert_not_called()

    def test_missing_index_shard_blocks_plan(self):
        self.hub.info_data[MODEL]["siblings"].append(sibling("model.safetensors.index.json"))
        self.hub.indices["model.safetensors.index.json"] = {"weight_map": {"x": "absent.safetensors"}}
        code, plan, _ = self.run_cli("--models", MODEL)
        self.assertEqual(code, 2)
        self.assertTrue(any("Missing referenced shards" in e for e in plan["errors"]))

    def test_missing_numbered_weight_shard_without_index_blocks_plan(self):
        self.hub.info_data[MODEL]["siblings"][-1] = sibling("model-00001-of-00002.safetensors", lfs=True)
        code, plan, _ = self.run_cli("--models", MODEL)
        self.assertEqual(code, 2)
        self.assertTrue(any("Incomplete numbered weight shards" in e for e in plan["errors"]))

    def test_subset_plus_four_dataset_files_and_alternate_config(self):
        code, plan, _ = self.run_cli("--models", MODEL, "--data")
        self.assertEqual(code, 0)
        self.assertEqual([r["repo"] for r in plan["repositories"]], [MODEL, DATA])
        expected = {"wikitext-103-raw-v1/" + name for name in (
            "train-00000-of-00002.parquet", "train-00001-of-00002.parquet",
            "validation-00000-of-00001.parquet", "test-00000-of-00001.parquet")}
        self.assertEqual({f["path"] for f in plan["repositories"][1]["files"]}, expected)
        code, plan, _ = self.run_cli("--data", "--config", "wikitext-2-raw-v1")
        self.assertEqual(code, 0)
        self.assertEqual(plan["discovery"]["status"], "not_requested")
        self.assertEqual(len(plan["repositories"]), 1)
        self.assertTrue(all(f["path"].startswith("wikitext-2-raw-v1/") for f in plan["repositories"][0]["files"]))

    def test_missing_split_or_incomplete_dataset_shards_fails(self):
        for name in ("test-00000-of-00001.parquet", "train-00001-of-00002.parquet"):
            with self.subTest(name=name):
                original = self.hub.info_data[DATA]["siblings"]
                self.hub.info_data[DATA]["siblings"] = [f for f in original if not f["rfilename"].endswith(name)]
                code, plan, _ = self.run_cli("--data")
                self.assertEqual(code, 2)
                self.assertTrue(plan["errors"])
                self.hub.info_data[DATA]["siblings"] = original

    def test_dry_run_never_invokes_download_and_writes_external_manifest(self):
        manifest = self.root / "plan.json"
        with patch.object(cli, "download") as download:
            code, plan, _ = self.run_cli("--all", "--manifest", str(manifest))
        self.assertEqual(code, 0)
        download.assert_not_called()
        self.assertEqual(json.loads(manifest.read_text()), plan)
        self.assertEqual(plan["mode"], "dry_run")
        self.assertTrue(all(r["revision"] in (SHA, "b" * 40) and r["validation"] == "not_downloaded" for r in plan["repositories"]))

    def test_paths_and_explicit_download_requirement_fail_before_network(self):
        other_repo = self.root / "checkout"
        other_repo.mkdir()
        (other_repo / ".git").write_text("gitdir: elsewhere")
        link = self.root / "link"
        link.symlink_to(cli.REPO, target_is_directory=True)
        cases = [("--download",), ("--destination", str(cli.REPO / "payload")),
                 ("--cache", str(cli.REPO / "cache")), ("--manifest", str(cli.REPO / "manifest.json")),
                 ("--destination", str(other_repo / "payload")), ("--destination", str(link / "payload"))]
        with patch.object(self.hub, "discover") as discover:
            for args in cases:
                with self.subTest(args=args):
                    self.assertEqual(self.run_cli("--all", *args)[0], 2)
            discover.assert_not_called()

    def test_storage_low_or_unknown_blocks_download(self):
        for unknown, free in ((False, 1), (True, 10000)):
            with self.subTest(unknown=unknown):
                if unknown:
                    self.hub.info_data[MODEL]["siblings"][0].pop("size")
                with patch.object(cli.shutil, "disk_usage", return_value=types.SimpleNamespace(free=free)), patch.object(cli, "download") as download:
                    code, plan, _ = self.run_cli("--models", MODEL, "--download", "--destination", str(self.root))
                self.assertEqual(code, 2)
                self.assertIn("space or unknown", plan["errors"][-1])
                self.assertEqual(plan["storage"]["unknown_size_files"], int(unknown))
                download.assert_not_called()

    def test_credentials_env_only_and_invalid_token_not_printed(self):
        for token in ("", "private secret"):
            with patch.dict(os.environ, {"HF_TOKEN": token}):
                code, plan, error = self.run_cli("--all")
            self.assertEqual(code, 2)
            self.assertIsNone(plan)
            self.assertNotIn("private secret", error)
        with patch.dict(os.environ, {"HF_TOKEN": "test_secret"}):
            self.run_cli("--data")
        self.mock_hub.assert_called_with("test_secret")

    def test_live_client_uses_no_saved_credentials_and_sanitizes_http_errors(self):
        self.hub_patch.stop()
        client = cli.Hub(None)
        error = urllib.error.HTTPError(cli.HUB, 401, "secret detail", {}, None)
        with patch.object(cli.urllib.request, "urlopen", side_effect=error) as open_url:
            with self.assertRaisesRegex(cli.PlanError, "^HF metadata HTTP 401$"):
                client.get(cli.HUB + "/api/models")
        self.assertNotIn("Authorization", open_url.call_args.args[0].headers)
        with self.assertRaises(cli.PlanError):
            client.get("https://untrusted.example/api/models")

    def test_bad_revision_or_identity_rejected(self):
        self.hub_patch.stop()
        client = cli.Hub(None)
        for info in ({"id": MODEL, "sha": "main"}, {"id": "Other/repo", "sha": SHA}):
            with patch.object(client, "get", return_value=(info, "")):
                with self.assertRaises(cli.PlanError):
                    client.info("models", MODEL)

    def test_resumable_snapshot_arguments_validation_and_revision_isolation(self):
        calls = []

        def snapshot(**kwargs):
            calls.append(kwargs)
            directory = Path(kwargs["local_dir"])
            directory.mkdir(parents=True, exist_ok=True)
            for name in kwargs["allow_patterns"]:
                path = directory / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"{}")

        module = types.SimpleNamespace(snapshot_download=snapshot)
        with patch.dict(sys.modules, {"huggingface_hub": module}):
            for _ in range(2):
                code, plan, _ = self.run_cli("--models", MODEL, "--download", "--destination", str(self.root))
                self.assertEqual(code, 0)
                self.assertEqual(plan["repositories"][0]["validation"], "complete_hashes_and_indices_verified")
            code, _, _ = self.run_cli("--models", MODEL, "--configs-only", "--download", "--destination", str(self.root))
            self.assertEqual(code, 0)
            self.hub.info_data[MODEL]["sha"] = "c" * 40
            code, _, _ = self.run_cli("--models", MODEL, "--download", "--destination", str(self.root))
            self.assertEqual(code, 0)
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(calls[0]["revision"], SHA)
        self.assertIs(calls[0]["token"], False)
        self.assertNotEqual(calls[0]["local_dir"], calls[2]["local_dir"])
        self.assertNotEqual(calls[0]["local_dir"], calls[3]["local_dir"])
        self.assertEqual(calls[2]["allow_patterns"], ["config.json", "tokenizer.json"])

    def test_download_failure_saved_and_secret_not_echoed(self):
        module = types.SimpleNamespace(snapshot_download=lambda **kw: (_ for _ in ()).throw(RuntimeError("SECRET_TOKEN")))
        with patch.dict(sys.modules, {"huggingface_hub": module}):
            code, plan, error = self.run_cli("--models", MODEL, "--download", "--destination", str(self.root))
        self.assertEqual(code, 2)
        self.assertEqual(plan["repositories"][0]["validation"], "failed")
        self.assertNotIn("SECRET_TOKEN", json.dumps(plan) + error)
        self.assertEqual(json.loads((self.root / "manifest.json").read_text()), plan)

    def test_config_validation_rejects_existing_weights(self):
        entry = cli.plan_repo(self.hub, "models", MODEL, configs_only=True)
        for f in entry["files"]:
            (self.root / f["path"]).write_bytes(b"{}")
        (self.root / "mtp.safetensors").write_bytes(b"unexpected")
        with self.assertRaisesRegex(cli.PlanError, "contains weights"):
            cli.validate(entry, self.root)

    def test_corruption_missing_files_and_symlinks_fail_validation(self):
        entry = cli.plan_repo(self.hub, "models", MODEL)
        for f in entry["files"]:
            (self.root / f["path"]).write_bytes(b"{}")
        cli.validate(entry, self.root)
        file = self.root / "model.safetensors"
        file.write_bytes(b"[]")
        with self.assertRaisesRegex(cli.PlanError, "Hash mismatch"):
            cli.validate(entry, self.root)
        file.unlink()
        with self.assertRaisesRegex(cli.PlanError, "Missing file"):
            cli.validate(entry, self.root)
        file.symlink_to(self.root / "config.json")
        with self.assertRaisesRegex(cli.PlanError, "symlink"):
            cli.validate(entry, self.root)

    def test_index_content_and_unsafe_paths_fail_validation(self):
        entry = {"files": [cli.file_record(sibling("index.json"))], "indices": {"index.json": ["expected.safetensors"]}}
        (self.root / "index.json").write_bytes(b"{}")
        with self.assertRaises(cli.PlanError):
            cli.validate(entry, self.root)
        for name in ("../escape", "/absolute", "dir/../escape", "dir//file", "weight*.bin"):
            with self.subTest(name=name), self.assertRaises(cli.PlanError):
                cli.safe_file(name)


if __name__ == "__main__":
    unittest.main()
