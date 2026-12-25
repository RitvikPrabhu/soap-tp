#!/usr/bin/env python3
"""Plan official Qwen3.8 and WikiText snapshots; download only by explicit request."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request


HUB = "https://huggingface.co"
BASELINE = ["Qwen/Qwen3.8-" + name for name in (
    "27B", "27B-FP8", "2.4T-A95B", "2.4T-A95B-FP8", "Flash-Next", "Flash-Next-FP8")]
REPO = Path(__file__).resolve().parent.parent


class PlanError(Exception):
    pass


def safe_file(name):
    if not isinstance(name, str) or not name or any(c in name for c in "\\*?[]"):
        raise PlanError("Invalid repository file path")
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or str(path) != name:
        raise PlanError("Unsafe repository file path")
    return name


def external(path):
    path = Path(path).expanduser().resolve()
    if path == REPO or REPO in path.parents:
        raise PlanError("Storage/cache/manifest must be outside this repository")
    for parent in (path, *path.parents):
        if (parent / ".git").exists():
            raise PlanError("Storage/cache/manifest must be outside every Git checkout")
    return path


class Hub:
    def __init__(self, token):
        self.token = token

    def get(self, url):
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme != "https" or parsed.netloc != "huggingface.co":
            raise PlanError("Refusing a metadata pagination URL outside Hugging Face")
        headers = {"User-Agent": "qwen38-snapshot-planner/1"}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=60
            ) as response:
                return json.load(response), response.headers.get("Link", "")
        except urllib.error.HTTPError as exc:
            # Never echo credential-bearing requests, headers or response bodies.
            raise PlanError("HF metadata HTTP " + str(exc.code)) from None
        except (OSError, ValueError) as exc:
            raise PlanError("HF metadata failed: " + type(exc).__name__) from None

    def discover(self):
        url = HUB + "/api/models?author=Qwen&limit=100"
        models, seen = set(), set()
        while url:
            if url in seen:
                raise PlanError("Incomplete discovery: repeated pagination URL")
            seen.add(url)
            page, links = self.get(url)
            if not isinstance(page, list):
                raise PlanError("Incomplete discovery: expected a model list")
            for model in page:
                name = model["id"]
                owner, _, repo = name.partition("/")
                if owner == "Qwen" and repo.startswith("Qwen3.8-"):
                    models.add(name)
            matches = re.findall(r'<([^>]+)>;\s*rel="next"', links)
            if 'rel="next"' in links and len(matches) != 1:
                raise PlanError("Incomplete discovery: malformed pagination")
            url = matches[0] if matches else None
        return sorted(models), len(seen)

    def info(self, kind, repo):
        data, _ = self.get(HUB + "/api/" + kind + "/" + repo + "?blobs=true")
        revision = data.get("sha", "")
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise PlanError("Missing immutable commit for " + repo)
        if data.get("id") != repo:
            raise PlanError("Metadata repository identity mismatch for " + repo)
        return data

    def index(self, repo, revision, name):
        return self.get(HUB + "/" + repo + "/resolve/" + revision + "/" +
                        urllib.parse.quote(name, safe="/"))[0]


def is_weight(name):
    return name.lower().endswith((".safetensors", ".bin", ".pt", ".pth", ".gguf", ".onnx", ".h5"))


def config_file(name):
    base = PurePosixPath(name).name
    return (base.endswith("config.json") or base.startswith((
        "tokenizer", "vocab", "merges", "special_tokens", "added_tokens", "chat_template"))
        or base in ("sentencepiece.bpe.model", "spiece.model") or base.endswith(".py")) and not is_weight(name)


def file_record(item):
    return {"path": safe_file(item["rfilename"]), "size": item.get("size"),
            "sha256": item.get("lfs", {}).get("sha256"), "blob_id": item.get("blobId")}


def index_references(data):
    weights = data.get("weight_map")
    if not isinstance(weights, dict) or not weights:
        raise PlanError("Shard index has no weight_map")
    return sorted({safe_file(name) for name in weights.values()})


def plan_repo(hub, kind, repo, configs_only=False, config=None):
    info = hub.info(kind, repo)
    entry = {"repo": repo, "kind": kind, "revision": info["sha"],
             "gated": info.get("gated", False), "files": [], "indices": {},
             "validation": "not_downloaded", "errors": []}
    if info.get("gated") or info.get("disabled") or info.get("private"):
        entry["errors"].append("Gated/private/disabled repository; access is not established")
    files = [file_record(item) for item in info.get("siblings", [])]
    if kind == "datasets":
        entry["config"] = config
        for split in ("train", "validation", "test"):
            selected = [f for f in files if re.fullmatch(
                re.escape(config) + "/" + split + r"-\d+-of-\d+\.parquet", f["path"])]
            if not selected:
                entry["errors"].append("Missing Parquet split: " + split)
            else:
                numbers = [re.search(r"-(\d+)-of-(\d+)\.parquet$", f["path"]).groups() for f in selected]
                total = int(numbers[0][1])
                if any(int(n) != total for _, n in numbers) or sorted(int(i) for i, _ in numbers) != list(range(total)):
                    entry["errors"].append("Incomplete Parquet shards: " + split)
            entry["files"].extend(selected)
    else:
        entry["configs_only"] = configs_only
        entry["files"] = [f for f in files if config_file(f["path"])] if configs_only else files
        names = {f["path"] for f in entry["files"]}
        if "config.json" not in names or not any(PurePosixPath(n).name.startswith("tokenizer") for n in names):
            entry["errors"].append("Missing model config or tokenizer metadata")
        if not configs_only:
            if not any(is_weight(n) for n in names):
                entry["errors"].append("Missing weights")
            for name in names:
                shard = re.fullmatch(r"(.+)-(\d+)-of-(\d+)(\.(?:safetensors|bin))", name)
                if shard:
                    prefix, number, total, extension = shard.groups()
                    expected = {prefix + "-" + str(i).zfill(len(number)) + "-of-" + total + extension
                                for i in range(1, int(total) + 1)}
                    if not expected <= names:
                        entry["errors"].append("Incomplete numbered weight shards: " + prefix)
                        break
            for name in sorted(names):
                if name.endswith(".index.json"):
                    try:
                        refs = index_references(hub.index(repo, info["sha"], name))
                        entry["indices"][name] = refs
                        if not set(refs) <= names:
                            entry["errors"].append("Missing referenced shards in " + name)
                    except PlanError as exc:
                        entry["errors"].append(str(exc))
    if not entry["files"]:
        entry["errors"].append("No selected files")
    entry["weight_files"] = sum(is_weight(f["path"]) for f in entry["files"])
    return entry


def make_plan(hub, args):
    plan = {"schema": 1, "mode": "download" if args.download else "dry_run",
            "selection": {"all": args.all, "models": args.models, "data": args.data or args.all,
                          "configs_only": args.configs_only, "config": args.config},
            "discovery": {"status": "not_requested"}, "baseline": {}, "repositories": [], "errors": []}
    ids = []
    if args.all or args.models:
        try:
            ids, pages = hub.discover()
            plan["discovery"] = {"status": "complete", "pages": pages, "models": ids.copy()}
        except (PlanError, KeyError, TypeError) as exc:
            plan["discovery"] = {"status": "incomplete"}
            plan["errors"].append("Incomplete discovery: " + str(exc))
        # Verify baseline metadata even when an ID was absent from the listing.
        for repo in sorted(set(ids) | set(BASELINE)):
            try:
                entry = plan_repo(hub, "models", repo, args.configs_only)
                plan["baseline"][repo] = {"status": "blocked" if entry["errors"] else "available",
                                          "errors": entry["errors"], "revision": entry["revision"]}
                if args.all or repo in args.models:
                    plan["repositories"].append(entry)
            except PlanError as exc:
                plan["baseline"][repo] = {"status": "unavailable_or_inaccessible", "error": str(exc)}
                if args.all or repo in args.models:
                    plan["errors"].append(repo + ": " + str(exc))
        for repo in args.models:
            if repo not in plan["baseline"]:
                # Explicit IDs outside discovery still require live exact metadata.
                try:
                    plan["repositories"].append(plan_repo(hub, "models", repo, args.configs_only))
                except PlanError as exc:
                    plan["errors"].append(repo + ": " + str(exc))
    if args.all or args.data:
        try:
            plan["repositories"].append(plan_repo(hub, "datasets", "Salesforce/wikitext", config=args.config))
        except PlanError as exc:
            plan["errors"].append("Salesforce/wikitext: " + str(exc))
    for entry in plan["repositories"]:
        plan["errors"].extend(entry["repo"] + ": " + error for error in entry["errors"])
    files = [f for entry in plan["repositories"] for f in entry["files"]]
    plan["storage"] = {"known_bytes": sum(f["size"] for f in files if f["size"] is not None),
                       "unknown_size_files": sum(f["size"] is None for f in files)}
    return plan


def validate(entry, directory):
    if entry.get("configs_only") and any(is_weight(p.name) for p in directory.rglob("*") if p.is_file()):
        raise PlanError("Config-only directory contains weights")
    names = {f["path"] for f in entry["files"]}
    for item in entry["files"]:
        file = directory / item["path"]
        if not file.is_file() or file.is_symlink():
            raise PlanError("Missing file or unexpected symlink: " + item["path"])
        if item["size"] is not None and file.stat().st_size != item["size"]:
            raise PlanError("Size mismatch: " + item["path"])
        sha = hashlib.sha256() if item["sha256"] else hashlib.sha1()
        if not item["sha256"]:
            sha.update(("blob " + str(file.stat().st_size) + "\0").encode())
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                sha.update(block)
        expected = item["sha256"] or item["blob_id"]
        if not expected or sha.hexdigest() != expected:
            raise PlanError("Hash mismatch or missing hash: " + item["path"])
    for name, refs in entry["indices"].items():
        actual = index_references(json.loads((directory / name).read_text()))
        if actual != refs or not set(actual) <= names:
            raise PlanError("Shard index references differ: " + name)


def download(plan, destination, cache, token):
    # Set explicit external caches before importing the optional download library.
    for key, value in {"HF_HOME": cache / "home", "HF_HUB_CACHE": cache / "hub",
                       "HF_XET_CACHE": cache / "xet"}.items():
        os.environ[key] = str(value)
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    from huggingface_hub import snapshot_download
    for entry in plan["repositories"]:
        suffix = "-configs" if entry.get("configs_only") else ""
        directory = external(destination / entry["kind"] / entry["repo"].replace("/", "--") / (entry["revision"] + suffix))
        entry["directory"] = str(directory)
        # Immutable revision directories prevent mixing updates to remote main.
        # Hub snapshots automatically reuse complete files and resume partial blobs.
        try:
            for root in (directory, cache):
                if root.exists() and any(p.is_symlink() for p in root.rglob("*")):
                    raise PlanError("Existing storage/cache contains symlinks")
            for name in ("home", "hub", "xet"):
                external(cache / name)
            snapshot_download(repo_id=entry["repo"], repo_type="dataset" if entry["kind"] == "datasets" else "model",
                              revision=entry["revision"], allow_patterns=[f["path"] for f in entry["files"]],
                              local_dir=str(directory), cache_dir=str(cache / "hub"), token=token or False,
                              max_workers=4, endpoint=HUB)
            validate(entry, directory)
            entry["validation"] = "complete_hashes_and_indices_verified"
        except Exception as exc:
            entry["validation"] = "failed"
            # Library exceptions may contain auth/request details; never echo them.
            detail = str(exc) if isinstance(exc, PlanError) else type(exc).__name__
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status is not None:
                detail += " HTTP " + str(status)
            raise PlanError("Download/validation failed for " + entry["repo"] + ": " + detail) from None


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--all", action="store_true", help="All official Qwen3.8 releases plus WikiText")
    cli.add_argument("--models", nargs="+", default=[], metavar="ID", help="Exact Qwen/Qwen3.8-* model IDs")
    cli.add_argument("--data", action="store_true", help="Include WikiText train/validation/test Parquet")
    cli.add_argument("--config", default="wikitext-103-raw-v1", help="WikiText config directory")
    cli.add_argument("--configs-only", action="store_true", help="Model config/tokenizer/code only, no weights or weight indices")
    cli.add_argument("--download", action="store_true", help="Explicitly enable payload downloads (default: metadata-only)")
    cli.add_argument("--destination", type=Path, help="Explicit external storage root; required for downloads")
    cli.add_argument("--cache", type=Path, help="External cache, default DESTINATION/.cache")
    cli.add_argument("--manifest", type=Path, help="External JSON manifest; default DESTINATION/manifest.json or stdout only")
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    plan = None
    manifest = None
    try:
        if not (args.all or args.models or args.data):
            raise PlanError("Select --all, --models and/or --data")
        if args.all and args.models:
            raise PlanError("Use --all or --models, not both")
        if any(not re.fullmatch(r"Qwen/Qwen3\.8-[A-Za-z0-9._-]+", repo) for repo in args.models):
            raise PlanError("Model IDs must have exact owner Qwen and prefix Qwen3.8-")
        if not re.fullmatch(r"[A-Za-z0-9._-]+", args.config) or args.config in (".", ".."):
            raise PlanError("Invalid dataset config")
        if args.download and not args.destination:
            raise PlanError("--download requires explicit --destination outside repositories")
        destination = external(args.destination) if args.destination else None
        cache = external(args.cache) if args.cache else (external(destination / ".cache") if destination else None)
        manifest = external(args.manifest) if args.manifest else (external(destination / "manifest.json") if destination else None)
        token = os.environ.get("HF_TOKEN")
        if token is not None and (not token.strip() or any(c.isspace() for c in token)):
            raise PlanError("HF_TOKEN is empty or contains whitespace")
        plan = make_plan(Hub(token), args)
        if destination:
            parent = destination
            while not parent.exists():
                parent = parent.parent
            free = shutil.disk_usage(parent).free
            required = plan["storage"]["known_bytes"]
            plan["storage"].update({"destination": str(destination), "free_bytes": free,
                                    "fits_known_bytes": free >= required,
                                    "note": "Full selected size, not incremental; quota/native cache overhead not measured"})
            if args.download and (free < required or plan["storage"]["unknown_size_files"]):
                plan["errors"].append("Insufficient free space or unknown file sizes; payload download blocked")
        if args.download and not plan["errors"]:
            print("Pre-download metadata storage: " + json.dumps(plan["storage"]), file=sys.stderr, flush=True)
            download(plan, destination, cache, token)
        return 2 if plan["errors"] else 0
    except (PlanError, ImportError) as exc:
        message = str(exc) if isinstance(exc, PlanError) else "Install experiments/requirements.txt in an external environment"
        if plan is not None:
            plan["errors"].append(message)
        else:
            print("Error: " + message, file=sys.stderr)
        return 2
    finally:
        if plan is not None:
            text = json.dumps(plan, indent=2) + "\n"
            if manifest:
                manifest.parent.mkdir(parents=True, exist_ok=True)
                temporary = manifest.with_name(manifest.name + ".tmp")
                temporary.write_text(text)
                temporary.replace(manifest)
            print(text, end="")


if __name__ == "__main__":
    sys.exit(main())
