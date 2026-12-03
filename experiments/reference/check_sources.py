"""Check initialized, clean upstream submodules against their recorded pins."""
import json
from pathlib import Path
import subprocess


def main():
    reference = Path(__file__).resolve().parent
    repo = reference.parents[1]

    for source in json.loads((reference / "sources.json").read_text()):
        path = reference / source["directory"]
        name = path.relative_to(repo).as_posix()
        assert (path / ".git").is_file(), f"Initialize {name}: git submodule update --init --recursive"

        head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        url = subprocess.check_output(["git", "-C", str(path), "remote", "get-url", "origin"], text=True).strip()
        configured_url = subprocess.check_output(
            ["git", "config", "-f", str(repo / ".gitmodules"), "--get", f"submodule.{name}.url"], text=True).strip()
        entry = subprocess.check_output(["git", "-C", str(repo), "ls-files", "--stage", "--", name], text=True).split()

        assert entry[:3] == ["160000", source["revision"], "0"], f"Wrong parent gitlink: {name}"
        assert head == source["revision"], f"Wrong checked-out revision: {name}"
        assert url == configured_url == source["origin"], f"Wrong upstream URL: {name}"
        assert not subprocess.check_output(
            ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=normal"]), f"Dirty upstream: {name}"
        assert (path / source["license"]).is_file(), f"Missing upstream license: {name}"
        print(f"PASS {name} {head} {url}", flush=True)


if __name__ == "__main__":
    main()
