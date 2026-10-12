"""Fetch a small, reproducible set of public inference documentation."""

import json
import os
import subprocess
from pathlib import Path

REPOS = {
    "triton": (
        "https://github.com/triton-inference-server/server",
        "triton-inference-server/server",
        "docs",
    ),
    "tensorrt-llm": (
        "https://github.com/NVIDIA/TensorRT-LLM",
        "NVIDIA/TensorRT-LLM",
        "docs",
    ),
}
OUT = Path(__file__).resolve().parents[1] / "data" / "docs"


def run(*args: str, cwd: Path | None = None) -> str:
    env = os.environ.copy()
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    result = subprocess.run(
        args, cwd=cwd, check=True, text=True, capture_output=True, env=env
    )
    return result.stdout.strip()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    commits: dict[str, str] = {}
    for name, (url, github_repo, subdir) in REPOS.items():
        dest = OUT / name
        if not dest.exists():
            run(
                "git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                url, str(dest)
            )
        run(
            "git", "-c", "filter.lfs.process=", "-c",
            "filter.lfs.required=false", "-C", str(dest),
            "sparse-checkout", "set", subdir,
        )
        commits[name] = run("git", "-C", str(dest), "rev-parse", "HEAD")
        print(f"{name}: {commits[name]} ({github_repo}/{subdir})")
    (OUT / "SOURCES.json").write_text(
        json.dumps(commits, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
