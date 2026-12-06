"""Build and push the Duck fork notebook from version-controlled hook files.

The Duck notebook is upstream infrastructure we do not edit; all of our
changes live in its single customization cell. This script splices
`duck/hook_base.py` + `duck/hook_scheduler.py` into that cell so our work
lives in git instead of only inside a Kaggle kernel.

    python scripts/build_duck.py            # build only, prints a summary
    python scripts/build_duck.py --push     # build and push to Kaggle

A push starts a *dry run* (25 public games, ~2h13m) unless the kernel is
submitted to the competition, so it costs no daily submission.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DUCK = ROOT / "duck"
NB_DIR = Path("/tmp/claude-1000/-home-dev-arc-prize-2026/"
              "20c9559d-f434-41ea-800c-ac091b6a0bb7/scratchpad/duck-fork")
KERNEL = "devrajsinghk/duck-harness-fork"
MARKER = "_AGI8_DIRECTIONS"   # identifies the customization cell


def notebook_path() -> Path:
    nbs = sorted(NB_DIR.glob("*.ipynb"))
    if not nbs:
        raise SystemExit(
            f"No notebook in {NB_DIR}. Pull it first:\n"
            f"  cd {NB_DIR} && KAGGLE_API_TOKEN=$(cat {ROOT}/.kaggle/access_token) "
            f"{ROOT}/.venv/bin/kaggle kernels pull {KERNEL} -m")
    return nbs[0]


def build() -> tuple[Path, str]:
    base = (DUCK / "hook_base.py").read_text()
    extra = (DUCK / "hook_scheduler.py").read_text()
    cell = base.rstrip() + "\n" + extra

    nb_path = notebook_path()
    nb = json.loads(nb_path.read_text())
    target = None
    for i, c in enumerate(nb["cells"]):
        src = c["source"]
        src = "".join(src) if isinstance(src, list) else src
        if c["cell_type"] == "code" and (MARKER in src or "Customization hook" in src):
            target = i
            break
    if target is None:
        raise SystemExit(f"Could not find the customization cell in {nb_path}")

    nb["cells"][target]["source"] = cell
    nb_path.write_text(json.dumps(nb, indent=1))
    return nb_path, cell


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--push", action="store_true",
                    help="push to Kaggle (starts a free dry run)")
    args = ap.parse_args()

    # The scheduler's own property test must pass before we ship it.
    subprocess.run([str(ROOT / ".venv/bin/python"), str(DUCK / "scheduler.py")],
                   check=True)

    nb_path, cell = build()
    print(f"[build_duck] spliced {len(cell)} chars into {nb_path.name}")
    compile(cell, "hook_cell", "exec")     # syntax gate
    print("[build_duck] hook cell compiles")

    if not args.push:
        print("[build_duck] not pushing (pass --push)")
        return 0

    token = (ROOT / ".kaggle/access_token").read_text().strip()
    out = subprocess.run(
        [str(ROOT / ".venv/bin/kaggle"), "kernels", "push", "-p", str(nb_path.parent)],
        env={"KAGGLE_API_TOKEN": token, "PATH": "/usr/bin:/bin"},
        capture_output=True, text=True)
    print(out.stdout.strip() or out.stderr.strip())
    return out.returncode


if __name__ == "__main__":
    raise SystemExit(main())
