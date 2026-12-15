"""code/scripts/container_smoke.sh against stand-in `docker` and `tt-model` commands that record their calls: the script
stops only a container it started, never one that was running under the same name before it."""

import json
import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "container_smoke.sh"
BASH = subprocess.run(["bash", "-c", "echo ${BASH_VERSINFO[0]}${BASH_VERSINFO[1]}"], capture_output=True, text=True)
pytestmark = pytest.mark.skipif(int(BASH.stdout.strip() or 0) < 44, reason="the script needs bash >= 4.4")


def fake(bin_dir: Path, name: str, body: str) -> None:
    p = bin_dir / name
    p.write_text(f"#!/usr/bin/env bash\necho \"{name} $*\" >> \"$CALLS\"\n{body}\n")
    p.chmod(0o755)


def run(tmp_path: Path, container_exists: bool, serve_rc: int) -> tuple[int, list[str]]:
    staged, bin_dir, calls = tmp_path / "pkg", tmp_path / "bin", tmp_path / "calls.log"
    staged.mkdir()
    bin_dir.mkdir()
    (staged / "tt_kernel_manifest.json").write_text(json.dumps(
        {"name": "midnight-p150", "container": {"default_profile": "fast", "serve_profiles": [{"name": "fast"}]}}))
    calls.write_text("")
    fake(bin_dir, "docker", f'[ "$1" = inspect ] && exit {0 if container_exists else 1}\nexit 0')
    fake(bin_dir, "tt-model", f'[ "$1" = serve ] && exit {serve_rc}\nexit 0')
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "CALLS": str(calls)}
    r = subprocess.run(["bash", str(SCRIPT), str(staged), "29999", "--log-dir", str(tmp_path / "logs")], env=env,
                       capture_output=True, text=True, timeout=60)
    return r.returncode, calls.read_text().splitlines()


def test_a_container_already_running_under_the_name_is_left_alone(tmp_path):
    rc, calls = run(tmp_path, container_exists=True, serve_rc=0)
    assert rc != 0
    touched = ("tt-model serve", "tt-model stop", "docker logs", "docker stop")
    assert not [c for c in calls if c.startswith(touched)], calls


def test_a_container_it_served_is_stopped(tmp_path):
    rc, calls = run(tmp_path, container_exists=False, serve_rc=1)
    assert rc == 1
    assert any(c.startswith("tt-model serve") for c in calls) and any(c.startswith("tt-model stop") for c in calls)
