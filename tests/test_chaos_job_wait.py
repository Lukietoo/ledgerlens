"""Regression for the Job controller not creating its Pod synchronously."""

import os
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def fake_kubectl(tmp_path):
    commands = tmp_path / "commands"
    script = tmp_path / "kubectl"
    script.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
echo "$*" >> "$COMMANDS"
case "$*" in
  *"get job chaos-load"*) printf 'new-job-uid';;
  *"get pods -l batch.kubernetes.io/controller-uid=new-job-uid"*)
    count=$(grep -c 'get pods' "$COMMANDS")
    if ((count >= APPEARS_AT)); then printf 'pod/chaos-new\n'; fi;;
  *"wait --for=condition=ready pod/chaos-new --timeout=120s"*)
    exit "$WAIT_CODE";;
  *) exit 99;;
esac
"""
    )
    script.chmod(0o755)
    sleep = tmp_path / "sleep"
    sleep.write_text("#!/bin/sh\nexit 0\n")
    sleep.chmod(0o755)
    return tmp_path, commands


def run_wait(fake_kubectl, appears_at, wait_code=0):
    directory, commands = fake_kubectl
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["bash", str(root / "deploy" / "wait-job-pod.sh"), "ledgerlens", "chaos-load", "4"],
        env={
            **os.environ,
            "PATH": f"{directory}:{os.environ['PATH']}",
            "COMMANDS": str(commands),
            "APPEARS_AT": str(appears_at),
            "WAIT_CODE": str(wait_code),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    return result, commands.read_text()


def test_delayed_pod_discovery_before_ready(fake_kubectl):
    result, commands = run_wait(fake_kubectl, appears_at=3)
    assert result.returncode == 0
    assert commands.count("get pods") == 3
    assert commands.strip().endswith("wait --for=condition=ready pod/chaos-new --timeout=120s")


def test_missing_pod_times_out_without_starting_chaos(fake_kubectl):
    result, commands = run_wait(fake_kubectl, appears_at=99)
    assert result.returncode != 0
    assert "none" in result.stderr
    assert commands.count("get pods") == 4
    assert " wait " not in commands


def test_readiness_failure_is_not_swallowed(fake_kubectl):
    result, commands = run_wait(fake_kubectl, appears_at=1, wait_code=17)
    assert result.returncode == 17
    assert commands.count("get pods") == 1
    assert " wait " in commands
