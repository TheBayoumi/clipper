#!/usr/bin/env bash
# Local pre-push gate.
#
# This is the same sequence .github/workflows/ci.yml runs, in the same order,
# against the working tree. A gate that is weaker than CI is not a gate, it is
# a rehearsal: the 212c405b CI failure happened because this tree was checked
# with `ruff format` alone and never with `ruff check` over the whole
# repository, so the first honest reading of the lint state was the CI run
# after the push.
#
# Usage:  bash tools/local_gate.sh [--with-tokenizer] [--stop-after N]
#
# --stop-after N runs steps 1..N and stops. It exists because the full suite
# takes several minutes, longer than some command time boxes: the fast steps and
# the suite can then be checked separately. A run that stops early is a partial
# read of the gate, not a pass.
#
# Steps, mirroring the `quality` job:
#   1  revision under test
#   2  ruff check .                      (CI: `ruff check .`)
#   3  ruff format --check .             (CI: `ruff format --check .`)
#   4  mypy                              (CI: `mypy`)
#   5  shadowed-definition check         (CI: inside the suite, see below)
#   6  integrity manifest check          (CI: inside the suite, see below)
#   7  Qwen tokenizer-only probe         (CI: network step, opt-in here)
#   8  node three.js + render measurement (CI: setup-node 22.12.0 + two commands)
#   9  pytest --collect-only             (CI: test count)
#  10  full suite with coverage         (CI: `pytest --junitxml=... --cov-report=json:...`)
#  11  package coverage floor 95        (CI: `coverage report --precision=2 --fail-under=95`)
#  12  GPU-driving script coverage 60.84 (CI: `coverage run --rcfile=.coveragerc.scripts ...`)
#
# Steps 5 and 6 are enforced by CI inside step 10, through
# tests/test_repository_integrity.py. They run here as their own steps first so
# a broken tree fails in seconds instead of after the full suite; they are an
# early read of the same checks, not a divergence from CI.
#
# What this gate cannot cover, and CI does:
#   - the 3.11 matrix leg; this venv is 3.12 only
#   - a clean-room install (`pip install -e ".[dev]"` plus the pinned
#     torch==2.6.0+cpu) on a fresh runner, so an undeclared dependency or a
#     version-resolution difference stays invisible here
#   - the network-dependent tokenizer probe unless run with --with-tokenizer
#   - the exact-checkout revision assertion (step 1 prints the SHA and refuses
#     a dirty tree instead, since there is no remote ref to compare against)
#
# Fail-fast, like CI: the first failing step stops the run.

set -uo pipefail

cd "$(dirname "$0")/.." || exit 1

# CI's `python` is the setup-python interpreter with the dev extra installed, and
# the child-process tests (tests/test_book_modal_cpu_launcher.py) invoke a bare
# `python` expecting exactly that. Put the venv first on PATH so a bare `python`
# here means the same thing it means on the runner. Without this the launcher
# test fails locally on a missing import and reads as a code defect.
export PATH="$PWD/.venv312/bin:$PATH"

PY=".venv312/bin/python"
RUFF=".venv312/bin/ruff"
MYPY=".venv312/bin/mypy"
COVERAGE=".venv312/bin/coverage"
WITH_TOKENIZER=0
STOP_AFTER=99
while [[ $# -gt 0 ]]; do
    case "$1" in
        --with-tokenizer) WITH_TOKENIZER=1; shift ;;
        --stop-after) STOP_AFTER="$2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

STEP=0
fail() {
    printf '\n[gate] FAILED at step %s: %s\n' "$STEP" "$1"
    exit 1
}
step() {
    STEP=$((STEP + 1))
    if [[ "$STEP" -gt "$STOP_AFTER" ]]; then
        printf '\n[gate] stopping before step %s (%s): --stop-after %s\n' "$STEP" "$1" "$STOP_AFTER"
        exit 0
    fi
    printf '\n[gate] step %s: %s\n' "$STEP" "$1"
}

step "revision under test"
git rev-parse HEAD || fail "git rev-parse"
if [[ -n "$(git status --porcelain)" ]]; then
    git status --porcelain
    fail "working tree is dirty; CI tests a committed tree, so commit or stash first"
fi
echo "[gate] tree clean"

step "ruff check . (whole repository)"
"$RUFF" check . || fail "ruff check ."

step "ruff format --check ."
"$RUFF" format --check . || fail "ruff format --check ."

step "mypy"
"$MYPY" || fail "mypy"

step "shadowed-definition check"
"$PY" tools/check_no_shadowed_definitions.py || fail "check_no_shadowed_definitions"

step "integrity manifest check"
"$PY" -m pytest -q -o addopts="" tests/test_repository_integrity.py \
    || fail "test_repository_integrity"

step "Qwen tokenizer-only probe"
if [[ "$WITH_TOKENIZER" == "1" ]]; then
    CLIPPER_TOKENIZER_ONLY_PROBE=1 HF_HUB_DISABLE_TELEMETRY=1 CUDA_VISIBLE_DEVICES=-1 \
        timeout --signal=TERM --kill-after=15s 6m \
        "$PY" -m pytest -q -s -o addopts="" tests/test_books_qwen_tokenizer_only.py \
        || fail "tokenizer-only probe"
else
    echo "[gate] skipped: network step, pass --with-tokenizer to run it"
fi

step "node three.js resolution and render measurement"
node -e "import('three').then(()=>{},()=>{console.error('three is required by the FP-51 measurement');process.exit(1)})" \
    || fail "three.js not importable (npm install --no-save three@0.169.0)"
node scripts/book_3d_measure_check.mjs || fail "scripts/book_3d_measure_check.mjs"

step "pytest --collect-only"
"$PY" -m pytest --collect-only -q -o addopts="" 2>&1 | tail -3

step "full suite with coverage"
rm -f /tmp/gate-junit.xml /tmp/gate-coverage.json
"$PY" -m pytest --junitxml=/tmp/gate-junit.xml --cov-report=json:/tmp/gate-coverage.json \
    || fail "pytest"

step "package coverage floor 95 (unrounded to 2 decimals)"
"$COVERAGE" report --precision=2 --fail-under=95 || fail "package coverage floor"

step "GPU-driving script coverage floor 60.84"
"$COVERAGE" run --rcfile=.coveragerc.scripts -m pytest -q -o addopts="" \
    tests/test_modal_qwen_cache_dispatch.py \
    tests/test_modal_wan_request_contract.py \
    tests/test_modal_endpoint_identity_contract.py \
    tests/test_modal_endpoint_bootstrap.py \
    tests/test_wan_shot_contract.py \
    tests/test_wan_keyframe_contract.py \
    tests/test_book_assembly_trust_boundary.py \
    || fail "script coverage run"
"$COVERAGE" report --rcfile=.coveragerc.scripts --fail-under=60.84 || fail "script coverage floor"

printf '\n[gate] all %s steps passed\n' "$STEP"
