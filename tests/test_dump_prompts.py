"""scripts/dump_prompts.py (spec §8 "Prompts committed"; blind review M6): <run>/prompts/ is
rendered from the code the episodes ran, matches the hashes in the run's trace meta, and is
deterministic. Only trace meta records are read."""

import gzip
import hashlib
import importlib.util
import json
import pathlib
import shutil
import subprocess

import pytest

pytest.importorskip("tau2")

from harness import tau2_adapter as t  # noqa: E402
from harness.episode import GREETING, task_ids  # noqa: E402
from harness.summarizer import prompt_path, prompt_sha256  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
# The script reads harness sources at the traces' commit, so it needs a git clone with history.
HAS_HISTORY = (
    subprocess.run(
        ["git", "cat-file", "-e", "5792e68^{commit}"], cwd=ROOT, capture_output=True
    ).returncode
    == 0
)
spec = importlib.util.spec_from_file_location("dump_prompts", ROOT / "scripts" / "dump_prompts.py")
dp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dp)

SEED1_DELTA = ROOT / "results" / "2026-11-24-core-qwen3.5-9b"
COMMITTED = sorted(p.parent for p in (ROOT / "results").glob("*/prompts/manifest.json"))


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def first_record(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.loads(f.readline())


@pytest.fixture(scope="module")
def small_run(tmp_path_factory):
    """A run folder holding two real traces (L0 and L3) of the seed-1 Delta run; only their
    meta records are read by the script."""
    if not HAS_HISTORY:
        pytest.skip("needs a git clone with history (not the zip)")
    run = tmp_path_factory.mktemp("run")
    (run / "episodes").mkdir()
    for pol in ("L0_r1.0", "L3_r0.3"):
        src = sorted((SEED1_DELTA / "episodes").glob(f"*_{pol}_s1.trace.jsonl.gz"))[0]
        shutil.copy(src, run / "episodes" / src.name)
    return run


@pytest.fixture(scope="module")
def dumped(small_run):
    assert dp.main(["--run", str(small_run)]) == 0
    out = small_run / "prompts"
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(out.iterdir())}


def test_writes_every_prompt_file(dumped):
    expected = (
        {f"agent_system.{d}.txt" for d in dp.DOMAINS}
        | {f"agent_tools.{d}.json" for d in dp.DOMAINS}
        | {f"user_simulator_system.example.{d}_{task_ids(d)[0]}.txt" for d in dp.DOMAINS}
        | {
            "greeting.txt",
            "user_simulator_system.template.txt",
            "summarize_L3.txt",
            "summarize_L4.txt",
            "summarizer_system.L3.txt",
            "summarizer_system.L4.txt",
            "summarizer_user.format.txt",
            "fixed_strings.json",
            "manifest.json",
        }
    )
    assert set(dumped) == expected


def test_agent_prompts_are_the_pinned_ones(dumped):
    for d in dp.DOMAINS:
        system, tools = (m["content"] for m in t.pinned_prompt_dicts(d))
        assert dumped[f"agent_system.{d}.txt"] == system
        assert dumped[f"agent_tools.{d}.json"] == tools
        assert system.startswith("<instructions>\nYou are a customer service agent")


def test_summarizer_prompts_are_byte_copies_and_hash_like_the_trace(dumped):
    for p in dp.SUMMARY_POLICIES:
        assert dumped[f"summarize_{p}.txt"] == pathlib.Path(prompt_path(p)).read_text()
        assert sha(dumped[f"summarize_{p}.txt"]) == prompt_sha256(p)
        body = dumped[f"summarizer_system.{p}.txt"]
        assert "=== PROMPT ===" not in body and body.count("{limit}") == 1


def test_simulator_template_and_example(dumped):
    template = dumped["user_simulator_system.template.txt"]
    assert (
        template.count("{instructions}") == 1
        and "<scenario>\n{instructions}\n</scenario>" in template
    )
    assert template.startswith("# User Simulation Guidelines")
    for d in dp.DOMAINS:
        tid = task_ids(d)[0]
        task = t.load_task(d, tid)
        assert dumped[f"user_simulator_system.example.{d}_{tid}.txt"] == template.replace(
            "{instructions}", str(task.user_scenario)
        )


def test_greeting_and_fixed_strings(dumped):
    assert dumped["greeting.txt"] == GREETING
    fixed = json.loads(dumped["fixed_strings.json"])
    assert fixed["greeting"] == GREETING
    assert fixed["l2_masked_tool_result"] == "[output hidden: {tool}({arguments})]"
    assert fixed["sampling"]["user_simulator"]["temperature"] == 0.7


def test_manifest_hashes_and_provenance(dumped, small_run):
    m = json.loads(dumped["manifest.json"])
    assert m["files_sha256"] == {k: sha(v) for k, v in dumped.items() if k != "manifest.json"}
    meta = first_record(next((small_run / "episodes").glob("*L3*")))
    assert m["run_commit"].startswith(meta["git_sha"][:7])
    assert m["trace_meta_check"]["traces"] == 2
    assert m["user_simulator"]["study_tasks_checked"] == {"airline": 26, "retail": 103}


def test_output_is_deterministic(dumped, small_run, tmp_path):
    assert dp.main(["--run", str(small_run), "--out", str(tmp_path / "again")]) == 0
    again = {p.name: p.read_text(encoding="utf-8") for p in sorted((tmp_path / "again").iterdir())}
    assert again == dumped


def test_no_outcome_fields(dumped):
    for name, text in dumped.items():
        for word in ("reward", "termination", "success"):
            assert f'"{word}"' not in text, name


# --------------------------------------------------------------------------- #
# Provenance failures
# --------------------------------------------------------------------------- #
def meta(**kw):
    base = {"git_sha": "abc1234", "git_dirty": False}
    return {**base, **kw}


def test_run_commit_rules():
    assert dp.run_commit([meta(), meta()], None) == "abc1234"
    assert dp.run_commit([], "def5678") == "def5678"
    with pytest.raises(dp.ProvenanceError, match="2 commits"):
        dp.run_commit([meta(), meta(git_sha="fff0000")], None)
    with pytest.raises(dp.ProvenanceError, match="git_dirty"):
        dp.run_commit([meta(git_dirty=True)], None)
    with pytest.raises(dp.ProvenanceError, match="no traces yet"):
        dp.run_commit([], None)
    with pytest.raises(dp.ProvenanceError, match="--commit"):
        dp.run_commit([meta()], "fff0000")


@pytest.mark.skipif(not HAS_HISTORY, reason="needs a git clone with history (not the zip)")
def test_changed_sources_are_refused(monkeypatch):
    real = dp.git

    def fake(*args, cwd=dp.ROOT):
        if args[0] == "diff":
            return subprocess.CompletedProcess(args, 0, "harness/episode.py\n", "")
        return real(*args, cwd=cwd)

    monkeypatch.setattr(dp, "git", fake)
    with pytest.raises(dp.ProvenanceError, match="harness/episode.py"):
        dp.check_sources("HEAD")


def test_unknown_commit_is_refused():
    with pytest.raises(dp.ProvenanceError, match="not found"):
        dp.check_sources("0" * 40)


def test_trace_meta_mismatch_is_refused(small_run, dumped):
    files = {k: v for k, v in dumped.items() if k != "manifest.json"}
    m = first_record(next((small_run / "episodes").glob("*L3*")))
    assert dp.check_traces([m], files)["traces"] == 1
    bad = json.loads(json.dumps(m))
    bad["prompt_sha256"]["summarizer"] = "0" * 64
    with pytest.raises(dp.ProvenanceError, match="summarizer"):
        dp.check_traces([bad], files)
    bad = json.loads(json.dumps(m))
    bad["preload_sha256"] = "0" * 64
    with pytest.raises(dp.ProvenanceError, match="preload"):
        dp.check_traces([bad], files)


def test_failure_writes_nothing(tmp_path, capsys):
    run = tmp_path / "run"
    (run / "episodes").mkdir(parents=True)
    assert dp.main(["--run", str(run)]) == 1
    assert "no traces yet" in capsys.readouterr().err
    assert not (run / "prompts").exists()


# --------------------------------------------------------------------------- #
# Committed prompts folders
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("folder", COMMITTED, ids=lambda p: p.parent.name)
def test_committed_prompts_match_their_manifest(folder):
    m = json.loads((folder / "manifest.json").read_text())
    on_disk = {p.name for p in folder.iterdir()} - {"manifest.json"}
    assert set(m["files_sha256"]) == on_disk
    for name, digest in m["files_sha256"].items():
        assert sha((folder / name).read_text(encoding="utf-8")) == digest, name


# --------------------------------------------------------------------------- #
# Replacing an existing --out folder
# --------------------------------------------------------------------------- #
def test_replaces_its_own_folder(dumped, tmp_path):
    out = tmp_path / "prompts"
    dp.write(dumped, out)
    (out / "stale.txt").write_text("from an older dump")
    dp.write(dumped, out)
    assert {p.name for p in out.iterdir()} == set(dumped)


@pytest.mark.parametrize(
    "manifest", [None, "{not json", json.dumps({"what": "something else", "files_sha256": {}})]
)
def test_refuses_to_replace_a_foreign_folder(dumped, tmp_path, manifest):
    out = tmp_path / "prompts"
    out.mkdir()
    (out / "notes.txt").write_text("keep me")
    if manifest is not None:
        (out / "manifest.json").write_text(manifest)
    with pytest.raises(dp.OutputError, match="refusing to replace"):
        dp.write(dumped, out)
    assert (out / "notes.txt").read_text() == "keep me"
    assert not list(tmp_path.glob(".prompts.*"))  # no temp folder left behind


def test_refuses_to_replace_a_file(dumped, tmp_path):
    out = tmp_path / "prompts"
    out.write_text("a file")
    with pytest.raises(dp.OutputError):
        dp.write(dumped, out)
    assert out.read_text() == "a file"


def test_cli_refusal_exits_1(small_run, tmp_path, capsys):
    out = tmp_path / "other"
    out.mkdir()
    (out / "x.txt").write_text("keep me")
    assert dp.main(["--run", str(small_run), "--out", str(out)]) == 1
    assert "refusing to replace" in capsys.readouterr().err
    assert (out / "x.txt").exists() and not (out / "manifest.json").exists()
