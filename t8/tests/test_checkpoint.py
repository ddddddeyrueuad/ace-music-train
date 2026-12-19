"""Retake precision, interrupted ABC, and read-only validation of restore inputs."""

import errno
from io import BytesIO
import json
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import numpy as np
import pytest

from amf import runtime
from amf.prompts import retake_prefix
from test_controller import run, service as service
from test_edges import cold as cold, song


SCORE = "X:1\nM:4/4\nK:C\nCDEF|GABc|]"


@pytest.mark.parametrize("error", [BrokenPipeError(), OSError(errno.EINVAL, "closed pipe")])
def test_worker_pipe_closed_during_cleanup(monkeypatch, error):
    worker = runtime.Executor.__new__(runtime.Executor)
    worker.lock = threading.Lock()
    worker.job = None
    worker.proc = Mock()
    worker.proc.poll.return_value = 1
    worker.proc.stdin.close.side_effect = error
    worker.closed = True
    monkeypatch.setattr(runtime, "os", SimpleNamespace(name="nt"))
    worker.close()
    worker.proc.stdout.close.assert_called_once()


def test_early_worker_exit_reports_original_log(tmp_path):
    cfg = runtime.resolve(dict(device="cpu"), hw={"gpus": []})
    program = "import sys,json\nfor line in sys.stdin.buffer:\n if json.loads(line)['op']=='hello':sys.exit(23)"
    with pytest.raises(RuntimeError, match="ACE executor exited.*engine.log"):
        runtime.Executor(tmp_path, cfg, python=sys.executable, prefix=("-c", program))


@pytest.mark.parametrize(
    "prefix,want",
    [
        (SCORE, SCORE),
        (SCORE.replace("\n", "\r\n") + "\r\n", SCORE),
        ("\ufeff" + SCORE.replace("\n", "\r"), SCORE),
        (SCORE[: SCORE.index("|") + 1] + " \n", SCORE.split("|")[0] + "|"),
        ("X:1\nM:4/4\nK:C\n\n", "X:1\nM:4/4\nK:C\n"),
    ],
)
def test_normalize_prefix_preserving_boundary(prefix, want):
    assert retake_prefix(SCORE, prefix) == want
    assert retake_prefix(SCORE.replace("\n", "\r\n"), prefix) == want


@pytest.mark.parametrize("prefix", ["", None, 123, "X:", "X:2\nK:C\nC|", "X:1\nM:4/4\nK:C\nCD", " \ufeff "])
def test_reject_invalid_prefix_before_attempt(cold, prefix):
    j = song(cold, abc=True)
    j.update(checkpoint="state.npz", abc=SCORE)
    cold.store.save(j)
    with pytest.raises(ValueError):
        cold.control(j["id"], "retake", {"abc_prefix": prefix})
    assert cold.store.all() == [j] and cold.engine is None


@pytest.fixture
def paused(cold):
    job = song(cold, samples=3840, status="paused", abc=True)
    job["attempt"] = uuid4().hex
    job["checkpoint"] = "compute-" + job["attempt"] + ".npz"
    cold.store.save(job)
    folder = cold.store.directory(job["id"])
    meta = dict(id=job["id"], committed=job["samples"], attempt=job["attempt"], state=dict(stage="music"))
    arrays = dict(
        latent=np.zeros((2, 128), np.float32),
        pending=np.zeros((0, 2), np.float32),
        first_packet_latent=np.zeros((0, 128), np.float32),
    )
    return job, folder, meta, arrays


@pytest.mark.parametrize(
    "fault",
    [
        "missing_pending",
        "missing_latent",
        "missing_state",
        "not_object",
        "no_state",
        "wrong_count",
        "wrong_attempt",
        "missing_file",
        "bad_zip",
        "no_metadata",
        "pcm_nan",
        "pcm_cut",
        "pending_1d",
        "pending_mono",
        "pending_nan",
        "empty_latent_1d",
        "latent_scalar",
        "short_latent",
        "latent_nan",
        "first_packet_nan",
        "bad_first_packet",
    ],
)
def test_bad_resume_preserves_files_and_status(cold, paused, fault):
    job, folder, meta, arrays = paused
    path = folder / job["checkpoint"]
    pcm = folder / "audio.f32"
    if fault in ("missing_pending", "missing_latent"):
        arrays.pop(fault.split("_")[1])
    elif fault == "missing_state":
        meta.pop("state")
    elif fault == "not_object":
        meta["state"] = []
    elif fault == "no_state":
        meta["state"] = None
    elif fault == "wrong_count":
        meta["committed"] = float(job["samples"])
    elif fault == "wrong_attempt":
        meta["attempt"] = uuid4().hex
    elif fault == "pcm_nan":
        with pcm.open("r+b") as f:
            f.seek(-4, 2)
            f.write(np.asarray([np.nan], dtype="<f4").tobytes())
    elif fault == "pcm_cut":
        pcm.write_bytes(b"cut")
    elif fault == "pending_1d":
        arrays["pending"] = np.zeros(4)
    elif fault == "pending_mono":
        arrays["pending"] = np.zeros((3, 1))
    elif fault == "pending_nan":
        arrays["pending"] = np.array([[0.0, np.nan]])
    elif fault == "empty_latent_1d":
        arrays["latent"] = np.zeros(0)
    elif fault == "latent_scalar":
        arrays["latent"] = np.array(2.0)
    elif fault == "short_latent":
        arrays["latent"] = np.zeros((1, 128))
    elif fault == "latent_nan":
        arrays["latent"][0, 0] = np.inf
    elif fault == "first_packet_nan":
        arrays["first_packet_latent"] = np.full((1, 128), np.nan)
    elif fault == "bad_first_packet":
        arrays["first_packet_latent"] = np.zeros((2, 127))
    if fault != "no_metadata":
        arrays.update(metadata=json.dumps(meta))
    if fault != "missing_file":
        np.savez(path, **arrays)
    if fault == "bad_zip":
        path.write_bytes(path.read_bytes()[:-20])
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    for action in ("resume", "retake"):
        with pytest.raises(ValueError, match="(?i)checkpoint|PCM"):
            cold.control(job["id"], action, dict(seconds=0))
    assert cold.engine is None and not cold.snapshot()["busy"]
    assert cold.store.all() == [job]
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before


@pytest.mark.parametrize("fallback", [False, True])
def test_partial_first_packet_uses_whole_latent_frames(cold, paused, fallback):
    job, folder, meta, arrays = paused
    job["samples"] = meta["committed"] = 3840 + 480
    (folder / "audio.f32").write_bytes(bytes(job["samples"] * 8))
    arrays["latent"] = np.empty((0, 128))
    first = np.zeros((2, 128), np.float32)
    if fallback:
        arrays.pop("first_packet_latent")
        np.save(folder / "window.npy", first)
    else:
        arrays["first_packet_latent"] = first
    np.savez(folder / job["checkpoint"], metadata=json.dumps(meta), **arrays)
    assert cold.store.verify(job)["committed"] == 4320


def test_exact_cut_and_adjacent_times(service):
    (original,) = run(service, abc=True, duration=5.12, seed=43)
    sid = original["id"]
    pcm = (service.store.directory(sid) / "audio.f32").read_bytes()
    for seconds, expected in [
        (2.32, 58),
        (2.3199999999999994, 56),
        (2.320000001, 58),
        (4.56, 114),
        (0.0799999, 0),
        (0.08, 2),
    ]:
        (new,) = service.wait(service.control(sid, "retake", dict(seconds=seconds, seed=86))["batch"])
        assert new["fork"]["cut_frame"] == expected
        data = (service.store.directory(new["id"]) / "audio.f32").read_bytes()
        offset = expected * 1920 * 8
        assert data[:offset] == pcm[:offset] and data[offset : offset + 8] != pcm[offset : offset + 8]
        assert new["request"]["retake"]["seconds"] == seconds
    assert service.store.get(sid) == original


def test_paused_native_abc_recovers_indexed_text(service):
    (job,) = run(service, abc=True, music=False)
    sid = job["id"]
    service.release()
    ck = service.store.directory(sid) / job["checkpoint"]
    with np.load(BytesIO(ck.read_bytes()), allow_pickle=False) as data:
        arrays = dict(data)
    meta = json.loads(arrays["metadata"].item())
    meta["state"]["stage"] = "abc"
    meta["state"].pop("abc")
    arrays["metadata"] = json.dumps(meta)
    np.savez(ck, **arrays)
    service.store.save(job, status="paused")
    source = ck.read_bytes()
    branch = service.control(sid, "retake", dict(abc_prefix=job["abc"], music=True, seed=3))
    (child,) = service.wait(branch["batch"])
    assert child["status"] == "complete" and child["samples"] and child["abc"] == job["abc"]
    assert service.store.get(sid) == job and ck.read_bytes() == source


def test_no_phantom_retake_when_source_has_no_score(service):
    (job,) = run(service, abc=False)
    service.release()
    before = set(service.store.versions.iterdir())
    with pytest.raises(ValueError, match="ABC"):
        service.control(job["id"], "retake", dict(abc_prefix=SCORE))
    assert (
        service.engine is None and service.store.all() == [job] and set(service.store.versions.iterdir()) == before
    )
