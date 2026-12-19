"""Per-library training actions for native nodes and offline tools."""

from __future__ import annotations

from collections import deque
from importlib import import_module
import json
import logging
from pathlib import Path
from queue import Empty, Queue
import re
import secrets
import subprocess
import sys
import tempfile
from threading import Lock, Thread
import uuid

from .assets import NO_WINDOW, choose_root, files

_guard = Lock()
_log = logging.getLogger(__name__)


def module(name):
    parent = __package__.rpartition(".")[0]
    return import_module(f"{parent + '.' if parent else ''}engine.acemusic.finetune.{name}")


def home(controller):
    root = controller.out.resolve()
    path = root / "training"
    for folder in (path, path / "datasets", path / "adapters", path / "comparisons", path / "merged"):
        if folder.resolve() != folder:
            raise ValueError("Training data must stay inside this library")
    return path


def sources(sessions, get, directory):
    for sid in dict.fromkeys(re.split(r"[,，;\s]+", sessions.strip())):
        if not sid:
            continue
        job = get(sid)
        lineage = {sid}
        current = job
        while current.get("source"):
            origin = current["source"]
            if origin in lineage:
                raise ValueError("Circular session ancestry")
            lineage.add(origin)
            try:
                current = get(origin)
            except KeyError:
                break
        if job.get("source"):
            job = dict(job, source=origin)
        yield directory(sid), job


def prepare(c, task, sessions, rights, validation, seed, abc_pairs, models, check):
    with c.media_lock:
        return module("data").prepare(
            home(c),
            task,
            sources(sessions, c.store.get, c.store.directory),
            rights,
            validation,
            seed,
            json.loads(abc_pairs) if abc_pairs.strip() else None,
            choose_root(models),
            check,
        )


def isolated(options, progress, check):
    # Only a JSON request goes to the child. Paths and interpreter come from the local installation.
    command = [sys.executable, "-u", str(Path(__file__).with_name("train_worker.py"))]
    events = Queue()
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=NO_WINDOW
    ) as proc:

        def reader():
            try:
                for line in proc.stdout:
                    events.put(line.decode("utf-8", "replace").strip())
            finally:
                events.put(None)

        tail = deque(maxlen=14)
        result = None
        thread = Thread(target=reader, daemon=True)
        thread.start()
        try:
            proc.stdin.write((json.dumps(options) + "\n").encode())
            proc.stdin.close()
            while True:
                check()
                try:
                    line = events.get(timeout=0.2)
                except Empty:
                    continue
                if line is None:
                    break
                if line.startswith("AMF_TRAIN "):
                    event = json.loads(line[10:])
                    if event["stage"] == "done":
                        result = event["adapter"]
                    else:
                        progress(event)
                else:
                    tail.append(line[-1000:])
            if proc.wait() or not result:
                raise RuntimeError("ACE training worker failed\n" + "\n".join(tail))
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            thread.join()
    path = module("data").child(Path(options["home"]) / "adapters", result, ".json")
    return json.loads(path.read_text("utf-8"))


def exclusive(c, run, check=None):
    if not _guard.acquire(blocking=False):
        raise RuntimeError("An ACE training or comparison job is already active")
    try:
        with c.media_lock:
            with c.lock:
                if check is not None:
                    check()
                if c.warm_waiters:
                    raise RuntimeError("Wait for ACE model loading to finish")
                c.release()
                c.busy_media += 1
            try:
                return run()
            finally:
                with c.lock:
                    c.busy_media -= 1
    finally:
        _guard.release()


def _noop(*args):
    pass


def train(c, dataset, models, execution, progress, check, save_lora=False, lora_name="", **opts):
    from .loras import export_name, publish

    if execution not in ("worker", "in process"):
        raise ValueError("Unknown training mode")
    if type(save_lora) is not bool:
        raise ValueError("save_lora must be a boolean")
    check = check or _noop
    progress = progress or _noop
    check()
    name = export_name(lora_name) if save_lora else ""
    options = dict(home=str(home(c)), models=str(choose_root(models)), dataset_id=dataset.strip(), **opts)
    _, data = module("data").dataset(options["home"], options["dataset_id"])
    trainer = module("trainer")
    trainer.validate_options(**opts)
    trainer.training_split(data, opts.get("patience", 0))

    def on_progress(event):
        check()
        progress(event)

    def run():
        if execution == "worker":
            report = isolated(options, progress, check)
        else:
            report = trainer.train(**options, progress=on_progress)
        # A stop can arrive after the final step or while the worker is exiting.
        check()
        if save_lora:
            try:
                report["lora_file"] = publish(home(c), report, name, check=check)
            except InterruptedError:
                raise
            except (OSError, ValueError, RuntimeError) as exc:
                # Never lose the trained ID or trigger another training run for a read-only folder.
                report["lora_export_error"] = str(exc)
                _log.warning("ACE LoRA %s saved privately. Shared export failed: %s", report["adapter"], exc)
        return report

    return exclusive(c, run, check)


def checkpoint(c, report, step):
    text = report.strip()
    if re.fullmatch("[0-9a-f]{32}", text):
        file = module("data").child(home(c) / "adapters", text, ".json")
        run = json.loads(file.read_text("utf-8"))
    else:
        run = json.loads(text)
    if not isinstance(run, dict) or not run.get("run_id") or not run.get("checkpoints"):
        raise ValueError(
            "Paste the run report or its recommended adapter ID. Older adapters load directly with Load LoRA."
        )
    best = run.get("selected_step")
    if type(step) is not int or type(best) is not int or best < 0 or not isinstance(run["checkpoints"], list):
        raise ValueError("Invalid checkpoint report or step")
    selected = best if step == -1 else step
    options = {}
    for row in run["checkpoints"]:
        number = row.get("step") if isinstance(row, dict) else None
        if type(number) is not int or number <= 0 or number in options:
            raise ValueError("Invalid or duplicate checkpoint step")
        options[number] = row
    if best == 0:
        if not isinstance(run.get("before"), dict):
            raise ValueError("Missing baseline checkpoint metrics")
        options[0] = dict(run["before"], step=0, adapter=run.get("adapter"), sha256=run.get("sha256"))
    if best not in options:
        raise ValueError("Recommended checkpoint is missing")
    if selected not in options:
        raise ValueError(f"Choose an available checkpoint step from {sorted(options)} or -1 for the selected one")
    row = options[selected]
    if (not isinstance(row.get("adapter"), str) or not re.fullmatch("[0-9a-f]{32}", row["adapter"])
            or not isinstance(row.get("sha256"), str) or not re.fullmatch("[0-9a-f]{64}", row["sha256"])):
        raise ValueError("Invalid checkpoint ID or checksum")
    info, _ = module("adapter").read(home(c), row["adapter"], row["sha256"])
    if info.get("selected_step") != selected or info.get("run_id") != run["run_id"]:
        raise ValueError("Checkpoint does not belong to this run")
    return row["adapter"], row


def _load_slots(c, runtime, slots, *, replace=False):
    from .loras import select

    cfg = dict(runtime or {})
    if cfg.get("runtime", "comfy") != "comfy" or cfg.get("precision", "bf16") != "bf16":
        raise ValueError("Connect AMF_Load with runtime=comfy and precision=bf16")
    if any(type(s) not in (float, int) or not -2 <= s <= 2 for _, _, s, _ in slots):
        raise ValueError("LoRA strength must be a number between -2 and 2")
    cfg.update(runtime="comfy", precision="bf16")
    picks = {}
    for field in ("lora", "lora_aux"):
        existing = cfg.pop(field, None)
        if existing and not replace:
            picks[existing["task"] == "dit"] = existing
    for identifier, filename, strength, expected_dit in slots:
        key, info = select(home(c), identifier, filename, acoustic=expected_dit)
        acoustic = info["task"] == "dit"
        # Only the language model loops. Preserve its depth even when A/B testing at zero.
        if not acoustic or "loop_depth" not in cfg:
            cfg["loop_depth"] = info["depth"]
        picks.pop(acoustic, None)
        if strength:
            picks[acoustic] = {"id": key, "task": info["task"], "sha256": info["sha256"], "strength": strength}
    cfg.update(zip(("lora", "lora_aux"), (picks[key] for key in sorted(picks))))
    return c.select(cfg)


def load(c, identifier, strength, runtime=None, filename=None):
    return _load_slots(c, runtime, [(identifier, filename, strength, None)])


def load_dual(c, music_lora, music_strength, dit_lora, dit_strength, runtime=None):
    from .loras import OFF

    slots = []
    if music_lora != OFF:
        slots.append(("", music_lora, music_strength, False))
    if dit_lora != OFF:
        slots.append(("", dit_lora, dit_strength, True))
    if not slots:
        raise ValueError("请先选择 Music / ABC 或 DiT 权重。选择后将强度设为 0 可试听基座。")
    return _load_slots(c, runtime, slots, replace=True)


def merge(c, identifier, strength, models, check):
    root = home(c)
    target = root / "merged" / uuid.uuid4().hex
    with c.media_lock:
        return module("merge").export(
            root, choose_root(models), target, identifier.strip(), strength, files("bf16"), check
        )


def score_audio(text):
    from .notation import parse, render
    from .sheet import guide

    with tempfile.TemporaryDirectory() as tmp:
        song = parse(text)
        render(song, "piano roll", Path(tmp), 1)
        data = json.loads((Path(tmp) / "guide.json").read_text("utf-8"))
    stats = dict(
        parsed=True,
        quarter_beats=float(song.highestTime),
        measures=max((len(part.getElementsByClass("Measure")) for part in song.parts), default=0),
        seconds=data["duration"],
        notes=len(data["events"]),
    )
    if not stats["notes"]:
        raise ValueError("Score has no playable notes")
    return guide(data["events"], data["duration"]), stats


def compare(c, identifier, strength, models, seed, device, split, index, seconds, steps, check):
    root = home(c)

    a, b, report = module("compare").paired(
        root,
        choose_root(models),
        identifier.strip(),
        strength,
        seed,
        device,
        split=split,
        index=index,
        seconds=seconds,
        steps=steps,
        check=check,
        execute=lambda run: exclusive(c, run, check),
    )
    check()
    reverse = bool(secrets.randbits(1))
    if report["task"] != "abc":
        # The decoder can overshoot full scale. Use the same attenuation on both sides.
        peak = max(float(a.abs().max()), float(b.abs().max()))
        report["common_gain"] = 1 / max(1.0, peak)
    outputs = []
    for name, value in zip(("A", "B"), (b, a) if reverse else (a, b)):
        if report["task"] == "abc":
            try:
                audio, metrics = score_audio(value)
            except ImportError as exc:
                raise RuntimeError("ABC listening requires music21 in ComfyUI") from exc
            except Exception as exc:
                audio, metrics = None, dict(parsed=False, error=str(exc))
            report[name] = dict(abc=value, **metrics)
        else:
            audio = dict(waveform=(value.T * report["common_gain"]).unsqueeze(0).contiguous(), sample_rate=48000)
        outputs.append(audio)
    if report["task"] != "abc":
        report["output_seconds"] = [v["waveform"].shape[-1] / v["sample_rate"] for v in outputs]
    check()
    identifier = uuid.uuid4().hex
    folder = root / "comparisons"
    folder.mkdir(parents=True, exist_ok=True)
    report["comparison"] = identifier
    data = module("data")
    data.json_write(data.child(folder, identifier, ".json"), dict(**report, adapted="A" if reverse else "B"))
    return outputs, report


def rate(c, comparison, preference, timbre, clarity, beat, distortion):
    data = module("data")
    folder = home(c) / "comparisons"
    comparison = comparison.strip()
    if preference not in ("A", "B", "tie"):
        raise ValueError("Choose A, B or tie")
    path = data.child(folder, comparison, ".json")
    key = json.loads(path.read_text("utf-8"))
    if (
        not isinstance(key, dict)
        or key.get("comparison", comparison) != comparison
        or key.get("adapted") not in ("A", "B")
    ):
        raise ValueError("Invalid or mismatched blind comparison record")
    result = dict(
        comparison=comparison,
        adapted=key["adapted"],
        preference=preference,
        timbre=timbre,
        clarity=clarity,
        beat=beat,
        distortion=distortion,
    )
    data.json_write(data.child(folder, uuid.uuid4().hex, ".rating.json"), result)
    return result
