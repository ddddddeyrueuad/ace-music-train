"""Native ComfyUI V3 nodes. Model imports are deferred until requested."""

from __future__ import annotations

import io as streams
import json
import re
import secrets
import struct
from pathlib import Path

from comfy.model_management import (
    throw_exception_if_processing_interrupted as interrupt,
)
from comfy.utils import ProgressBar
from comfy_api.latest import ComfyExtension, io
from comfy_execution.graph_utils import ExecutionBlocker

from . import loras
from .assets import ENGINE, FOLDERS, model_roots
from .exports import publish_export
from .host import diagnostics, service
from .store import HISTORY_PAGE_SIZE, encode
from .prompts import caption_with_tags, clean_text, matching, validate_sampling, validate_score

RUNTIME = io.Custom("AMF_RUNTIME")
RECORDS = io.Custom("AMF_RECORDINGS")
SAMPLING = io.Custom("AMF_SAMPLING")
EXAMPLES = json.loads((ENGINE / "acemusic/data/examples.json").read_text("utf-8"))
PROMPT = "Warm jazz piano trio, brushed drums, instrumental"


def schema(name, title, inputs, outputs, output=False, stable=False):
    from .labels import configure

    description, aliases = configure(name, inputs)
    return io.Schema(
        description=description + " · ACE Music · https://acemusic.ai",
        search_aliases=aliases,
        node_id="AMF_" + name,
        display_name="ACE Music · " + title,
        category="audio/ACE Music Flash",
        inputs=inputs,
        outputs=outputs,
        # Only true sinks should run on an unrelated queue submission.
        is_output_node=output and name in {"Queue", "Control", "Export", "Release", "Diagnostics", "Library"},
        not_idempotent=not stable,
        hidden=[io.Hidden.unique_id, io.Hidden.extra_pnginfo],
    )


def owner(cls):
    return (cls.hidden.extra_pnginfo or {}).get("_amf_user", "default")


def manager(cls):
    return service(owner(cls))


def session_id(value):
    value = value.strip()
    if not re.fullmatch(r"[0-9a-f]{32}", value):
        raise ValueError("请连接会话 ID 输出，或用 AMF_History 查找歌曲。手动输入需完整的 32 位 ID。")
    return value


def combo(name, options, default=None):
    return io.Combo.Input(name, options=options, default=default or options[0])


def string(name, default="", multi=False, optional=False):
    return io.String.Input(name, default=default, multiline=multi, optional=optional, dynamic_prompts=False)


def number(name, default, low, high, step=0.01):
    return io.Float.Input(name, default=default, min=low, max=high, step=step)


def integer(name, default, low, high):
    return io.Int.Input(name, default=default, min=low, max=high)


def seed():
    return io.Int.Input(
        "seed", default=42, min=-1, max=4294967295, control_after_generate=io.ControlAfterGenerate.fixed
    )


def out(t, label, many=False):
    return t.Output(display_name=label, is_output_list=many)


def result(kind, data):
    return {"amf_" + kind: [data]}


class LiveNode(io.ComfyNode):
    """Do not reuse sessions, user data or side effects across ComfyUI prompts."""

    @classmethod
    def fingerprint_inputs(cls, **inputs):
        return float("nan")


class Load(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "Load",
            "Load models",
            [
                combo("models", ["auto", *map(str, model_roots())]),
                combo("runtime", ["auto", "comfy", "vllm", "transformers", "nanovllm", "mlx", "cpp"]),
                combo("precision", ["auto", *FOLDERS]),
                combo("audio_backend", ["auto", "pytorch", "mlx", "cpp"]),
                combo("device", ["auto", "cuda", "cpu", "mps", "musa"]),
                integer("gpu", 0, 0, 63),
                integer("loop_depth", 2, 1, 3),
                *[combo(k, ["auto", "on", "off"]) for k in ("staged", "low_vram", "decoder_half", "split_vocab")],
                integer("kv_mib", 0, 0, 131072),
                number("gpu_share", 0, 0, 1),
                number("audio_gib", 0, 0, 128, 0.1),
                io.Boolean.Input("drafter", default=False),
                integer("draft_text", -1, -1, 64),
                integer("draft_music", -1, -1, 64),
                combo("compile_audio", ["auto", "off", "on"]),
                combo("load", ["on demand", "load now", "warm up", "verify and warm up"]),
            ],
            [out(RUNTIME, "runtime"), out(io.String, "config")],
            True,
        )

    @classmethod
    def execute(cls, load, **settings):
        c = manager(cls)
        for name in ("staged", "low_vram", "decoder_half", "split_vocab"):
            if settings[name] != "auto":
                settings[name] = settings[name] == "on"
        settings["full_warmup"] = load.endswith("warm up")
        options = {k: v for k, v in settings.items() if v != 0 or k not in ("kv_mib", "gpu_share", "audio_gib")}
        if load == "on demand":
            cfg = c.select(options)
        else:
            _, cfg = c.ready_with_config(options, interrupt, verify=load.startswith("verify"))
            cfg.pop("fingerprint", None)
        return io.NodeOutput(cfg, encode(cfg), ui=result("info", cfg["runtime"] + " · " + cfg["precision"]))


class Sampling(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        params = [
            number("bpm", 0, 0, 300),
            string("keyscale"),
            string("timesignature"),
            number("max_duration", 0, 0, 600, 0.04),
            combo("sampler", ["ab3", "euler", "euler16", "euler50"]),
            integer("steps", 0, 0, 100),
            number("cfg_scale", 1, 1, 20),
            combo("redo", ["16", "12", "32"]),
            combo("score_batch", ["4", "8"]),
            io.Boolean.Input("streaming", default=True),
            integer("concurrency", 1, 1, 4),
        ]
        for stage, t, k, p, penalty, window in (
            ("plan", 1.0, 30, 0.9, 1.0, 0),
            ("abc", 0.7, 30, 0.9, 1.005, 100),
            ("music", 1.0, 100, 0.95, 1.2, 50),
        ):
            params.extend(
                [
                    number(stage + "_temperature", t, 0.05, 2),
                    integer(stage + "_top_k", k, 1, 1000),
                    number(stage + "_top_p", p, 0.01, 1),
                    number(stage + "_penalty", penalty, 1, 2, 0.001),
                    integer(stage + "_window", window, 0, 100),
                ]
            )
        return schema(
            "Sampling",
            "Sampling & arrangement",
            params,
            [out(SAMPLING, "sampling"), out(io.String, "settings")],
            stable=True,
        )

    @classmethod
    def execute(cls, **opts):
        nested = {}
        for s in ("plan", "abc", "music"):
            nested[s] = {k: opts.pop(s + "_" + k) for k in ("temperature", "top_k", "top_p", "penalty", "window")}
        opts["sampling"] = nested
        validate_sampling(opts)
        for field in ("max_duration", "bpm", "steps"):
            if not opts[field]:
                del opts[field]
        return io.NodeOutput(opts, encode(opts))


class Prompt(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "Prompt",
            "Examples & prompts",
            [
                combo("library", ["examples", "saved", "custom"]),
                string("identifier", ""),
                string("language"),
                string("family"),
                string("style"),
                string("keyword"),
                string("tags"),
                string("caption", "", True),
                string("lyrics", "", True),
                io.Boolean.Input("save", default=False),
            ],
            [out(io.String, k) for k in ("caption", "lyrics", "identifier", "entry")],
            True,
        )

    @classmethod
    def execute(cls, library, identifier, language, family, style, keyword, tags, caption, lyrics, save):
        db = manager(cls).store
        if library == "custom":
            entry = dict(caption=caption, lyrics=lyrics, id="", language=language, family=family, style=style)
        else:
            options = EXAMPLES if library == "examples" else db.prompts()["prompts"]
            chosen = identifier.strip().casefold()

            if chosen.isdigit() and library == "examples":
                chosen = chosen.lstrip("0").zfill(3)
            matches = list(matching(options, chosen, language, family, style, keyword))
            if not matches:
                raise ValueError("没有匹配的提示词。请检查编号、语言和关键词，或清空编号后再试。")
            entry = (matches[0] if library == "saved" and not chosen else secrets.choice(matches)).copy()
        entry["caption"] = caption_with_tags(entry["caption"], tags)
        entry["lyrics"] = clean_text(entry.get("lyrics", ""), "lyrics")
        if save:
            entry = db.prompts(dict(entry, action="save"))
        return io.NodeOutput(
            entry["caption"],
            entry.get("lyrics", ""),
            entry["id"],
            encode(entry),
            ui=result("info", entry["caption"]),
        )


def inputs(audio=True):
    fields = [
        string("caption", PROMPT, True),
        string("lyrics", "", True),
        number("duration", 30, 0, 600, 0.04),
        seed(),
        integer("batch", 1, 1, 8),
    ]
    if audio:
        fields += [io.Boolean.Input("write_score", default=False), string("score", "", True, True)]
    return [*fields, RUNTIME.Input("runtime", optional=True), SAMPLING.Input("sampling", optional=True)]


def outputs(audio=True):
    fields = [(io.Audio, "audio")] if audio else []
    fields.extend(
        [
            (io.String, "abc"),
            (io.String, "plan"),
            (io.Int, "seed"),
            (io.Float, "seconds"),
            (io.String, "session"),
            (io.String, "metadata"),
        ]
    )
    return [out(t, name, True) for t, name in fields]


def as_audio(c, j, *, mix="track"):
    import numpy as np
    import torch

    data = c.playback(j["id"], 0, j["samples"], mix, bounded=False)
    pcm = np.frombuffer(data, dtype="<f4").reshape(-1, 2).T.copy()
    if not np.isfinite(pcm).all():
        raise ValueError("Non-finite audio in " + j["id"])
    return dict(sample_rate=48000, waveform=torch.from_numpy(pcm).unsqueeze(0))


def emit(c, jobs, audio=True):
    rows = []
    if all(j["status"] == "failed" for j in jobs):
        raise RuntimeError("\n".join(j["id"] + " · " + str(j.get("error", "generation failed")) for j in jobs))
    for j in jobs:
        if j["status"] == "failed":
            # Only the diagnostic JSON is usable for this member. Keep list positions aligned.
            rows.append([ExecutionBlocker(None) for _ in range(6 if audio else 5)] + [encode(j)])
            continue
        row = []
        if audio:
            mix = "preview" if j["status"] not in ("paused", "stopped", "complete") else "track"
            row.append(as_audio(c, j, mix=mix) if j["samples"] else ExecutionBlocker(None))
        plan = j.get("plan") or j.get("metadata") or ""
        row.extend(
            [
                j.get("abc", ""),
                plan if isinstance(plan, str) else encode(plan),
                int(j["options"].get("seed") or 0),
                j["samples"] / 48000,
                j["id"],
                encode(j),
            ]
        )
        rows.append(row)
    return io.NodeOutput(
        *[list(col) for col in zip(*rows)],
        ui={
            "amf_sessions": [j["id"] for j in jobs],
            "amf_info": [
                j.get("error") or (j["status"] + " · " + str(round(j["samples"] / 48000, 2)) + " s") for j in jobs
            ],
        },
    )


def wait(cls, c, ids, audio=True):
    last = None
    progress = ProgressBar(1000)

    def tick(jobs):
        nonlocal last
        interrupt()
        cursor = [(j["seq"], j["status"]) for j in jobs]
        if last == cursor:
            return
        last = cursor
        done = 0
        for j in jobs:
            duration = j["options"].get("duration") or (j.get("metadata") or {}).get("duration") or 600
            done += (
                1
                if j["status"] in ("complete", "stopped", "failed", "paused")
                else min(0.99, j["samples"] / 48000 / max(0.08, float(duration)))
            )
        progress.update_absolute(int(1000 * done / len(jobs)))

    return emit(c, c.wait(ids, tick, drain_group=False), audio)


def submit(
    cls,
    caption,
    lyrics,
    duration,
    seed,
    batch,
    write_score=False,
    score="",
    runtime=None,
    sampling=None,
    music=True,
    source=None,
    enqueue=False,
):
    caption = clean_text(caption, "caption")
    lyrics = clean_text(lyrics, "lyrics")
    if not caption or len(caption) + len(lyrics) > 4096:
        raise ValueError("请填写音乐描述。描述和歌词合计最多 4096 个字符。")
    if duration and not 0.08 <= duration <= 600:
        raise ValueError("时长填 0 自动决定，或输入 0.08 到 600 秒。")
    c = manager(cls)
    request = dict(
        sampling or {},
        caption=caption,
        lyrics=lyrics,
        duration=duration or None,
        seed=seed,
        batch=batch,
        abc=bool(write_score or (score or "").strip()),
        music=music,
        score=score or "",
    )
    if source:
        request["source"] = source
    answer = c.submit(request, runtime, interrupt)
    if enqueue:
        return io.NodeOutput(answer["batch"], ui={"amf_sessions": answer["batch"], "amf_info": ["queued"]})
    return wait(cls, c, answer["batch"], music)


class Generate(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema("Generate", "Generate", inputs(), outputs(), True)

    @classmethod
    def execute(cls, **args):
        return submit(cls, **args)


class Queue(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema("Queue", "Queue in background", inputs(), [out(io.String, "session", True)], True)

    @classmethod
    def execute(cls, **args):
        return submit(cls, **args, enqueue=True)


class Control(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "Control",
            "Session control",
            [string("session"), combo("action", ["status", "pause", "stop", "resume", "wait"])],
            [out(io.String, "session"), out(io.String, "status"), out(io.String, "details")],
            True,
        )

    @classmethod
    def execute(cls, session, action):
        sid = session_id(session)
        c = manager(cls)
        if action == "wait":
            c.wait([sid], lambda _: interrupt(), drain_group=False)
        elif action != "status":
            c.control(sid, action, interrupt=interrupt)
            if action in ("pause", "stop"):
                c.wait([sid], lambda _: interrupt(), drain_group=False)
        data = c.store.public(c.store.get(sid))
        return io.NodeOutput(
            sid, data["status"], encode(data), ui={"amf_sessions": [sid], "amf_info": [data["status"]]}
        )


class WriteScore(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema("WriteScore", "Write ABC", inputs(False), outputs(False), True)

    @classmethod
    def execute(cls, **args):
        return submit(cls, **args, write_score=True, music=False)


class Plan(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema("Plan", "Plan only", inputs(False), outputs(False), True)

    @classmethod
    def execute(cls, **args):
        return submit(cls, **args, music=False)


class Editor(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "ScoreEditor",
            "Edit ABC",
            [string("edited", "", True), string("original", "", True, True)],
            [out(io.String, "abc")],
            True,
        )

    @classmethod
    def execute(cls, edited, original=""):
        abc = clean_text(edited, "score") or clean_text(original, "score")
        if not abc:
            raise ValueError("Paste an ABC score or connect a score output")
        return io.NodeOutput(abc, ui=result("score", abc))


def reference_wave(samples, rate):
    """Pack ComfyUI AUDIO as a little-endian IEEE float WAV, including its frame count."""
    _, channels, frames = samples.shape
    stride = channels * 4
    size = frames * stride
    if size > 600_000_000:
        raise ValueError("参考音频过长，请先裁剪音频。")
    fmt = struct.pack("<HHIIHHH", 3, channels, rate, rate * stride, stride, 32, 0)
    header = b"RIFF" + struct.pack("<I", 50 + size) + b"WAVE"
    header += b"fmt " + struct.pack("<I", len(fmt)) + fmt
    header += b"fact" + struct.pack("<II", 4, frames) + b"data" + struct.pack("<I", size)
    return header + samples[0].T.numpy().astype("<f4", copy=False).tobytes()


def reference(c, session, audio, score=""):
    if audio is not None:
        if session:
            raise ValueError("Choose a reference session or one AUDIO input")
        samples = audio["waveform"].detach().float().cpu()
        if samples.ndim != 3 or samples.shape[0] != 1 or samples.shape[1] not in (1, 2):
            raise ValueError("Expected one mono or stereo AUDIO")
        import torch

        rate = audio.get("sample_rate")
        if (
            not samples.shape[2]
            or not torch.isfinite(samples).all()
            or type(rate) not in (float, int)
            or not 0 < rate <= 0xFFFFFFFF // (samples.shape[1] * 4)
            or int(rate) != rate
        ):
            raise ValueError("输入音频为空、采样率无效或包含非有限值。")
        session = c.reference_audio(reference_wave(samples, int(rate)))
    if session:
        job = c.store.get(session)
        result = c.score(session) if not score.strip() else dict(abc=score, source="edited")
        return dict(
            result,
            session=session,
            seconds=job["samples"] / 48000 or job["options"].get("duration"),
            lyrics=job["options"].get("lyrics", ""),
        )
    if not score.strip():
        raise ValueError("Provide an AUDIO input, ABC score or a library session ID")
    return dict(session="", abc=score, seconds=None, lyrics="", source="input")


class Transcribe(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "Transcribe",
            "Audio to ABC",
            [string("session"), io.Audio.Input("audio", optional=True)],
            [
                out(io.String, "abc"),
                out(io.Float, "seconds"),
                out(io.String, "lyrics"),
                out(io.String, "session"),
                out(io.String, "details"),
            ],
            True,
        )

    @classmethod
    def execute(cls, session, audio=None):
        data = reference(manager(cls), session.strip(), audio)
        return io.NodeOutput(
            data["abc"],
            data["seconds"] or 0.0,
            data["lyrics"],
            data["session"],
            encode(data),
            ui={"amf_sessions": [data["session"]], "amf_score": [data["abc"]]},
        )


class Cover(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "Cover",
            "Cover from score or audio",
            [
                string("session"),
                string("caption", PROMPT, True),
                string("lyrics", "", True),
                combo("lyrics_mode", ["inherit if empty", "replace"]),
                number("duration", 0, 0, 600, 0.04),
                combo("length", ["use source if zero", "auto if zero"]),
                seed(),
                integer("batch", 1, 1, 8),
                string("score", "", True, True),
                io.Audio.Input("audio", optional=True),
                RUNTIME.Input("runtime", optional=True),
                SAMPLING.Input("sampling", optional=True),
            ],
            outputs(),
            True,
        )

    @classmethod
    def execute(cls, session, lyrics_mode, length, duration, lyrics, score="", audio=None, **args):
        if duration and not 0.08 <= duration <= 600:
            raise ValueError("时长填 0 自动决定，或输入 0.08 到 600 秒。")
        if "caption" in args:
            caption = clean_text(args["caption"], "caption")
            if not caption or len(caption) + len(clean_text(lyrics, "lyrics")) > 4096:
                raise ValueError("请填写音乐描述。描述和歌词合计最多 4096 个字符。")
        if score:
            score = clean_text(score, "score")
            validate_score(score)
        data = reference(manager(cls), session.strip(), audio, score)
        if not lyrics.strip() and lyrics_mode == "inherit if empty":
            lyrics = data["lyrics"]
        return submit(
            cls,
            **args,
            lyrics=lyrics,
            duration=duration or (data["seconds"] if length.startswith("use") else 0),
            score=data["abc"],
            source=data["session"],
        )


class Retake(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "Retake",
            "Retake from time / bar",
            [
                string("session"),
                combo("cut", ["time", "bar"]),
                number("seconds", 0, 0, 600, 0.04),
                string("abc_prefix", "", True),
                seed(),
                io.Boolean.Input("music", default=True),
            ],
            outputs(),
            True,
        )

    @classmethod
    def execute(cls, session, cut, seconds, abc_prefix, seed, music):
        c = manager(cls)
        if cut == "bar" and not abc_prefix.strip():
            raise ValueError("按小节重做需要原曲的 ABC 前缀，请连接谱面或粘贴完整小节。")
        data = dict(seconds=seconds) if cut == "time" else dict(abc_prefix=abc_prefix, music=music)
        answer = c.control(session_id(session), "retake", dict(data, seed=seed), interrupt=interrupt)
        return wait(cls, c, answer["batch"])


class Resume(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema("Resume", "Resume", [string("session")], outputs(), True)

    @classmethod
    def execute(cls, session):
        c = manager(cls)
        return wait(cls, c, c.control(session_id(session), "resume", interrupt=interrupt)["batch"])


class Read(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema("ReadSession", "Read session", [string("session")], outputs(), True)

    @classmethod
    def execute(cls, session):
        c = manager(cls)
        j = c.store.get(session_id(session))
        if not j["samples"] and j["status"] not in ("paused", "stopped", "complete", "failed"):
            raise ValueError("首段音频尚未就绪，请稍后运行，或用 AMF_Control 的 wait 等待完成。")
        return emit(c, [j])


class Export(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "Export",
            "Export master & assets",
            [
                string("session"),
                combo("format", ["wav", "flac", "mp3", "abc", "midi", "musicxml", "json"]),
                string("prefix", "ACE"),
                io.Boolean.Input("metadata", default=True),
            ],
            [out(io.String, "file")],
            True,
        )

    @classmethod
    def execute(cls, session, format, prefix, metadata):
        import folder_paths

        c = manager(cls)
        sid = session_id(session)
        asset = c.export_asset(sid, format, metadata=metadata)
        dest = Path(folder_paths.get_output_directory()) / "ACE-Music"
        target = publish_export(dest, prefix, sid, secrets.token_hex(8), asset, interrupt)
        return io.NodeOutput(str(target), ui=result("info", target.name))


class Artwork(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "Artwork",
            "Song artwork",
            [string("session"), io.Image.Input("image", optional=True)],
            [out(io.Image, "image")],
            True,
        )

    @classmethod
    def execute(cls, session, image=None):
        import numpy as np
        import torch
        from PIL import Image

        c = manager(cls)
        sid = session_id(session)
        if image is not None:
            if (
                image.ndim != 4
                or image.shape[0] != 1
                or image.shape[-1] not in (3, 4)
                or not 1 <= min(image.shape[1:3]) <= max(image.shape[1:3]) <= 8192
                or not torch.isfinite(image).all()
            ):
                raise ValueError("请选择一张 RGB 或 RGBA 封面图片。")
            buf = streams.BytesIO()
            Image.fromarray(
                np.rint(np.clip(image[0].detach().float().cpu().numpy(), 0, 1) * 255).astype("uint8")
            ).save(buf, format="PNG")
            c.artwork(sid, buf.getvalue())
        with Image.open(c.artwork(sid)) as pic:
            return io.NodeOutput(
                torch.from_numpy(np.array(pic.convert("RGB"), dtype=np.float32) / 255.0).unsqueeze(0)
            )


class Diagnostics(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "Diagnostics",
            "Diagnostics",
            [io.Boolean.Input("verify", default=False), RUNTIME.Input("runtime", optional=True)],
            [out(io.String, "report")],
            True,
        )

    @classmethod
    def execute(cls, verify, runtime=None):
        info = diagnostics(manager(cls), verify, runtime)
        summary = json.dumps(info, ensure_ascii=False, indent=2)
        return io.NodeOutput(summary, ui=result("info", summary))


class Release(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "Release", "Release models", [string("after", optional=True)], [out(io.String, "status")], True
        )

    @classmethod
    def execute(cls, after=""):
        manager(cls).release()
        return io.NodeOutput("released", ui=result("info", "released"))


class History(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "History",
            "Find a song",
            [
                string("keyword"),
                combo(
                    "status",
                    ["complete", "paused", "running", "stopped", "any", "failed", "queued", "audio", "retake_2s"],
                ),
                integer("index", 1, 1, 10000),
                combo("sort", ["newest", "oldest", "liked"]),
                string("workspace"),
                string("playlist"),
            ],
            [out(io.String, k) for k in ("session", "matches", "caption", "lyrics", "abc")] + [out(io.Int, "seed")],
        )

    @classmethod
    def execute(cls, keyword, status, index, sort, workspace, playlist):
        if type(index) is not int or not 1 <= index <= 10000:
            raise ValueError("匹配序号应为 1 到 10000 的整数。")
        db = manager(cls).store
        page, pos = divmod(index - 1, HISTORY_PAGE_SIZE)
        offset = page * HISTORY_PAGE_SIZE
        rows, more = db.history_page(
            dict(q=keyword, status=status, offset=offset, sort=sort, workspace=workspace, playlist=playlist)
        )
        lines = [
            f"{i + offset + 1}. {' '.join(j['song']['title'].split())} · {j['status']} · {j['samples'] / 48000:.2f}s · {j['id']}"
            for i, j in enumerate(rows)
        ]
        if more:
            lines.append(f"下一页从第 {offset + HISTORY_PAGE_SIZE + 1} 首开始。")
        if pos >= len(rows):
            reason = (
                f"没有匹配第 {index} 首的记录，请减小序号或将序号重置为 1。"
                if index > 1
                else "没有匹配的歌曲，请检查关键词、状态、工作区和歌单 ID。"
            )
            return io.NodeOutput(
                ExecutionBlocker(None),
                "\n".join([reason, *lines]),
                *[ExecutionBlocker(None) for _ in range(4)],
            )
        j = rows[pos]
        opt = j["options"]
        return io.NodeOutput(
            j["id"],
            "\n".join(lines),
            opt.get("caption") or "",
            opt.get("lyrics") or "",
            j.get("abc", ""),
            int(opt.get("seed") or 0),
        )


class Library(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "Library",
            "Manage library",
            [
                combo(
                    "action",
                    [
                        "list",
                        "rename",
                        "rate",
                        "create_workspace",
                        "create_playlist",
                        "move",
                        "add_song",
                        "remove_song",
                        "rename_workspace",
                        "rename_playlist",
                        "delete_playlist",
                        "delete_workspace",
                        "saved_prompts",
                        "import_legacy",
                    ],
                ),
                string("session"),
                string("name"),
                string("collection_id"),
                integer("rating", 0, -1, 1),
            ],
            [out(io.String, "report"), out(io.String, "session")],
            True,
        )

    @classmethod
    def execute(cls, action, session, name, collection_id, rating):
        c = manager(cls)
        db = c.store
        sid = session.strip()
        name = name.strip()
        group = collection_id.strip()
        if action in ("rename", "rate", "move", "add_song", "remove_song"):
            sid = session_id(sid)
        if action == "list":
            answer = db.collections()
        elif action == "import_legacy":
            answer = c.import_legacy(report=True)
        elif action == "saved_prompts":
            answer = db.prompts()
        elif action in ("rename", "rate", "move"):
            answer = db.change_song(
                sid,
                {"rename": dict(title=name), "rate": dict(rating=rating), "move": dict(workspace=group)}[action],
            )
        else:
            answer = db.collections(dict(action=action, id=group, name=name, song=sid))
        return io.NodeOutput(json.dumps(answer, ensure_ascii=False, indent=2), sid)


class ScorePreview(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "ScorePreview",
            "Preview ABC",
            [
                io.String.Input("abc", multiline=True, dynamic_prompts=False),
                combo("view", ["staff", "piano roll"]),
                integer("page", 1, 1, 999),
            ],
            [out(io.Image, "image"), out(io.Audio, "audio"), out(io.Int, "pages")],
            stable=True,
        )

    @classmethod
    def execute(cls, abc, view, page):
        from .sheet import preview

        return io.NodeOutput(*preview(abc, view, page))


def train_device(device):
    import comfy.model_management as mm

    if device == "cpu":
        return "cpu"
    selected = mm.get_torch_device()
    if selected.type not in ("cuda", "cpu") or (device == "cuda" and selected.type != "cuda"):
        raise ValueError("Choose CPU or start ComfyUI on a BF16-capable CUDA device")
    return str(selected)


def model_choice():
    return combo("models", ["auto", *map(str, model_roots())])


class TrainingData(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "TrainingData", "Prepare training data",
            [combo("task", ["music", "abc", "dit"]), string("sessions", multi=True), string("rights"),
             number("validation", 0.2, 0, 0.5), seed(), string("abc_pairs", multi=True), model_choice()],
            [out(io.String, "dataset"), out(io.String, "report")],
        )

    @classmethod
    def execute(cls, seed, **options):
        from .training import prepare

        report = prepare(manager(cls), seed=secrets.randbits(32) if seed < 0 else seed, check=interrupt, **options)
        return io.NodeOutput(report["dataset"], encode(report), ui=result("info", encode(report)))


def score_options():
    return [string("score", multi=True, optional=True),
            io.Int.Input("bpm", default=0, min=0, max=400, optional=True),
            io.Int.Input("timesignature", default=0, min=0, max=32, optional=True),
            string("keyscale", optional=True), string("song", optional=True),
            RECORDS.Input("previous", optional=True)]


def add_track(audio, caption, lyrics, score="", bpm=0, timesignature=0, keyscale="", song="", previous=None):
    from .training import module

    item = dict(audio=audio, caption=caption, lyrics=lyrics, abc=score, bpm=bpm,
                timesignature=timesignature, keyscale=keyscale, song=song.strip().casefold())
    recordings = module("recordings")
    recordings.annotated(item)
    recordings.score_fields(item)
    return [*(previous or []), item]


class RecordingItem(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema("RecordingItem", "Add training recording",
                      [io.Audio.Input("audio"), string("caption", multi=True),
                       string("lyrics", multi=True), *score_options()],
                      [out(RECORDS, "recordings")])

    @classmethod
    def execute(cls, audio, caption, lyrics, **kwargs):
        return io.NodeOutput(add_track(audio, caption, lyrics, **kwargs))


class RecordingData(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "RecordingData", "Full song training data (research)",
            [io.Audio.Input("audio"), combo("task", ["dit", "music"]), string("caption", multi=True),
             string("lyrics", multi=True), string("rights"), combo("device", ["auto", "cpu", "cuda"]),
             model_choice(), *score_options(),
             io.Float.Input("validation", default=0.0, min=0.0, max=0.5, step=0.05, optional=True)],
            [out(io.String, "dataset"), out(io.String, "report")],
        )

    @classmethod
    def execute(cls, audio, task, caption, lyrics, rights, device, models, validation=0, **kwargs):
        from .assets import choose_root
        from .training import exclusive, home, module

        c = manager(cls)
        items = add_track(audio, caption, lyrics, **kwargs)

        def run():
            return module("recordings").prepare(
                home(c), choose_root(models), task, items, rights, validation, 42, train_device(device), check=interrupt,
            )

        result = exclusive(c, run)
        return io.NodeOutput(result["dataset"], encode(result))


def share_lora_default():
    from comfy.cli_args import args

    return not getattr(args, "multi_user", False)


class TrainLoRA(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "TrainLoRA", "Train LoRA",
            [string("dataset"), model_choice(), combo("execution", ["in process", "worker"]),
             combo("device", ["auto", "cpu", "cuda"]), combo("rank", ["8", "16", "32", "64"]),
             integer("train_steps", 10, 1, 10000), number("lr", 0.0003, 0.0000001, 0.01, 0.00001),
             integer("accumulation", 1, 1, 64), combo("optim", ["auto", "adamw", "adamw8bit"]),
             io.Boolean.Input("recompute", default=True), seed(),
             io.Combo.Input("layers", options=["1", "4", "8"], default="1", optional=True),
             io.Int.Input("save_every", default=0, min=0, max=10000, optional=True),
             io.Int.Input("patience", default=0, min=0, max=10000, optional=True),
             io.Float.Input("min_delta", default=0.0, min=0, max=100, step=0.00001, optional=True),
             io.Boolean.Input("save_lora", default=share_lora_default(), optional=True),
             string("lora_name", optional=True)],
            [out(io.String, "adapter"), out(io.String, "report")],
        )

    @classmethod
    def execute(cls, train_steps, rank, seed, device, layers="1", **options):
        from .training import train

        bar = ProgressBar(train_steps + 4)

        def progress(event):
            if event["stage"] == "loading":
                bar.update_absolute(1)
            elif event["stage"] == "conditions":
                bar.update_absolute(2)
            elif event["stage"] == "training" and event["step"] == 0:
                bar.update_absolute(3)
            elif event["stage"] == "step":
                bar.update_absolute(event["step"] + 3)

        options.setdefault("save_lora", share_lora_default())
        report = train(manager(cls), steps=train_steps, rank=int(rank), layers=int(layers), seed=secrets.randbits(32) if seed < 0 else seed,
                       device=train_device(device), progress=progress, check=interrupt, **options)
        bar.update_absolute(train_steps + 4)
        report["last_step"] = report.pop("trace")[-1]
        note = report.get("lora_file", report["adapter"])
        if not report["selected_step"]:
            note = "基础模型更优 · " + note
        if "lora_export_error" in report:
            note += " · 已保留曲库 ID，共享目录保存失败 · " + report["lora_export_error"]
        return io.NodeOutput(report["adapter"], encode(report), ui=result("info", note))


class SelectCheckpoint(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema("SelectCheckpoint", "Select training checkpoint",
                      [string("report", multi=True), integer("checkpoint_step", -1, -1, 10000)],
                      [out(io.String, "adapter"), out(io.String, "report")])

    @classmethod
    def execute(cls, report, checkpoint_step):
        from .training import checkpoint

        key, row = checkpoint(manager(cls), report, checkpoint_step)
        return io.NodeOutput(key, encode(row))


def lora_file():
    return io.Combo.Input("lora_file", options=[loras.USE_ID, *loras.choices()], default=loras.USE_ID, optional=True)


def adapter_input():
    return io.String.Input("adapter", default="", dynamic_prompts=False, lazy=True)


class AdapterNode(LiveNode):
    @classmethod
    def check_lazy_status(cls, adapter=None, lora_file=loras.USE_ID, **kwargs):
        # A file name can itself arrive via a link. Resolve the training ID only if selected.
        return ["adapter"] if adapter is None and (not lora_file or lora_file == loras.USE_ID) else []


class LoadLoRA(AdapterNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "LoadLoRA", "Load LoRA",
            [adapter_input(), number("strength", 1, -2, 2), RUNTIME.Input("runtime", optional=True), lora_file()],
            [out(RUNTIME, "runtime"), out(io.String, "config")],
        )

    @classmethod
    def execute(cls, adapter, strength, runtime=None, lora_file=loras.USE_ID):
        from .training import load

        cfg = load(manager(cls), adapter, strength, runtime, lora_file)
        return io.NodeOutput(cfg, encode(cfg))


class DualLoRA(LiveNode):
    @classmethod
    def define_schema(cls):
        files = loras.choices()
        return schema(
            "DualLoRA", "Dual LoRA · Music + DiT",
            [combo("music_lora", [loras.OFF, *(k for k, task in files.items() if task != "dit")]),
             number("music_strength", 1, -2, 2),
             combo("dit_lora", [loras.OFF, *(k for k, task in files.items() if task == "dit")]),
             number("dit_strength", 1, -2, 2),
             RUNTIME.Input("runtime", optional=True)],
            [out(RUNTIME, "runtime"), out(io.String, "config")],
        )

    @classmethod
    def execute(cls, music_lora, music_strength, dit_lora, dit_strength, runtime=None):
        from .training import load_dual

        cfg = load_dual(manager(cls), music_lora, music_strength, dit_lora, dit_strength, runtime)
        return io.NodeOutput(cfg, encode(cfg))


class CompareLoRA(AdapterNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "CompareLoRA", "LoRA blind A/B",
            [adapter_input(), number("strength", 1, -2, 2, 0.05), combo("split", ["validation", "train"]),
             integer("song_index", 0, 0, 100000), seed(), integer("seconds", 12, 0, 600),
             integer("flow_steps", 15, 1, 50), combo("device", ["auto", "cpu", "cuda"]), model_choice(), lora_file()],
            [out(io.Audio, "A"), out(io.Audio, "B"), out(io.String, "comparison"), out(io.String, "report")],
        )

    @classmethod
    def execute(cls, adapter, seed, song_index, flow_steps, device, lora_file=loras.USE_ID, **options):
        from .training import compare, home

        c = manager(cls)
        adapter, _ = loras.select(home(c), adapter, lora_file)
        outputs, report = compare(c, adapter, seed=secrets.randbits(32) if seed < 0 else seed, index=song_index,
                                  steps=flow_steps, device=train_device(device), check=interrupt, **options)
        a, b = [v if v is not None else ExecutionBlocker(None) for v in outputs]
        return io.NodeOutput(a, b, report["comparison"], encode(report))


class RateLoRA(LiveNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "RateLoRA", "Save listening notes and reveal",
            [string("comparison"), combo("preference", ["tie", "A", "B"]), string("timbre"),
             string("clarity"), string("beat"), string("distortion")],
            [out(io.String, "report")],
        )

    @classmethod
    def execute(cls, **options):
        from .training import rate

        report = rate(manager(cls), **options)
        return io.NodeOutput(encode(report))


class MergeLoRA(AdapterNode):
    @classmethod
    def define_schema(cls):
        return schema(
            "MergeLoRA", "Export merged BF16 model",
            [adapter_input(), number("strength", 1, -2, 2, 0.05), model_choice(),
             io.Boolean.Input("save_copy", default=False), lora_file()],
            [out(io.String, "path")],
        )

    @classmethod
    def execute(cls, adapter, strength, models, save_copy, lora_file=loras.USE_ID):
        from .training import home, merge

        if not save_copy:
            raise ValueError("Enable save_copy to create a separate full BF16 model copy")
        c = manager(cls)
        adapter, _ = loras.select(home(c), adapter, lora_file)
        return io.NodeOutput(merge(c, adapter, strength, models, interrupt))


class Extension(ComfyExtension):
    async def get_node_list(self):
        return [
            Load,
            Sampling,
            Prompt,
            Generate,
            Queue,
            Control,
            WriteScore,
            Plan,
            Editor,
            Transcribe,
            Cover,
            Retake,
            Resume,
            Read,
            Export,
            Artwork,
            History,
            Library,
            ScorePreview,
            Diagnostics,
            Release,
            TrainingData,
            RecordingItem,
            RecordingData,
            SelectCheckpoint,
            TrainLoRA,
            LoadLoRA,
            DualLoRA,
            CompareLoRA,
            RateLoRA,
            MergeLoRA,
        ]
