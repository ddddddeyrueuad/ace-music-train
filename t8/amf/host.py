"""ComfyUI request isolation and local automation routes. All heavy work runs off the event loop."""

from __future__ import annotations

import asyncio
import atexit
import hashlib
import json
import os
import re
import sys
import threading
from contextvars import ContextVar
from pathlib import Path
from urllib.parse import unquote
from uuid import uuid4

from aiohttp import web

from .assets import (
    MODEL_KEY,
    PYTHON,
    hardware,
    model_roots,
    recommend,
)
from .controller import Controller, same_options
from .loras import USE_ID
from .media import sheet_root, convert_score
from . import native as host_runtime
from .profile import markdown
from .runtime import inactive_options, model_status, resolve

_guard = threading.RLock()
_services = {}
_scope = ContextVar("amf_request_scope", default="default")


def namespace(user):
    return "default" if user == "default" else hashlib.sha256(user.encode()).hexdigest()


def home(owner):
    import folder_paths

    if owner != "default" and not re.fullmatch("[0-9a-f]{64}", owner):
        raise ValueError("Invalid user context")
    return Path(os.environ.get("AMF_DATA", Path(folder_paths.get_user_directory()) / "__amf")).resolve() / owner


def service(owner="default"):
    with _guard:
        if owner not in _services:
            base = home(owner)
            name = (base / "current").read_text("utf-8") if (base / "current").exists() else "library"
            if not re.fullmatch(r"[\w -]{1,80}", name):
                raise ValueError("Invalid library folder")
            _services[owner] = Controller(base / name)
        return _services[owner]


def shutdown():
    with _guard:
        for c in _services.values():
            c.download.cancel.set()
            c.release(force=True)


def save_settings(owner, c, data):
    with _guard:
        if _services.get(owner, c) is not c:
            raise RuntimeError("Library changed while saving settings. Reload the current settings.")
        saved = c.defaults()
    models = data.get("models", saved.get("models")) or "auto"
    launch = data.get("launch", saved.get("launch", {})) or {}
    # GET exposes the resolved directory at the top level and the user's choice
    # (possibly "auto") in launch. Allow an unchanged response to be saved back.
    if isinstance(launch, dict) and "models" in launch:
        launch = launch.copy()
        requested = launch.pop("models")
        if (
            "models" not in data
            or models == resolve(c.settings())["models"]
            and requested == c.settings()["models"]
        ):
            models = requested
    allowed = {
        "mode",
        "loop_depth",
        "precision",
        "low_vram",
        "split_vocab",
        "decoder_half",
        "staged",
        "runtime",
        "audio_backend",
        "device",
        "gpu",
        "kv_mib",
        "gpu_share",
        "audio_gib",
        "drafter",
        "draft_text",
        "draft_music",
        "full_warmup",
        "compile_audio",
    }
    if not isinstance(launch, dict) or not set(launch) <= allowed:
        raise ValueError("Invalid engine settings")
    resolve(dict(launch, models=models))
    base = home(owner)
    out = Path(data.get("audio") or c.out).resolve()
    if out.parent != base or out.name.casefold() == "current" or not re.fullmatch(r"[\w -]{1,80}", out.name):
        raise ValueError(f"Choose a folder directly under {base} or configure AMF_DATA")
    with _guard, c.lock:
        if _services.get(owner, c) is not c or saved != c.defaults():
            raise RuntimeError("Library changed while saving settings. Reload the current settings.")
        settings = dict(models=models, audio=str(out), launch=launch)
        if out == c.out:
            if models == saved.get("models", "auto") and launch == saved.get("launch", {}):
                return {"restarting": False}
            c.release()
            c.store.write("settings", settings)
        else:
            marker = base / ("current-" + uuid4().hex + ".tmp")
            replacement = Controller(out)
            try:
                marker.write_text(out.name, "utf-8")
                c.release()
                previous = replacement.store.read("settings")
                replacement.store.write("settings", settings)
                try:
                    marker.replace(base / "current")
                except BaseException:
                    if previous is None:
                        with replacement.store.db:
                            replacement.store.db.execute("DELETE FROM kv WHERE name='settings'")
                    else:
                        replacement.store.write("settings", previous)
                    raise
            except BaseException:
                replacement.store.close()
                raise
            finally:
                marker.unlink(missing_ok=True)
            replacement.download = c.download
            _services[owner] = replacement
            c.store.close()
    return {"restarting": True}


def diagnostics(c, verify=False, runtime=None):
    with c.lock:
        if runtime is not None:
            cfg, source = c.select(runtime), "node"
        elif c.engine and not c.engine.closed:
            cfg, source = c.config.copy(), "active"
        else:
            cfg, source = resolve(c.settings()), "settings"
        state = c.snapshot()
        active = c.config is not None and same_options(c.config, cfg, inactive_options(cfg))
        errors = c.report_errors.copy()
    log = c.out / "engine.log"
    tail = ""
    native = cfg["runtime"] == "comfy"
    if not native and log.exists():
        try:
            with log.open("rb") as f:
                f.seek(max(0, log.stat().st_size - 6400))
                tail = f.read().decode(errors="replace")
        except OSError as exc:
            tail = str(exc)
    model = model_status(cfg, verify)
    issues = host_runtime.host_issues() if native or "comfy.model_management" in sys.modules else []
    return dict(
        python=sys.executable if native else str(PYTHON),
        installed=not issues if native else PYTHON.is_file(),
        in_process=native,
        dependency_issues=issues,
        comfy_available="comfy.model_management" in sys.modules and not issues,
        model_management=state.get("model_management") if native and active else None,
        config_source=source,
        readiness=state["readiness"],
        config=cfg,
        roots=list(map(str, model_roots())),
        model=model,
        download=c.download.state.copy(),
        report_errors=errors,
        log=tail,
        transcriber=str(sheet_root()),
        transcription=host_runtime.transcription_status(sheet_root()) if native else dict(in_process=False),
    )


def dispatch(owner, path, method, q, data, headers):
    c = service(owner)
    s = c.store
    post = method == "POST"
    if path == "identity" and not post:
        return {"service": "comfyui-amf", "version": "1.7.3"}
    if path == "info" and not post:
        return c.snapshot()
    if path == "startup" and not post:
        with c.lock:
            return {**c.startup, **c.snapshot()}
    if path == "launch" and not post:
        hw = hardware()
        defaults = c.settings()
        return dict(
            hardware=hw,
            recommended=recommend(next(iter(hw["gpus"]), {})),
            mode=defaults.get("mode", "auto"),
            loop_depth=defaults.get("loop_depth", 2),
            applied=c.config or defaults,
            saved=defaults,
        )
    if path == "settings":
        if post:
            return save_settings(owner, c, data)
        settings = c.settings()
        return dict(models=resolve(settings)["models"], audio=str(c.out), launch=settings)
    if path == "diagnostics" and not post:
        return diagnostics(c, q.get("verify") == "1")
    if path == "models/download" and post:
        if data.get("cancel"):
            c.download.cancel.set()
            return {"cancelling": True}
        cfg = resolve(c.settings())
        return c.download.start(Path(cfg["models"]), cfg["disk_precision"], cfg["drafter"])
    if path == "model/wake" and post:
        c.open_engine(c.settings(), wake=True)
        return dict(accepted=True)
    if path == "model/initialize" and post:
        with c.lock:
            if c.snapshot()["busy"] or not c.info.get("can_initialize"):
                raise RuntimeError("Reload requires an idle MLX engine")
            bits = int(data["weight_bits"])
            answer = c.engine.call("initialize", {"weight_bits": bits})
            c.config["precision"] = {"BF16": "bf16", "8-bit": "int8", "4-bit": "int4"}[answer["flash_precision"]]
            c.selection = None
            return answer
    if path == "shutdown" and post:
        c.release()
        return {"shutting_down": True}
    if path == "cover" and not post:
        return c.sheet_status()
    if path == "cover/setup" and post:
        return c.sheet_status(data.get("folder"))
    if path == "legacy/import" and post:
        return c.import_legacy(report=True)
    if path in ("notation/abc", "notation/musicxml", "notation/midi") and post:
        kind = path.split("/")[1]
        score = data.get("abc")
        if not isinstance(score, str) or not score.strip() or len(score.encode()) > 2_000_000:
            raise ValueError("Enter a non-empty score up to 2 MB")
        suffix = "mid" if kind == "midi" else kind
        return web.Response(
            body=convert_score(score, kind),
            content_type="application/octet-stream",
            headers={"Content-Disposition": f'attachment; filename="score.{suffix}"'},
        )
    if path == "sessions":
        return c.submit(data) if post else s.listing(q)
    if path == "library/upload" and post:
        return c.import_audio(
            data, unquote(headers.get("X-Filename", "song.wav")), unquote(headers.get("X-Workspace", "default"))
        )
    if path == "library":
        return s.collections(data if post else None)
    if path == "prompts":
        return s.prompts(data if post else None)
    if path == "profile/options" and not post:
        return c.open_engine().call("profile_options")
    if path == "profile":
        return c.benchmark(data) if post else c.profile(q.get("id"), q.get("compare"), q.get("compact") == "1")
    if path == "profile/stop" and post:
        return c.stop_profile(data["id"])
    if path == "profile/history" and not post:
        return c.history()
    if path == "profile/report.md" and not post:
        return web.Response(
            text=markdown(c.profile(q.get("id"))),
            content_type="text/markdown",
            headers={"Content-Disposition": "attachment; filename=amf-report.md"},
        )
    m = re.fullmatch(r"sessions/([a-f0-9]{32})(?:/([\w.]+))?", path)
    if not m:
        raise KeyError("Unknown AMF endpoint")
    sid, op = m.groups()
    if post:
        if op in ("pause", "resume", "stop", "retake"):
            return c.control(sid, op, data)
        if op == "score":
            return c.score(sid)
        if op == "song":
            return s.change_song(sid, data)
        if op == "cover":
            return c.artwork(sid, data)
        if op == "metrics":
            with c.lock:
                j = s.get(sid)
                j.setdefault("browser", {})[str(data["kind"])[:40]] = float(data["seconds"])
                s.save(j)
            return {"accepted": True}
    elif op is None:
        return s.public(s.get(sid))
    elif op == "events":
        return s.events(sid, q.get("since", 0))
    elif op == "pcm":
        mix = q.get("mix", "track" if s.get(sid)["status"] in ("complete", "stopped") else "preview")
        return web.Response(
            body=c.playback(sid, int(q["start"]), int(q["end"]), mix), content_type="application/octet-stream"
        )
    elif op == "cover":
        return web.FileResponse(c.artwork(sid))
    elif op in ("wav", "flac", "mp3", "abc", "midi", "musicxml", "json"):
        asset = c.export_asset(sid, op)
        headers = {
            "Content-Disposition": f'attachment; filename="{sid}{asset.suffix}"',
            "Cache-Control": "no-store",
        }
        if isinstance(asset.content, Path):
            return web.FileResponse(asset.content, headers=headers)
        # Text and notation can change while aiohttp waits to send a response.
        mime = {
            "json": "application/json",
            "abc": "text/plain",
            "midi": "audio/midi",
            "musicxml": "application/vnd.recordare.musicxml+xml",
        }
        return web.Response(
            body=asset.content, content_type=mime[op], headers=headers, charset="utf-8" if op == "abc" else None
        )
    raise KeyError("Unsupported operation")


async def serve(request):
    try:
        from server import PromptServer

        owner = namespace(PromptServer.instance.user_manager.get_request_user_id(request))
        path = request.match_info["tail"]
        data = None
        if request.method == "POST":
            upload = path == "library/upload"
            picture = bool(re.fullmatch("sessions/[0-9a-f]{32}/cover", path))
            limit = 300_000_000 if upload else 24_000_000 if picture else 4 * 1024 * 1024
            body = bytearray()
            async for block in request.content.iter_chunked(1 << 20):
                if len(body) + len(block) > limit:
                    raise ValueError("Request exceeds file size limit")
                body.extend(block)
            data = bytes(body) if upload or picture else json.loads(body or b"{}")
            if not (upload or picture or isinstance(data, dict)):
                raise ValueError("Expected a JSON object")
        result = await asyncio.to_thread(
            dispatch, owner, path, request.method, dict(request.query), data, request.headers
        )
        if isinstance(result, web.StreamResponse):
            return result
        return web.json_response(result, headers={"Cache-Control": "no-store"})
    except Exception as exc:
        install = "Install SheetSage2 first" in str(exc)
        status = (
            409
            if install
            else 404
            if isinstance(exc, KeyError)
            else 400
            if isinstance(exc, (ValueError, TypeError))
            else 503
        )
        return web.json_response(dict(error=str(exc), install=install), status=status)


def mark_prompt(payload):
    prompt = payload.get("prompt") or {}
    if not any(str(n.get("class_type", "")).startswith("AMF_") for n in prompt.values()):
        return payload

    # Keep the original ID widget in its serialized position for 1.6 workflows.
    # File-only API prompts need no placeholder ID or dependency on an old training link.
    for node in prompt.values():
        if node.get("class_type") not in ("AMF_LoadLoRA", "AMF_CompareLoRA", "AMF_MergeLoRA"):
            continue
        inputs = node.get("inputs")
        if isinstance(inputs, dict):
            file = inputs.get("lora_file")
            if isinstance(file, str) and file and file != USE_ID:
                node["inputs"] = {**inputs, "adapter": ""}

    if not isinstance(payload.get("extra_data"), dict):
        payload["extra_data"] = {}
    extra = payload["extra_data"]
    if not isinstance(extra.get("extra_pnginfo"), dict):
        extra["extra_pnginfo"] = {}
    metadata = extra["extra_pnginfo"]
    metadata["_amf_user"] = _scope.get()

    # ComfyUI broadcasts progress for clientless API runs but sends no matching
    # completion. An open copy of that workflow can then ignore its own previews.
    workflow = metadata.get("workflow")
    stamp = payload.get("workflow_metadata")
    if payload.get("client_id") is None and (
        (isinstance(workflow, dict) and workflow.get("id"))
        or (isinstance(stamp, dict) and stamp.get("workflow_id"))
    ):
        # Keep the request headless. Comfy copies a top-level client_id (even
        # null) over extra_data, so remove only an explicit null here.
        payload.pop("client_id", None)
        if extra.get("client_id") is None:
            extra["client_id"] = f"amf-api-{uuid4().hex}"
    return payload


def register(server):
    import folder_paths

    folder_paths.add_model_folder_path(MODEL_KEY, str(Path(folder_paths.models_dir) / MODEL_KEY))
    if not server or getattr(server, "_amf_extension", False):
        return
    server._amf_extension = True
    server.routes.get("/amf/api/{tail:.*}")(serve)
    server.routes.post("/amf/api/{tail:.*}")(serve)

    @web.middleware
    async def scope(request, handler):
        if request.method != "POST" or request.path not in ("/prompt", "/api/prompt"):
            return await handler(request)
        marker = _scope.set(namespace(server.user_manager.get_request_user_id(request)))
        try:
            return await handler(request)
        finally:
            _scope.reset(marker)

    server.app.middlewares.append(scope)
    server.add_on_prompt_handler(mark_prompt)
    atexit.register(shutdown)
