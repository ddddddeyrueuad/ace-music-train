"""ComfyUI execution adapter. No command lines, supervisor or model worker processes."""

from __future__ import annotations

from copy import deepcopy
from queue import Queue
from threading import RLock, Thread
from time import perf_counter

import torch

from .backend.audio import audio_handler
from .engine import Executor
from .pipeline import Pipeline

# ComfyUI's loaded-model list is shared across users of this Python interpreter.
_inference = RLock()


def host_device(cfg, mm):
    device = mm.get_torch_device()
    requested = cfg.get("device", "auto")
    if requested == "cpu":
        return torch.device("cpu")
    if requested not in ("auto", device.type):
        raise ValueError(f"ComfyUI is using {device}. Choose device=auto or cpu, or change ComfyUI's device.")
    if device.type not in ("cuda", "cpu", "mps"):
        raise ValueError(f"ACE does not support {device} in ComfyUI. Use device=cpu.")
    if device.type == "cuda" and cfg.get("gpu"):
        if cfg["gpu"] >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {cfg['gpu']} is not visible to ComfyUI")
        return torch.device("cuda", cfg["gpu"])
    return device


def cast_projections(module, ops):
    """Give ComfyUI ownership of linear weight paging without modifying global torch classes."""
    for parent in list(module.modules()):
        for name, layer in list(parent.named_children()):
            if type(layer) is not torch.nn.Linear:
                continue
            cast = ops.manual_cast.Linear(
                layer.in_features,
                layer.out_features,
                bias=layer.bias is not None,
                device="meta",
                dtype=layer.weight.dtype,
            )
            cast.weight = layer.weight
            cast.bias = layer.bias
            setattr(parent, name, cast.eval())


class Residency:
    """One patcher per inference stage. Avoid touching other extensions' loaded models on release."""

    def __init__(self, device, cfg):
        import comfy.model_management as mm
        import comfy.model_patcher as mp
        import comfy.ops as ops

        self.mm = mm
        self.ops = ops
        self.device = device
        self.low = cfg["low_vram"]
        self.patcher = getattr(mp, "CoreModelPatcher", mp.ModelPatcher)
        self.models = {}
        self.lock = RLock()
        self.active_lm = False
        self.last = None

    def register(self, name, model):
        if name != "decoder":
            cast_projections(model, self.ops)
        # PreTrainedModel.device is read-only. ModelPatcher needs a mutable
        # device field and must never overwrite the Transformers property.
        container = torch.nn.Module()
        container.add_module(name, model)
        self.models[name] = self.patcher(container, load_device=self.device, offload_device=torch.device("cpu"))

    def activate(self, name):
        with self.lock:
            if self.low and self.last and self.last != name and not (self.last == "lm" and self.active_lm):
                self.offload(self.last)
            needed = [self.models[name]]
            if self.active_lm and name != "lm":
                needed.append(self.models["lm"])
            # Only activations need an extra budget. ModelPatcher accounts for weights.
            self.mm.load_models_gpu(needed, memory_required=(1536 if name == "decoder" else 512) << 20)
            for patcher in needed:
                # The static patcher's partial-load path handles leaf parameters.
                # Qwen also reads non-leaf GDN biases, rotary and refiner buffers
                # directly. Do not move entire layers or touch paged Linear weights.
                if self.device.type != "cpu" and not getattr(patcher, "is_dynamic", lambda: False)():
                    for layer in patcher.model.modules():
                        for key, buf in layer.named_buffers(recurse=False):
                            if buf.device != self.device:
                                setattr(layer, key, buf.to(self.device))
                        if layer._modules and not hasattr(layer, "comfy_cast_weights"):
                            for param in layer.parameters(recurse=False):
                                if param.device != self.device:
                                    param.data = param.data.to(self.device)
            self.last = name

    def offload(self, name):
        patcher = self.models[name]
        loaded = getattr(self.mm, "current_loaded_models", None)
        if loaded is not None and not any(item.model is patcher for item in loaded):
            return
        unload = getattr(self.mm, "unload_model_and_clones", None)
        if unload is not None and self.device == self.mm.get_torch_device():
            unload(patcher)
        elif loaded is not None:
            # Older ComfyUI builds expose only free_memory and its keep list.
            keep = [item for item in loaded if item.model is not patcher]
            if len(keep) != len(loaded):
                self.mm.free_memory(1e30, self.device, keep_loaded=keep)

    def close(self):
        with self.lock:
            for name in self.models:
                self.offload(name)
            self.models.clear()
            if self.device.type != "cpu":
                self.mm.soft_empty_cache()


class Language:
    def __init__(self, args, memory):
        from .backend.pytorch.lm_transformers import AceMusicFlashTransformersLM

        self.memory = memory
        self.lm = AceMusicFlashTransformersLM(
            args.target, device="cpu", depth=args.config["loop_depth"], residency=memory,
        )
        if args.config.get("lora"):
            from .finetune.adapter import apply_runtime
            apply_runtime(args, self.lm.model, "lm")
        self.lm.device = memory.device
        # In streaming mode the audio thread can request new patchers while
        # the LM is still decoding. Only change residency between model calls.
        self.lm.forward_lock = memory.lock
        memory.register("lm", self.lm.model)
        self.ready = dict(
            backend="comfy",
            loop_depth=self.lm.loop_depth,
            weight_precision=args.config["disk_precision"].upper(),
            max_batch=1,
        )
        self.job = None

    def wait_ready(self):
        return self.ready

    def send(self, request):
        if "control" in request:
            self.lm.controls.apply(request)
        else:
            # The LM mutates ids while Pipeline consumes a second copy of the cursor.
            self.job = deepcopy(request)

    def stream(self):
        packets = Queue()
        job, self.job = self.job, None

        def emit(event, **data):
            packets.put(dict(event=event, **deepcopy(data)))

        def generate():
            try:
                with self.memory.lock:
                    self.memory.activate("lm")
                    self.memory.active_lm = True
                result = self.lm.run(job, emit)
                terminal = dict(event="result", **result)
            except self.memory.mm.InterruptProcessingException:
                terminal = dict(event="result", status="paused")
            except BaseException as exc:
                # Always unblock the pipeline's reader, even on a backend abort.
                terminal = dict(event="error", message=str(exc) or type(exc).__name__)
            finally:
                with self.memory.lock:
                    self.memory.active_lm = False
                    self.lm.masks.clear()
                    self.lm.model.loop_injection.write = None
            packets.put(terminal)

        reader = Thread(target=generate, name="ACE-language", daemon=True)
        reader.start()
        return packets, reader


class Audio:
    def __init__(self, args, memory):
        from .backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder
        from .backend.pytorch.dit import AceMusicFlashDiT

        self.memory = memory
        # Construct on CPU so the host can reclaim memory before the first upload.
        dit = AceMusicFlashDiT(args.dit, "cpu", activate=memory.activate)
        if args.config.get("lora"):
            from .finetune.adapter import apply_runtime
            apply_runtime(args, dit.model, "dit")
        dit.device = memory.device
        for name, (_, tower) in dit.encoders.items():
            memory.register(name, tower)
        memory.register("dit", dit.model)
        decoder = AceMusicFlashAudioDecoder(args.decoder, "cpu")
        decoder.device = memory.device
        if memory.device.type == "cuda" and args.config["decoder_half"]:
            decoder.half = True
            decoder.model.half()
        memory.register("decoder", decoder.model)
        self.handle = audio_handler(
            dit,
            decoder,
            backend="pytorch",
            to_array=lambda array: torch.from_numpy(array).to(memory.device),
            to_numpy=lambda value: torch.as_tensor(value).float().cpu().numpy(),
        )
        self.ready = dict(backend="pytorch", device=str(memory.device))

    def wait_ready(self):
        return self.ready

    def call(self, request):
        try:
            if "latent" in request:
                self.memory.activate("decoder")
            with torch.inference_mode():
                return self.handle(request)
        except self.memory.mm.InterruptProcessingException as exc:
            raise RuntimeError("ComfyUI interrupted ACE audio generation") from exc

    def send(self, request):
        self.prepared = self.call(request)

    def receive(self):
        return self.prepared


class ComfyPipeline(Pipeline):
    """Reuse the session protocol for streaming, checkpoints, cancellation and retakes."""

    def __init__(self, args, on_load):
        import comfy.model_management as mm

        self.memory = Residency(host_device(args.config, mm), args.config)
        self.args = args
        with _inference:
            super().__init__({}, args.out / "logs", staged=args.config["staged"], on_load=on_load, quiet=True)
        self.pause_lm = False

    def start(self, *names):
        for name, cls in (("lm", Language), ("audio", Audio)):
            start = perf_counter()
            facts = dict(
                event="model_load",
                name=name,
                backend="comfy",
                path=str(self.args.target if name == "lm" else self.args.models),
            )
            self.on_load(dict(facts, status="loading"))
            try:
                model = cls(self.args, self.memory)
            except Exception as exc:
                self.on_load(dict(facts, status="failed", seconds=perf_counter() - start, error=str(exc)))
                raise
            if name == "lm":
                self.workers["lm"] = model
            else:
                self.workers["dit"] = self.workers["decoder"] = model
            self.on_load(dict(facts, status="loaded", seconds=perf_counter() - start))

    def restart_exited(self):
        # No child processes. Residency.activate also reloads evicted patchers.
        pass

    def take_stage(self, stage):
        # ComfyUI handles movement between devices, independently of the streaming schedule.
        pass

    def run(self, session, packets=None):
        with _inference:
            try:
                super().run(session, packets)
            finally:
                if self.memory.low or session.status == "failed":
                    for name in self.memory.models:
                        self.memory.offload(name)
                    self.memory.last = None

    def close(self):
        with _inference:
            from .backend.pytorch.lm_transformers import _POSITIONS

            self.memory.close()
            self.workers.clear()
            _POSITIONS.clear()


class ComfyExecutor(Executor):
    def host_transcriber(self, folder):
        from .cover.host_transcription import choose
        return choose(folder)

    def report_hardware(self):
        # ComfyUI already selected the visible device. Never start a hardware probe.
        pass

    def build_pipeline(self):
        try:
            pipeline = ComfyPipeline(self.args, self.report_load)
        except (ImportError, AttributeError) as exc:
            raise RuntimeError(f"Check ComfyUI torch and Transformers Qwen3.5 compatibility: {exc}") from exc
        memory = pipeline.memory
        from .backend.pytorch.packed import PackedLinear

        packed = [m for m in memory.models["lm"].model.modules() if isinstance(m, PackedLinear)]
        self.info["model_management"] = dict(
            device=str(memory.device),
            patcher=type(memory.models["lm"]).__name__,
            dynamic=bool(getattr(memory.models["lm"], "is_dynamic", lambda: False)()),
            checkpoint=self.args.config["disk_precision"],
            lm_compute=("tiled_bf16" if any(m.kernel == "tiled" for m in packed)
                        else f"w{packed[0].bits}a16" if packed else "bf16"),
            packed_projections=len(packed),
            packed_kernels=sorted({m.kernel for m in packed}),
            packed_bytes=sum(m.weight.nbytes + m.groups.nbytes for m in packed),
        )
        return pipeline
