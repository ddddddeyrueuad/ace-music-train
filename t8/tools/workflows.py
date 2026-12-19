"""Generate matching LiteGraph and /prompt examples using a running ComfyUI schema snapshot."""

from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.request import urlopen
from uuid import NAMESPACE_URL, uuid5

ROOT = Path(__file__).resolve().parents[1]
snapshot = Path(os.getenv("AMF_SCHEMA", str(ROOT / ".dev/schema.json")))
if snapshot.is_file():
    SCHEMA = json.loads(snapshot.read_text("utf-8"))
else:
    base = os.environ.get("AMF_TEST_URL", "http://127.0.0.1:8297").rstrip("/")
    with urlopen(base + "/api/object_info", timeout=90) as response:
        SCHEMA = json.load(response)
EXAMPLES = ROOT / "examples"
ABC = """X:1
T:Morning light
M:4/4
L:1/8
Q:1/4=96
K:C
"C"C2 E2 G2 c2 | "Am"B2 A2 G4 | "Dm"F2 A2 d2 c2 | "G"B2 A2 G4 |
"C"E2 G2 c4 | "Am"B2 A2 E4 | "G"D2 F2 G2 B2 | "C"c8 |]"""
PIANO = "Warm jazz piano trio, brushed drums, instrumental"


class Graph:
    def __init__(self):
        self.nodes = []
        self.links = []
        self.prompt = {}

    def add(self, cls, x, y, **fields):
        schema = SCHEMA[cls]
        ident = len(self.nodes) + 1
        sockets = []
        values = []
        raw = {}
        for kind in ("required", "optional"):
            for key, spec in schema["input"].get(kind, {}).items():
                name = spec[0]
                opts = spec[1] if len(spec) > 1 else {}
                primitive = name in ("INT", "FLOAT", "STRING", "BOOLEAN", "COMBO")
                if name == "COMFY_DYNAMICCOMBO_V3":
                    primitive = True
                    assert key == "format" and fields.get(key) == "flac"
                default = opts.get("default")
                if name == "COMBO" and default is None:
                    default = opts["options"][0]
                value = fields.get(key, default)
                linked = isinstance(value, tuple)
                if linked or not primitive:
                    slot = {"name": key, "type": name, "link": None}
                    if kind == "optional":
                        slot["shape"] = 7
                    if primitive:
                        slot["widget"] = {"name": key}
                    if linked:
                        src, output = value
                        source = self.nodes[src - 1]["outputs"][output]
                        assert name == "*" or source["type"] == name, (source, name)
                        link = len(self.links) + 1
                        source["links"].append(link)
                        slot["link"] = link
                        self.links.append([link, src, output, ident, len(sockets), source["type"]])
                        raw[key] = [str(src), output]
                    sockets.append(slot)
                if primitive:
                    # Leave local vs shared export to the host's single/multi-user default.
                    if cls == "AMF_TrainLoRA" and key in ("save_lora", "lora_name") and key not in fields:
                        continue
                    values.append(default if linked else value)
                    if key == "seed":
                        values.append("fixed")
                    if not linked and (kind == "required" or key in fields):
                        raw[key] = value
        assert not fields.keys() - raw.keys(), (cls, fields.keys() - raw.keys())
        outputs = [
            dict(name=n, type=t, links=[], slot_index=i)
            for i, (n, t) in enumerate(zip(schema["output_name"], schema["output"]))
        ]
        size = {
            "PreviewAny": [420, 255],
            "PreviewAudio": [382, 165],
            "SaveAudioAdvanced": [382, 215],
            "AMF_TrainingData": [395, 465],
            "AMF_RecordingData": [410, 660],
            "AMF_RecordingItem": [410, 580],
            "AMF_SelectCheckpoint": [350, 230],
            "AMF_TrainLoRA": [355, 520],
            "AMF_LoadLoRA": [365, 195],
            "AMF_DualLoRA": [435, 245],
            "AMF_CompareLoRA": [380, 390],
            "AMF_RateLoRA": [390, 290],
            "AMF_MergeLoRA": [395, 265],
            "AMF_History": [340, 235],
            "AMF_Library": [356, 232],
            "AMF_Diagnostics": [300, 120],
            "AMF_Export": [342, 176],
            "AMF_ScorePreview": [410, 330],
            "AMF_Load": [350, 380],
            "AMF_Sampling": [350, 365],
            "AMF_Prompt": [370, 550],
            "AMF_Queue": [410, 456],
            "AMF_Generate": [438, 544],
            "AMF_Cover": [410, 700],
            "AMF_WriteScore": [410, 440],
            "AMF_Plan": [410, 440],
            "AMF_ScoreEditor": [400, 480],
            "AMF_Retake": [380, 420],
            "PreviewImage": [340, 390],
            "LoadAudio": [344, 218],
        }.get(cls, [340, 265])
        self.nodes.append(
            dict(
                id=ident,
                type=cls,
                pos=[x, y],
                size=size,
                flags={},
                order=ident - 1,
                mode=0,
                inputs=sockets,
                outputs=outputs,
                properties={"Node name for S&R": cls},
                widgets_values=values,
            )
        )
        self.prompt[str(ident)] = {"class_type": cls, "inputs": raw}
        return ident

    def audio(self, source, x=540, y=90, export=False):
        self.add("PreviewAudio", x, y, audio=(source, 0))
        if export:
            self.add("AMF_Export", x, y + 345, session=(source, 5), format="flac")

    def save(self, name):
        if name.startswith(("01-", "17-")):
            for n in self.nodes:
                n["size"][0] = 498 if n["type"] == "AMF_Generate" else 434
                if n["type"] != "AMF_Generate":
                    n["pos"][0] = 655
                if n["type"] == "PreviewAny":
                    n["size"][1] = 135
                    n["pos"][1] = 564
                    n["title"] = "会话 ID · Session ID"
        width = max(n["pos"][0] + n["size"][0] for n in self.nodes)
        height = max(n["pos"][1] + n["size"][1] for n in self.nodes)
        scale = round(min(1.06, 1220 / (width + 55), 720 / (height + 12)), 2)
        center = 542 if name.startswith("01-") else 657
        if name.startswith("01-"):
            scale = 0.88
        graph = dict(
            id=str(uuid5(NAMESPACE_URL, "acemusic.ai/comfy/" + name)),
            revision=0,
            last_node_id=len(self.nodes),
            last_link_id=len(self.links),
            nodes=self.nodes,
            links=self.links,
            groups=[],
            config={},
            extra={"ds": {"scale": scale, "offset": [round(center / scale - width / 2), round(135 / scale - 60)]}},
            version=0.4,
        )
        for path, data in ((EXAMPLES, graph), (EXAMPLES / "api", self.prompt)):
            path.mkdir(exist_ok=True, parents=True)
            (path / (name + ".json")).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", "utf-8")


def generate():
    g = Graph()
    a = g.add(
        "AMF_Generate", 60, 90, caption="Warm jazz piano trio, brushed drums, instrumental", seed=42, duration=6
    )
    g.add("PreviewAudio", 590, 90, audio=(a, 0))
    g.add("SaveAudioAdvanced", 590, 336, audio=(a, 0), filename_prefix="audio/ACE", format="flac")
    g.add("PreviewAny", 590, 640, source=(a, 5))
    g.save("01-quick-start")
    g = Graph()
    g.add("AMF_Load", 50, 90)
    g.add("AMF_Sampling", 460, 90, bpm=96, keyscale="C major", timesignature="4", sampler="ab3", steps=15)
    a = g.add(
        "AMF_Generate",
        880,
        90,
        caption="Indie folk duet, acoustic guitar, warm close harmonies, gentle hand percussion",
        lyrics="[Verse]\n灯光落在你的肩头\nWe watch the water turn to gold\n\n[Chorus]\n和我一起走\nFollow the river home",
        write_score=True,
        duration=51.2,
        seed=42,
        runtime=(1, 0),
        sampling=(2, 0),
    )
    g.audio(a, 1370, 90, True)
    g.save("02-arrangement-duet")
    g = Graph()
    a = g.add("AMF_WriteScore", 60, 90, caption="Solo violin, a gentle waltz in a quiet hall", seed=12)
    g.add("AMF_Export", 545, 90, session=(a, 4), format="abc")
    g.add("PreviewAny", 545, 365, source=(a, 0))
    g.save("03-score-only")
    g = Graph()
    a = g.add("AMF_ScoreEditor", 60, 90, original=ABC)
    b = g.add("AMF_Generate", 535, 90, score=(a, 0), duration=20, seed=84, write_score=True)
    g.audio(b, 1020)
    g.save("04-edit-abc")
    g = Graph()
    a = g.add("LoadAudio", 50, 90, audio="AMF-Riff.wav")
    b = g.add("AMF_Transcribe", 470, 90, audio=(a, 0))
    c = g.add(
        "AMF_Cover",
        900,
        90,
        session=(b, 3),
        caption="Rhodes piano, soft Latin percussion, instrumental bossa nova",
        seed=12,
    )
    g.audio(c, 1380)
    g.save("05-transcribe-cover")
    g = Graph()
    a = g.add("AMF_Prompt", 50, 90, identifier="051")
    b = g.add("AMF_Sampling", 490, 90, concurrency=3)
    c = g.add(
        "AMF_Generate", 920, 90, caption=(a, 0), lyrics=(a, 1), batch=3, seed=42, sampling=(b, 0), duration=30.76
    )
    g.audio(c, 1400, 90, True)
    g.save("06-batch-chinese")
    for name, cls in (("07-resume", "AMF_Resume"), ("08-retake", "AMF_Retake"), ("09-reopen", "AMF_ReadSession")):
        g = Graph()
        h = g.add(
            "AMF_History",
            60,
            90,
            status={"AMF_Resume": "paused", "AMF_Retake": "retake_2s", "AMF_ReadSession": "audio"}[cls],
        )
        a = g.add(cls, 485, 90, session=(h, 0), **({"seconds": 2} if cls == "AMF_Retake" else {}))
        g.audio(a, 960)
        g.add("PreviewAny", 60, 435, source=(h, 1))
        g.nodes[-1]["size"] = [348, 230]
        if cls == "AMF_ReadSession":
            b = g.add("AMF_Artwork", 522, 430, session=(a, 5))
            g.add("PreviewImage", 960, 350, images=(b, 0))
            g.nodes[-1]["size"] = [320, 270]
        g.save(name)
    g = Graph()
    a = g.add("AMF_Plan", 60, 90, caption=PIANO, seed=42, duration=6)
    g.add("AMF_Export", 545, 90, session=(a, 4), format="json")
    g.add("PreviewAny", 545, 365, source=(a, 1))
    g.save("10-plan")
    g = Graph()
    a = g.add("AMF_Diagnostics", 60, 90)
    g.add("PreviewAny", 430, 90, source=(a, 0))
    g.nodes[-1]["size"] = [700, 510]
    g.save("11-diagnostics")
    g = Graph()
    a = g.add(
        "AMF_Load",
        60,
        90,
        runtime="comfy",
        precision="auto",
        low_vram="on",
        staged="on",
        decoder_half="on",
        compile_audio="off",
    )
    b = g.add("AMF_Generate", 490, 90, runtime=(a, 0), caption=PIANO, duration=6, seed=42)
    g.audio(b, 980, 90, True)
    g.add("AMF_Release", 1390, 435, after=(4, 0))
    g.save("12-staged-low-memory")
    g = Graph()
    g.add("AMF_Queue", 60, 90, caption="Bossa nova trio, soft nylon guitar, acoustic bass", seed=42, duration=51.2)
    g.add("PreviewAny", 555, 90, source=(1, 0))
    g.nodes[-1]["title"] = "会话 ID · Session ID"
    g.save("13-background")
    g = Graph()
    ctrl = g.add("AMF_Control", 60, 90, session="", action="wait")
    g.add("PreviewAny", 60, 425, source=(ctrl, 1))
    read = g.add("AMF_ReadSession", 490, 90, session=(ctrl, 0))
    g.audio(read, 925, 90, True)
    g.save("14-wait-and-export")
    g = Graph()
    a = g.add("AMF_ScoreEditor", 45, 90, original=ABC)
    b = g.add("AMF_ScorePreview", 520, 90, abc=(a, 0))
    g.nodes[-1]["size"] = [310, 240]
    g.add("PreviewImage", 925, 90, images=(b, 0))
    g.nodes[-1]["size"] = [470, 402]
    g.add("PreviewAudio", 520, 410, audio=(b, 1))
    g.nodes[-1]["size"] = [315, 170]
    g.save("15-sheet-and-audio")
    g = Graph()
    a = g.add("AMF_Library", 55, 90, action="list")
    g.add("PreviewAny", 490, 90, source=(a, 0))
    g.save("16-library")
    g = Graph()
    a = g.add(
        "AMF_Generate",
        60,
        90,
        caption="Acoustic folk-pop, warm lead vocals, soft fingerpicked guitar",
        lyrics="[Verse]\n风吹过河堤，晚霞落在窗前\n[Chorus]\n我们沿着小路，慢慢走到明天",
        duration=30,
        seed=43,
    )
    g.add("PreviewAudio", 570, 90, audio=(a, 0))
    g.add("SaveAudioAdvanced", 570, 345, audio=(a, 0), filename_prefix="audio/ACE", format="flac")
    g.save("17-chinese-vocal")
    training_examples()


def training_examples():
    g = Graph()
    data = g.add("AMF_TrainingData", 40, 80, task="music")
    train = g.add("AMF_TrainLoRA", 485, 80, dataset=(data, 0))
    g.add("PreviewAny", 900, 80, source=(train, 0))
    g.nodes[-1].update(size=[390, 150], title="保存适配器 ID · Keep this adapter ID")
    g.add("PreviewAny", 900, 300, source=(train, 1))
    g.nodes[-1]["size"] = [390, 330]
    g.add("PreviewAny", 40, 610, source=(data, 1))
    g.nodes[-1]["size"] = [395, 160]
    g.save("18-train-lora")
    g = Graph()
    base = g.add("AMF_Load", 40, 80, runtime="comfy", precision="bf16")
    adapter = g.add("AMF_LoadLoRA", 470, 80, runtime=(base, 0))
    generate = g.add("AMF_Generate", 875, 80, runtime=(adapter, 0), caption=PIANO, duration=12, seed=42)
    g.add("PreviewAudio", 460, 350, audio=(generate, 0))
    g.save("19-apply-lora")
    g = Graph()
    pair = g.add("AMF_CompareLoRA", 45, 80, split="train")
    for i, name in enumerate(("A", "B")):
        g.add("PreviewAudio", 490, 80 + i * 235, audio=(pair, i))
        g.nodes[-1]["title"] = name
    g.add("PreviewAny", 920, 80, source=(pair, 2))
    g.nodes[-1].update(size=[380, 150], title="盲听 ID · Copy to workflow 21")
    g.add("PreviewAny", 920, 290, source=(pair, 3))
    g.nodes[-1]["size"] = [380, 310]
    g.save("20-blind-listening")
    for name, node in (("21-listening-notes", "AMF_RateLoRA"), ("22-merge-lora", "AMF_MergeLoRA")):
        g = Graph()
        result = g.add(node, 65, 80)
        g.add("PreviewAny", 525, 80, source=(result, 0))
        g.save(name)
    full_song()
    scored_training()


def full_song():
    g = Graph()
    audio = g.add("LoadAudio", 40, 80, audio="")
    g.nodes[-1]["title"] = "上传有授权的整首歌 · Upload your song"
    source = g.add("AMF_RecordingData", 40, 365, audio=(audio, 0), task="dit")
    train = g.add("AMF_TrainLoRA", 510, 80, dataset=(source, 0))
    g.add("PreviewAny", 510, 650, source=(train, 0))
    g.nodes[-1].update(size=[355, 145], title="适配器 ID · Use again in 19 / 20")
    pair = g.add("AMF_CompareLoRA", 930, 80, adapter=(train, 0), split="train", seconds=0, seed=2026)
    g.add("PreviewAny", 930, 530, source=(pair, 2))
    g.nodes[-1].update(size=[380, 145], title="盲听 ID · Reveal in 21")
    for i, title in enumerate(("A", "B")):
        g.add("PreviewAudio", 1370, 80 + i * 255, audio=(pair, i))
        g.nodes[-1]["title"] = title
    g.save("23-full-song-training")


def scored_training():
    g = Graph()
    first = g.add("LoadAudio",40,80,audio="")
    second = g.add("LoadAudio",500,80,audio="")
    for idx,track in enumerate(g.nodes,1):
        track["title"] = f"录音 {idx} · Track {idx}"
    prev = g.add("AMF_RecordingItem",40,360,audio=(first,0),song="song-1")
    source = g.add("AMF_RecordingData",500,360,audio=(second,0),previous=(prev,0),
                   task="music",song="song-2",validation=0.5)
    g.nodes[-1]["title"]="填写录音对应的 ABC 和授权 · Music"
    fit = g.add("AMF_TrainLoRA",965,80,dataset=(source,0),rank="32",layers="4",lr=0.00004,
                train_steps=96,save_every=24,patience=2)
    g.add("PreviewAny",965,645,source=(fit,1))
    g.nodes[-1].update(size=[360,380],title="训练记录与保存步数 · Checkpoints")
    pick = g.add("AMF_SelectCheckpoint",1375,80,report=(fit,1),checkpoint_step=-1)
    g.add("PreviewAny",1375,375,source=(pick,0))
    g.nodes[-1].update(size=[355,175],title="权重 ID · 用于 19 / 20 / 25")
    g.save("24-score-conditioned-training")
    g = Graph()
    lm = g.add("AMF_LoadLoRA",40,80,strength=0.1)
    g.nodes[-1]["title"]="音乐权重 · Music"
    dit = g.add("AMF_LoadLoRA",40,340,runtime=(lm,0),strength=1.)
    g.nodes[-1]["title"]="声学权重 · DiT"
    song=g.add("AMF_Generate",470,80,runtime=(dit,0),caption=PIANO,duration=20,seed=702,score=ABC)
    g.add("PreviewAudio",980,80,audio=(song,0))
    g.add("PreviewAny",980,340,source=(dit,1))
    g.save("25-dual-lora")
    g = Graph()
    pair = g.add("AMF_DualLoRA", 40, 80, music_strength=0.27, dit_strength=0.80)
    song = g.add("AMF_Generate", 540, 80, runtime=(pair, 0), duration=20, seed=702,
                 caption="Mandarin pop, warm vocal, acoustic guitar, soft piano, 88 BPM",
                 lyrics="[Verse]\n晚风吹过旧车站\n你把星光装进口袋\n[Chorus]\n等第一班清晨醒来\n我们沿着海岸看花开")
    g.add("PreviewAudio", 1040, 80, audio=(song, 0))
    g.add("PreviewAny", 40, 405, source=(pair, 1))
    g.nodes[-1].update(size=[435, 220], title="加载配置 · Active adapters")
    g.save("26-lora-files")


if __name__ == "__main__":
    generate()
