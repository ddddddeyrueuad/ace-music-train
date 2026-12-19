"""Twenty native AUDIO, IMAGE and export checks on the isolated CPU installation."""

from io import BytesIO
import json
from pathlib import Path
from uuid import uuid4
import wave

import numpy as np
from PIL import Image

from native_smoke import api, base, execute, s, simple, text, value

sandbox = Path(".dev/native-sandbox").resolve()
library = sandbox / "user/ACE/default/library"
if (
    base != "http://127.0.0.1:8298/"
    or Path(s.get(api + "settings", timeout=10).json()["audio"]).resolve() != library
):
    raise RuntimeError("This test is only for the isolated native-sandbox installation")


def read(route, **params):
    reply = s.get(api + "sessions/" + route, params=params, timeout=30)
    reply.raise_for_status()
    return reply


def write_wav(path, rate, stereo, token):
    # 24-bit PCM exercises weak signals smaller than the original 16-bit quantization step.
    t = np.arange(rate, dtype=np.float64) / rate
    amplitude = 8 if rate == 48000 else 1 << 20
    frequency = 240 + int(token[:4], 16) % 900
    left = np.rint(amplitude * np.sin(2 * np.pi * frequency * t)).astype("<i4")
    # The reference cache persists between runs. A tone from a 900 Hz range can
    # collide with an earlier song whose custom cover was already set.
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(token), dtype=np.uint8))
    left[: len(bits)] = np.where(bits, amplitude, -amplitude)
    pcm = np.column_stack((left, -left)) if stereo else left[:, None]
    with wave.open(str(path), "wb") as wav:
        wav.setparams((pcm.shape[1], 3, rate, 0, "NONE", "NONE"))
        wav.writeframes(pcm.view(np.uint8).reshape(-1, 4)[:, :3].tobytes())
    return pcm.astype(np.float32) / (1 << 23)


def cycle(i, rate, stereo, fmt):
    n = i * 5
    token = uuid4().hex
    sound = sandbox / "input" / ("media-" + token + ".wav")
    picture = sound.with_suffix(".png")
    size, color = (37 + i, 29 + i), (i * 31, 92 + i, 154)
    try:
        original = write_wav(sound, rate, stereo, token)
        Image.new("RGB", size, color).save(picture)
        graph = {
            "1": simple("LoadAudio", audio=sound.name),
            "2": simple("AMF_Transcribe", session="", audio=["1", 0]),
            "3": text("2", 3),
            "4": text("2", 0),
        }
        result = execute("load and transcribe", graph)
        sid = value(result, "3")
        job = read(sid).json()
        assert job["status"] == "complete" and job["samples"] == 48000
        assert job["abc"] == value(result, "4") and job["abc"].startswith("X:")
        audio = np.frombuffer(read(sid + "/pcm", mix="preview", start=0, end=48000).content, dtype="<f4").reshape(
            -1, 2
        )
        assert audio.shape == (48000, 2) and np.isfinite(audio).all() and audio.any()
        assert np.array_equal(audio[:, 0], -audio[:, 1] if stereo else audio[:, 1])
        if rate == 48000:
            assert np.array_equal(audio, original)
        print("ROUND", n + 1, rate, "stereo" if stereo else "mono", job["samples"], "frames")

        graph.update(
            {
                "5": simple("AMF_ReadSession", session=["2", 3]),
                "6": simple("PreviewAudio", audio=["5", 0]),
                "7": simple("AMF_Artwork", session=["5", 5]),
                "8": simple("PreviewImage", images=["7", 0]),
            }
        )
        again = execute("reuse reference, preview audio and automatic cover", graph)
        assert value(again, "3") == sid and value(again, "4") == job["abc"]
        assert again["6"]["audio"] and again["8"]["images"]
        print("ROUND", n + 2, "reference reused", sid)

        art = {
            "1": simple("LoadImage", image=picture.name),
            "2": simple("AMF_Artwork", session=sid, image=["1", 0]),
            "3": simple("PreviewImage", images=["2", 0]),
        }
        assert execute("set native cover", art)["3"]["images"]
        custom = read(sid).json()
        assert custom["song"]["cover"] != job["song"]["cover"]
        with Image.open(BytesIO(read(sid + "/cover").content)) as img:
            assert img.size == size and img.getpixel((1, 1)) == color
        print("ROUND", n + 3, "saved cover", size)

        folder = library / "versions" / sid
        covers = set(folder.glob("cover-*.png"))
        assert execute("repeat same cover", art)["3"]["images"]
        assert read(sid).json() == custom and set(folder.glob("cover-*.png")) == covers
        print("ROUND", n + 4, "same cover and timestamp")

        out = execute(
            "export with JSON",
            {
                "1": simple("AMF_Export", session=sid, format=fmt, prefix="media", metadata=True),
                "2": text("1", 0),
            },
        )
        path = Path(value(out, "2")).resolve()
        assert path.is_relative_to(sandbox / "output") and path.suffix == "." + fmt
        info = json.loads(path.with_suffix(".json").read_text("utf-8"))
        assert info["id"] == sid and info["samples"] == 48000 and (folder / info["artwork"]).is_file()
        assert path.read_bytes() == read(sid + "/" + fmt).content
        if fmt == "wav":
            with wave.open(str(path), "rb") as wav:
                assert wav.getparams()[:4] == (2, 3, 48000, 48000)
        print("ROUND", n + 5, fmt, "same export bytes and metadata")
    finally:
        sound.unlink(missing_ok=True)
        picture.unlink(missing_ok=True)


if __name__ == "__main__":
    for i, params in enumerate(
        [(16000, False, "wav"), (44100, True, "flac"), (47999, False, "mp3"), (48000, True, "wav")]
    ):
        cycle(i, *params)
    print("20 audio and artwork rounds passed")
