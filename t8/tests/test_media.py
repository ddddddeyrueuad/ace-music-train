"""Cover revisions and audio edge cases using real image and audio codecs."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import numpy as np
from PIL import Image
import pytest
import soundfile as sf

from test_controller import run, service as service
from test_edges import cold as cold, song


def picture(fmt="PNG", color="navy", orientation=None):
    buf = BytesIO()
    args = {}
    if orientation is not None:
        info = Image.Exif()
        info[274] = orientation
        args["exif"] = info
    Image.new("RGB", (39, 23), color).save(buf, fmt, **args)
    return buf.getvalue()


@pytest.mark.parametrize("orientation, size", [(1, (39, 23)), (6, (23, 39)), (8, (23, 39))])
def test_oriented_cover(cold, orientation, size):
    sid = song(cold)["id"]
    cold.artwork(sid, picture("JPEG", orientation=orientation))
    with Image.open(cold.artwork(sid)) as im:
        assert im.size == size and im.getexif().get(274) in (1, None)


def test_repeated_cover_is_idempotent(cold):
    sid = song(cold)["id"]
    data = picture()
    first = cold.artwork(sid, data)
    before = cold.store.get(sid)
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(v == first for v in pool.map(lambda _: cold.artwork(sid, data), range(8)))
    assert cold.store.get(sid) == before
    old = cold.artwork(sid)
    assert list(cold.store.directory(sid).glob("cover-*.png")) == [old]
    assert cold.artwork(sid, picture(color="red"))["cover"] != first["cover"]
    assert old.is_file() and cold.artwork(sid) != old


def test_repair_unchanged_image_after_external_damage(cold):
    sid = song(cold)["id"]
    data = picture()
    cold.artwork(sid, data)
    old = cold.artwork(sid)
    old.write_bytes(b"incomplete")
    cold.artwork(sid, data)
    current = cold.artwork(sid)
    assert current != old and old.read_bytes() == b"incomplete"
    with Image.open(current) as image:
        image.verify()


def wav(pcm, rate=48000):
    buffer = BytesIO()
    sf.write(buffer, pcm, rate, format="WAV", subtype="FLOAT")
    return buffer.getvalue()


def test_nonfinite_audio_never_published(service):
    for x in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises((ValueError, RuntimeError), match="non-finite"):
            service.import_audio(wav(np.array([0, x, 0], np.float32)))
        assert not service.store.all()
        assert not list(service.store.versions.iterdir())
    ok = service.import_audio(wav(np.zeros(4800)), lyrics=" 春\r\n夏 ", caption="  钢琴 ")
    assert ok["samples"] == 4800 and ok["options"]["lyrics"] == "春\n夏"
    assert ok["options"]["caption"] == "钢琴"


def test_resample_frames_and_stereo(service):
    for rate in (8000, 22050, 44100, 47999, 48000, 48001, 96000, 96001):
        # Keep the two channels distinct. Check the non-integer final frame too.
        t = np.arange(rate + 1) / rate
        wave = np.column_stack((np.sin(2 * np.pi * 220 * t), np.cos(2 * np.pi * 330 * t))).astype(np.float32)
        j = service.import_audio(wav(wave, rate))
        expected = (len(wave) * 48000 + rate - 1) // rate
        assert j["samples"] == expected
        audio = np.frombuffer(service.playback(j["id"], 0, expected), dtype="<f4").reshape(-1, 2)
        assert audio.shape == (expected, 2) and np.isfinite(audio).all()
        assert not np.array_equal(audio[:, 0], audio[:, 1])
        if rate == 48000:
            assert np.array_equal(wave, audio)


def test_locked_audio_rebuild_and_reuse(service, monkeypatch):
    (j,) = run(service)
    sid = j["id"]
    for fmt in ("wav", "flac", "mp3", "track"):
        if fmt == "track":
            content = service.playback(sid, 0, j["samples"], mix="track")
            path = service.store.directory(sid) / f"track-{j['samples']}.f32"
        else:
            path = service.export(sid, fmt)
            content = path.read_bytes()
        path.write_bytes(b"cut")
        with path.open("rb") as old:
            if fmt == "track":
                assert service.playback(sid, 0, j["samples"], mix="track") == content
            else:
                assert service.export(sid, fmt).read_bytes() == content
            assert old.read() == b"cut"
            with monkeypatch.context() as m:
                m.setattr(service.engine, "call", lambda *args: pytest.fail("Rebuilt the same cache twice"))
                if fmt == "track":
                    assert service.playback(sid, 0, j["samples"], mix="track") == content
                else:
                    assert service.export(sid, fmt).read_bytes() == content


def test_open_wav_with_expired_stamp(service):
    (j,) = run(service)
    sid = j["id"]
    path = service.export(sid, "wav")
    expected = path.read_bytes()
    service.store.write(f"audio-cache:{sid}:{path.name}", None)
    with path.open("rb") as reader:
        again = service.export(sid, "wav")
        assert again.read_bytes() == reader.read() == expected
        assert service.export(sid, "wav") == again
