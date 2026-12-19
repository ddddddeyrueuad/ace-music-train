"""Twenty ABC editor and guide checks in a real, CPU-only ComfyUI queue."""

from io import BytesIO
import hashlib

import numpy as np
from PIL import Image
import soundfile as sf

from native_smoke import api, base, execute, load, s, text, value


def fetch(item):
    response = s.get(base + "api/view", params={k: item[k] for k in ("filename", "subfolder", "type")}, timeout=30)
    response.raise_for_status()
    return response.content


def check_pitch(channel, second, expected):
    section = channel[round((second - 0.18) * 48000) : round((second + 0.18) * 48000)]
    if not expected:
        assert np.max(np.abs(section)) < 1e-4, second
        return
    spectrum = np.abs(np.fft.rfft(section * np.hanning(len(section))))
    assert spectrum.max() > 100, (second, spectrum.max())
    for midi in expected:
        index = round(440 * 2 ** ((midi - 69) / 12) * len(section) / 48000)
        assert max(spectrum[index - 1 : index + 2]) > spectrum.max() * 0.4, (second, midi)


def run():
    head = "X:1\nM:4/4\nL:1/4\nQ:1/4=60\nK:C\n"
    long = "C4|" + "z4|" * 6 + "G4|"
    # Body, duration in seconds, expected pitches at the given times. Empty list = silence.
    cases = [
        ("C4|", 4, {1: [60]}),
        ("D4|", 4, {1: [62]}),
        ("[V:lead] C4|\n[V:bass] G,4|", 4, {1: [60, 55]}),
        ("[V:1]C4| [V:2]G4| [V:1]D4| [V:2]A4|", 8, {1: [60, 67], 5: [62, 69]}),
        ("x2C2|", 4, {1: [], 3: [60]}),
        ("C2x2|", 4, {1: [60], 3: []}),
        ("Z2|", 8, {1: [], 7: []}),
        ("X2|C4|", 12, {5: [], 10: [60]}),
        ("C4|[M:3/4] Z2|", 10, {1: [60], 9: []}),
        ("|:C4:|", 8, {1: [60], 5: [60]}),
        ("|:C4|D4:|", 16, {5: [62], 9: [60], 13: [62]}),
        ("|: C4 |1 D4 :|2 E4 |]", 16, {5: [62], 9: [60], 13: [64]}),
        ("[CEG]4-|[CEG]4|", 8, {1: [60, 64, 67], 5: [60, 64, 67]}),
        ("C4|[Q:1/4=120]D4|", 6, {3: [60], 5: [62]}),
        ("[V:1]C4|[Q:1/4=120]D4|[V:2]G4|A4|", 6, {3: [60, 67], 5: [62, 69]}),
        ("C4|[K:D] C4|", 8, {1: [60], 5: [61]}),
        ("^F F F F|F4|", 8, {1.5: [66], 5: [65]}),
        ("C4|Z6|z2|", 30, {2: [60], 29: []}),
        (long, 32, {1: [60], 20: [], 31: [67]}),
        (long, 32, {1: [60], 20: [], 31: [67]}),
    ]
    previous = None
    for i, (body, duration, checks) in enumerate(cases, 1):
        graph = load(15)
        view = "staff" if i in (1, 3, 7, 9, 12, 13, 16) else "piano roll"
        page = 2 if i == 20 else 1
        expected = head + body
        graph["1"]["inputs"].update(original=expected if i != 2 else head + "C4|", edited="")
        if i == 1:
            graph["1"]["inputs"].update(original="\ufeff" + expected.replace("\n", "\r\n"), edited="  \n")
        if i == 2:
            graph["1"]["inputs"]["edited"] = expected
        graph["2"]["inputs"].update(view=view, page=page)
        graph["5"] = text("2", 2)
        graph["6"] = text("1", 0)
        out = execute("ABC " + str(i), graph)
        assert value(out, "6") == expected
        assert int(value(out, "5")) == (2 if i >= 19 else 1)
        image = fetch(out["3"]["images"][0])
        with Image.open(BytesIO(image)) as im:
            assert im.width > 100 and im.height > 40
            assert np.ptp(np.asarray(im)) > 40
        audio = fetch(out["4"]["audio"][0])
        pcm, rate = sf.read(BytesIO(audio), dtype="float32", always_2d=True)
        assert rate == 48000 and pcm.shape == (duration * rate, 2), (i, rate, pcm.shape)
        assert np.array_equal(pcm[:, 0], pcm[:, 1]) and np.isfinite(pcm).all()
        for moment, notes in checks.items():
            check_pitch(pcm[:, 0], moment, notes)
        if i == 13:
            assert np.max(np.abs(pcm[4 * rate - 50 : 4 * rate + 50])) > 0.05, "Chord re-attacked at tie"
        signature = (hashlib.sha256(image).hexdigest(), hashlib.sha256(pcm.tobytes()).hexdigest())
        if i == 20:
            assert previous[0] != signature[0] and previous[1] == signature[1]
        previous = signature
        print("ROUND", i, view, "page", page, "frames", pcm.shape[0], flush=True)
    assert s.get(api + "info", timeout=15).json()["readiness"] == "cold"
    print("20 native score rounds passed")


if __name__ == "__main__":
    run()
