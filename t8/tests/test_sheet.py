"""Score input and actual notation subprocess checks, without importing torch in pytest."""

import json
import os
import subprocess
from xml.etree import ElementTree

import pytest

from amf.assets import ROOT, RUNTIME
from amf.controller import user_options
from amf.media import convert_score
from amf.prompts import clean_text
from amf.sheet import roll

interpreter = RUNTIME / "notation" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
notation = pytest.mark.skipif(not interpreter.is_file(), reason="optional notation tools not installed")
header = "X:1\nM:4/4\nL:1/4\nQ:1/4=60\nK:C\n"


def test_score_text_normalization():
    text = "\ufeffK:C\r\nC4|\rD4|"
    assert clean_text(text, "score") == "K:C\nC4|\nD4|"
    assert user_options(dict(caption="piano", score=text))["score"] == "K:C\nC4|\nD4|"
    assert clean_text(" \ufeff\n", "score") == ""


def test_roll_boundary_clipping():
    spanning = [[28, 4, 60, 0]]
    for page in (1, 2):
        image = roll(spanning, page, 32)
        assert image.getpixel((1450, 110)) == (97, 218, 204)
        assert (image.getpixel((100, 110)) == (97, 218, 204)) == (page == 2)
    assert roll([], 1, 4).height > 100


def invoke(folder, body, page):
    src = folder / "music.abc"
    src.write_text(header + body + "\n", "utf8")
    return subprocess.run(
        [str(interpreter), str(ROOT / "amf/notation.py"), str(src), "piano roll", str(folder), str(page)],
        capture_output=True,
        env=dict(os.environ, PYTHONUTF8="1"),
        timeout=60,
    )


@notation
@pytest.mark.parametrize(
    "body,page,error",
    [
        ("C4|", 2, "总页数 1"),
        ("Z2|", 0, "总页数 1"),
        ("C4|\nX:2\nK:C\nD4|", 1, "只保留一段"),
        ("Z151|", 1, "600 seconds"),
    ],
)
def test_invalid_notation(tmp_path, body, page, error):
    result = invoke(tmp_path, body, page)
    assert result.returncode and error in result.stderr.decode("utf8", "replace")
    assert not (tmp_path / "guide.json").exists()


@notation
def test_precise_page_limit(tmp_path):
    result = invoke(tmp_path, "Z150|", 20)
    assert result.returncode == 0, result.stderr
    assert json.loads((tmp_path / "guide.json").read_text("utf8")) == dict(duration=600, events=[], pages=20)


@notation
def test_multivoice_musicxml(monkeypatch):
    # Exercise the bundled path even if a third-party converter is on PATH.
    monkeypatch.delenv("ACEMUSIC_ABC2XML", raising=False)
    monkeypatch.setattr("amf.media.shutil.which", lambda _: None)
    data = convert_score(header + "[V:A]C4|[Q:1/4=120]D4|[V:B]G4|A4|", "musicxml")
    root = ElementTree.fromstring(data)
    assert len(root.findall("part")) == 2
    assert {float(n.get("tempo")) for n in root.findall(".//sound[@tempo]")} == {60, 120}
    assert [n.text for n in root.findall("./part/measure/note/pitch/step")] == ["C", "D", "G", "A"]
