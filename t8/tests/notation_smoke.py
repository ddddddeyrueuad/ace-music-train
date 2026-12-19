"""Run in the optional notation environment. Uses real music21 and the renderer."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys

from music21 import midi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from amf.notation import parse, render


def play(body, folder, view="piano roll", page=1, tempo=60):
    score = parse(f"X:1\nM:4/4\nL:1/4\nQ:1/4={tempo}\nK:C\n" + body + "\n")
    render(score, view, folder, page)
    return json.loads((folder / "guide.json").read_text("utf-8"))


def midi_starts(body, folder):
    score = parse("X:1\nM:4/4\nL:1/4\nQ:1/4=60\nK:C\n" + body + "\n")
    path = folder / "notes.mid"
    score.write("midi", fp=path)
    output = midi.MidiFile()
    output.readstr(path.read_bytes())
    onsets = []
    for track in output.tracks:
        tick = 0
        for event in track.events:
            if isinstance(event, midi.DeltaTime):
                tick += event.time
            elif event.isNoteOn():
                onsets.append((tick / output.ticksPerQuarterNote, event.pitch))
    return sorted(onsets)


with TemporaryDirectory() as tmp:
    folder = Path(tmp)
    assert play("C D z2|", folder)["duration"] == 4
    assert play("C4-|C4|", folder)["events"] == [[0.0, 8.0, 60, 0]]
    chord = play("[CEG]2 z2|", folder)
    assert len(chord["events"]) == 3 and chord["duration"] == 4
    sil = play("z4|", folder)
    assert sil["duration"] == 4 and sil["events"] == []
    voices = play("V:1\nC D z2|\nV:2\nC4-|C4|z4|", folder)
    assert voices["duration"] == 12 and voices["events"][-1] == [0, 8, 60, 1]
    assert play("C4|" + "z4|" * 14, folder, tempo=120)["pages"] == 1
    assert play("C4|" + "z4|" * 7, folder, page=2)["pages"] == 2
    try:
        play("C D z2|", folder, page=2)
    except ValueError as exc:
        assert "page" in str(exc)
    else:
        raise AssertionError("Nonexistent page accepted")
    assert play("C4-|C4|z4|", folder, "staff")["duration"] == 12
    assert (folder / "sheet.png").read_bytes().startswith(b"\x89PNG")
    assert midi_starts("|:C4:|", folder) == [(0, 60), (4, 60)]
    assert midi_starts("|: C4 |1 D4 :|2 E4 |]", folder) == [(0, 60), (4, 62), (8, 60), (12, 64)]
    assert midi_starts("[CEG]4-|[CEG]4|", folder) == [(0, 60), (0, 64), (0, 67)]
    assert midi_starts("[V:one] C4|\n[V:two] G4|", folder) == [(0, 60), (0, 67)]
    assert midi_starts("x2C2|Z2|D4|", folder) == [(2, 60), (12, 62)]
    assert play("C4|\nQ:1/4=120\nD4|", folder)["duration"] == 6
    assert play("C4-|[Q:1/4=120]C4|", folder)["events"] == [[0.0, 6.0, 60, 0]]
    assert play("C4| % [V:other] Z5\nw: x Z2", folder)["duration"] == 4
    assert play("C4|X2|", folder)["duration"] == 12
    assert play("Z2|", folder, "staff")["events"] == []
    waltz = parse((Path(__file__).resolve().parents[1] / "samples/waltz.abc").read_text("utf8"))
    render(waltz, "staff", folder, 1)
    guide = json.loads((folder / "guide.json").read_text("utf8"))
    assert len(waltz.parts) == 2 and len(guide["events"]) == 200 and guide["duration"] > 147
    print("MIDI, repeats, tempo, rests, tie and waltz checks passed")
    print("Notation and timing checks passed")
