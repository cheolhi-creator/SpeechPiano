"""Sing one staff of a NoteWorthy Composer score with a DiffSinger voicebank in OpenUtau.

python tools/nwc_to_ustx.py song.nwc --staff B --bars 4-12 --singer HwangMok_DS     --relyric "오케 스트 라=오 케 라[s tt r a]" -o bass.ustx --wav bass.wav

This is the project's singing path (the KSS speech voice sang in tune but unrealistically,
see docs/vowel_stretch.md). -o writes the score as an OpenUtau project (flat note pitch).
--wav also sings it with tools/openutau_export (OpenUtau's engine, on the CPU): the
voicebank's pitch model draws the pitch curve, tools/tune_ustx.py's rules tune it (tame,
shorter consonants after slurs, half-depth vibrato, scoop, breaths; --rules to choose),
and the tuned project is saved next to the .wav as <name>.tuned.ustx, to open and edit
in OpenUtau. --flat sings the flat notes instead. --piano RH,LH also writes
<name>_piano.wav: the voice over those staves (chords included) on the project's piano
synth.

The bars are moved to the start of the project (with the song's tempo); slurred notes get
OpenUtau's "+" (hold the previous vowel). --relyric replaces the lyrics on consecutive
notes; a lyric may carry an OpenUtau phonetic hint in brackets, e.g. 라[s tt r a] for
"stra". --lyric-edit fixes the lyric text itself before it is placed on the notes (a
missing "_" hold shifts every later syllable). --note-fix corrects a wrong pitch in the
score (BAR:SYLLABLE=NOTE). Where a staff splits into chords (divisi), --divisi top or
bottom picks the line. --singer is the voicebank's folder name under OpenUtau's Singers directory.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from speechpiano.nwc import read_nwc  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tune_ustx  # noqa: E402

TICKS = 480  # per quarter note
KOREAN_DIFFSINGER = "OpenUtau.Core.DiffSinger.DiffSingerKoreanPhonemizer"
EXPORTER = Path(__file__).resolve().parent / "openutau_export"


def q(s: str) -> str:
    """YAML scalar (JSON strings are valid YAML)."""
    return json.dumps(s, ensure_ascii=False)


def note_midi(name: str) -> int:
    """'Bb3' -> 58, 'F#4' -> 66, 'C4' -> 60."""
    m = re.fullmatch(r"([A-Ga-g])([#b]?)(-?\d)", name.strip())
    if not m:
        raise SystemExit(f"bad note name {name!r} (e.g. Bb3, F#4)")
    letter, acc, octave = m.groups()
    return 12 * (int(octave) + 1) + "C D EF G A B".index(letter.upper()) + {"#": 1, "b": -1, "": 0}[acc]


def fix_note(events, fix: str) -> None:
    """'31:찬=Bb3': the note in bar 31 that starts the syllable 찬 sings Bb3 instead."""
    where, name = fix.split("=")
    bar, syllable = where.split(":")
    for e in events:
        if e.bar == int(bar) and e.syllable == syllable and e.midi is not None:
            print(f"--note-fix: bar {bar} {syllable} {e.midi} -> {note_midi(name)}")
            e.midi = note_midi(name)
            return
    raise SystemExit(f"--note-fix {fix!r}: no note starting {syllable} in bar {bar}")


def relyric(notes: list[dict], rules: list[str]) -> None:
    for rule in rules:
        # split on spaces outside [phonetic hints]
        old, new = (re.findall(r"[^\s\[]+(?:\[[^\]]*\])?", side) for side in rule.split("="))
        if len(old) != len(new):
            raise SystemExit(f"--relyric {rule!r}: both sides need the same number of notes")
        for i in range(len(notes) - len(old) + 1):
            if [n["lyric"] for n in notes[i:i + len(old)]] == old:
                for n, lyric in zip(notes[i:i + len(old)], new):
                    n["lyric"] = lyric
                break
        else:
            raise SystemExit(f"--relyric {rule!r}: {' '.join(old)} not found on consecutive notes")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nwc")
    ap.add_argument("--staff", required=True)
    ap.add_argument("--bars", required=True, help="first-last, e.g. 4-12")
    ap.add_argument("--singer", required=True, help="voicebank folder name under OpenUtau/Singers")
    ap.add_argument("--phonemizer", default=KOREAN_DIFFSINGER)
    ap.add_argument("--relyric", action="append", default=[])
    ap.add_argument("--lyric-edit", action="append", default=[],
                    help="fix the staff's lyric text before syllables are placed (e.g. holds it lacks): "
                         "'Ah (ah) 주=Ah (ah) _ _ _ 주'; unlike --relyric, later syllables move too")
    ap.add_argument("--divisi", choices=("first", "top", "bottom"), default="first",
                    help="where the staff splits into chords: sing the top (e.g. 1st soprano) or bottom "
                         "note; default: the chord's first note as written")
    ap.add_argument("--note-fix", action="append", default=[],
                    help="correct a wrong note in the score: BAR:SYLLABLE=NOTE, e.g. '31:찬=Bb3'")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--wav", help="also render the project to this .wav")
    ap.add_argument("--piano", help="with --wav: also write <wav name>_piano.wav, the voice over "
                                    "these staves on piano (comma-separated, e.g. RH,LH)")
    ap.add_argument("--piano-db", type=float, default=-6, help="piano level relative to the voice (RMS)")
    ap.add_argument("--flat", action="store_true",
                    help="with --wav: sing flat notes, without the pitch model and tuning")
    ap.add_argument("--rules", default=",".join(tune_ustx.DEFAULT_RULES),
                    help="with --wav: tuning rules, comma-separated ('' for the pitch model alone)")
    ap.add_argument("--openutau", default=r"G:\Hobby\OpenUtau", help="portable OpenUtau folder")
    ap.add_argument("--dotnet", default=r"G:\Hobby\dotnet10", help="folder with the .NET 10 SDK")
    args = ap.parse_args()

    first, last = (int(b) for b in args.bars.split("-"))
    song = read_nwc(args.nwc, {args.staff: args.lyric_edit})
    events = [e for e in song.staff(args.staff).events if first <= e.bar <= last]
    if not events:
        raise SystemExit("no events in those bars")
    if args.divisi != "first":
        pick = max if args.divisi == "top" else min
        chord_notes = {}
        for b, _, key in song.staff(args.staff).pitches:
            chord_notes.setdefault(round(b, 6), []).append(key)
        for e in events:
            if e.midi is not None and len(chord_notes.get(round(e.beat, 6), [])) > 1:
                e.midi = pick(chord_notes[round(e.beat, 6)])
    for fix in args.note_fix:
        fix_note(events, fix)
    beat0, beat1 = events[0].beat, events[-1].beat + events[-1].beats
    # The song's tempo map, from the first bar on.
    tempos = [(max(b, beat0), q) for i, (b, q) in enumerate(song.tempos)
              if b < beat1 and (i + 1 == len(song.tempos) or song.tempos[i + 1][0] > beat0)]
    bpm = tempos[0][1]
    notes = []
    for e in events:
        if e.midi is None:
            continue
        lyric = "+" if e.melisma else (e.syllable or "아")
        notes.append({"position": round((e.beat - beat0) * TICKS), "duration": round(e.beats * TICKS),
                      "tone": e.midi, "lyric": lyric})
    relyric(notes, args.relyric)

    name = Path(args.out).stem
    lines = [
        f"name: {q(name)}",
        "comment: ''",
        "output_dir: Vocal",
        "cache_dir: UCache",
        "ustx_version: '0.10'",
        f"resolution: {TICKS}",
        f"bpm: {bpm:g}",
        "beat_per_bar: 4",
        "beat_unit: 4",
        "time_signatures:",
        "- bar_position: 0",
        "  beat_per_bar: 4",
        "  beat_unit: 4",
        "tempos:",
        *[line for b, q in tempos
          for line in (f"- position: {round((b - beat0) * TICKS)}", f"  bpm: {q:g}")],
        "tracks:",
        f"- singer: {q(args.singer)}",
        f"  phonemizer: {args.phonemizer}",
        "  renderer_settings:",
        "    renderer: DIFFSINGER",
        f"  track_name: {q(args.staff)}",
        "  mute: false",
        "  solo: false",
        "  volume: 0",
        "  pan: 0",
        "voice_parts:",
        f"- name: {q(args.staff)}",
        "  comment: ''",
        "  track_no: 0",
        "  position: 0",
        "  notes:",
    ]
    for n in notes:
        lines += [
            f"  - position: {n['position']}",
            f"    duration: {n['duration']}",
            f"    tone: {n['tone']}",
            f"    lyric: {q(n['lyric'])}",
            "    pitch:",
            "      data:",
            "      - {x: -25, y: 0, shape: io}",
            "      - {x: 25, y: 0, shape: io}",
            "      snap_first: true",
            "    vibrato: {length: 0, period: 175, depth: 25, in: 10, out: 10, shift: 0, drift: 0, vol_link: 0}",
            "    note_expressions: []",
            "    phoneme_expressions: []",
            "    phoneme_overrides: []",
        ]
    lines += ["  curves: []", "wave_parts: []", ""]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(notes)} notes, {' / '.join(f'{q:g}' for _, q in tempos)} BPM -> {args.out}")
    if args.wav:
        rules = None if args.flat else [r for r in args.rules.split(",") if r]
        render(args.out, args.wav, args.openutau, args.dotnet, rules)
        if args.piano:
            add_piano(song, args.piano.split(","), beat0, beat1, args.wav, args.piano_db)


def add_piano(song, staves: list[str], beat0: float, beat1: float, wav: str, db: float = -6) -> Path:
    """Mix the voice in `wav` with the staves' notes (chords included) on the project's
    piano synth, timed by the song's tempo map; writes and returns <wav name>_piano.wav.
    The piano's RMS is set `db` relative to the voice's (both over their sounding parts)."""
    import numpy as np
    import soundfile as sf
    from speechpiano.piano import Note, PianoSynth
    from speechpiano.wav import write_wav

    voice, sr = sf.read(wav, dtype="float32")
    if voice.ndim > 1:
        voice = voice.mean(axis=1)
    t0 = song.seconds(beat0)
    notes = [Note(song.seconds(b) - t0, song.seconds(b + n) - song.seconds(b), key, 50)
             for name in staves for b, n, key in song.staff(name).pitches if beat0 <= b < beat1]
    piano = PianoSynth(sr).render(notes, normalize=None)

    def rms(x):
        x = x[np.abs(x) > 1e-3]
        return float(np.sqrt(np.mean(x ** 2))) if len(x) else 1.0

    piano *= rms(voice) / rms(piano) * 10 ** (db / 20)
    n = max(len(voice), len(piano))
    mix = np.zeros(n, dtype=np.float32)
    mix[:len(voice)] += voice
    mix[:len(piano)] += piano
    mix *= 0.9 / max(float(np.abs(mix).max()), 1e-9)
    out = Path(wav).with_name(Path(wav).stem + "_piano.wav")
    write_wav(out, mix, sr)
    print(f"-> {out} ({len(notes)} piano notes from {', '.join(staves)})")
    return out


def render(ustx: str, wav: str, openutau: str, dotnet: str, rules: list[str] | None = None) -> None:
    """Sing the project: flat notes if rules is None, else the voicebank's pitch model
    tuned by those tune_ustx rules (saved as <wav name>.tuned.ustx)."""
    exe = EXPORTER / "bin" / "Release" / "net10.0" / "openutau_export.exe"
    env = dict(os.environ, DOTNET_ROOT=dotnet)
    if not exe.exists():
        subprocess.run([str(Path(dotnet) / "dotnet.exe"), "build", str(EXPORTER), "-c", "Release",
                        "-nologo", "-v", "q", f"-p:OpenUtauDir={openutau}"], check=True, env=env)
    wav_path = Path(wav).resolve()
    wav_path.parent.mkdir(parents=True, exist_ok=True)

    def export(project: Path, *extra: str) -> None:
        r = subprocess.run([str(exe), openutau, str(project), str(wav_path), *extra],
                           env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            sys.stderr.write(r.stdout[-3000:] + r.stderr[-3000:])
            raise SystemExit(f"render failed ({r.returncode})")

    if rules is None:
        export(Path(ustx).resolve())
    else:
        tuned = wav_path.with_suffix(".tuned.ustx")
        timing = wav_path.with_suffix(".phonemes.json")
        export(Path(ustx).resolve(), "--pitch-model", "--save-ustx", str(tuned), "--save-only",
               "--phonemes-json", str(timing))
        project = tune_ustx.load(tuned)
        tune_ustx.apply_rules(project, rules, phonemes=json.loads(timing.read_text(encoding="utf-8")))
        tune_ustx.save(project, tuned)
        export(tuned)
        print(f"-> {tuned}")
    print(f"-> {wav}")


if __name__ == "__main__":
    main()
