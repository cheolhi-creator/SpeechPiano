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
--english sings a lyric mixing English and Korean: the English syllables go on a second track
with OpenUtau's DiffSinger English phonemizer, same voice (HwangMok and Lee Jieum have English).
"""
from __future__ import annotations

import argparse
from fractions import Fraction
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
ENGLISH_DIFFSINGER = "OpenUtau.Core.DiffSinger.DiffSingerEnglishPhonemizer"
EXPORTER = Path(__file__).resolve().parent / "openutau_export"


def q(s: str) -> str:
    """YAML scalar (JSON strings are valid YAML)."""
    return json.dumps(s, ensure_ascii=False)


KO_VOWELS = ["a", "e", "ya", "ye", "eo", "e", "yeo", "ye", "o", "wa", "we", "we", "yo", "u", "weo",
             "we", "wi", "yu", "eu", "ui", "i"]


def keep_h(syllable: str) -> str:
    """A syllable starting with ㅎ and no final consonant, with its phonemes given as an
    OpenUtau phonetic hint ("허" -> "허[h eo]"): the Korean phonemizer otherwise drops an
    ㅎ between vowels (좋아 -> 조아), as in 허이 허이 sung without a break."""
    code = ord(syllable) - 0xAC00
    if len(syllable) != 1 or not 0 <= code < 11172 or code // 588 != 18 or code % 28:
        return syllable
    return f"{syllable}[h {KO_VOWELS[(code % 588) // 28]}]"


def shout(notes: list[dict], spoken: dict, spec: str) -> None:
    """Shouts split over notes (lead + last syllable): both start on `letter`, the one at
    or above the middle of the part's shout notes, and the last syllable falls `cents`."""
    letter, cents = spec.split(",")
    pitch_class = chant_step(letter.strip()) % 12
    shouts = [n for n in notes if spoken.get(n["position"]) in ("lead", "last")]
    if not shouts:
        return
    tones = sorted(n["tone"] for n in shouts)
    mid = tones[len(tones) // 2]
    top = mid + (pitch_class - mid) % 12                     # first such pitch at or above
    for n in shouts:
        n["tone"] = top
        if spoken[n["position"]] == "lead":
            n["lyric"] = keep_h(n["lyric"])
        if spoken[n["position"]] == "last":
            spoken[n["position"]] = ("fall", -abs(float(cents)), 6)
        else:
            spoken[n["position"]] = ("fall", 0.0, 9)


CHANT_STEPS = {"C": 0, "B": -1, "A": -3, "G": -5, "F": -7, "E": -8, "D": -10}


def chant_step(name: str) -> int:
    """Semitones from the chant's C: a letter at or below C ("A" = -3), with # or b, and
    ' for the octave above ("D'" = +2)."""
    up = name.count("'")
    name = name.replace("'", "")
    shift = {"#": 1, "b": -1}.get(name[1:2], 0) if len(name) > 1 else 0
    return CHANT_STEPS[name[0]] + shift + 12 * up


def chant(notes: list[dict], spoken: dict, spec: str, drop: float = 0, c: int | None = None) -> None:
    """Give the chanted ("word") notes a talking melody instead of their written pitches.
    spec maps syllables to steps: "C", a glide "C>A", "!" for an accent; "C,C>A" for a
    syllable that repeats within one phrase (a single one takes the last step). Steps are
    at or below C, the C nearest the part's chanted notes. With `drop` (cents) each
    syllable falls that much more over its length, from its first step: a shouted line;
    "C~200" sets one syllable's own drop, "C~600q" a drop that holds and then falls fast
    (quadratic)."""
    table = {}
    for item in spec.split():
        syl, steps = item.split("=")
        table[syl] = steps.split(",")
    chanted = [n for n in notes if spoken.get(n["position"]) == "word" and n["lyric"] in table]
    if not chanted:
        return
    if c is None:
        tones = sorted(n["tone"] for n in chanted)
        c = round(tones[len(tones) // 2] / 12) * 12        # the C nearest the median
    # Phrases of the chant start at its first syllable (여); repeats count within one.
    first = spec.split()[0].split("=")[0]
    phrase: list[dict] = []
    phrases = [phrase]
    for n in chanted:
        if n["lyric"] == first and phrase:
            phrase = []
            phrases.append(phrase)
        phrase.append(n)
    for ph in phrases:
        counts = {}
        for n in ph:
            counts[n["lyric"]] = counts.get(n["lyric"], 0) + 1
        seen = {}
        for n in ph:
            options, total = table[n["lyric"]], counts[n["lyric"]]
            j = seen.get(n["lyric"], 0)
            seen[n["lyric"]] = j + 1
            step = options[max(0, len(options) - total + j)] if j < len(options) else options[-1]
            accent = step.startswith("!")
            step, _, own_drop = step.partition("~")       # "C~200": this syllable's own drop
            curve = "quadratic" if own_drop.endswith("q") else "linear"   # "~600q": hold, then fall fast
            own_drop = own_drop.rstrip("q")
            a, _, b = step.lstrip("!").partition(">")
            n["tone"] = c + chant_step(a)
            glide = (chant_step(b) - chant_step(a)) * 100 if b else 0
            fall = abs(float(own_drop)) if own_drop else abs(drop)
            if fall:
                spoken[n["position"]] = ("fall", glide - fall, 12 if accent else 0, curve)
            else:
                spoken[n["position"]] = ("chant", glide, 12 if accent else 0)


def shift_chant(notes: list[dict], spoken: dict, ticks: int) -> None:
    """Move the chanted notes `ticks` later; a chanted note that would then run into the
    next unshifted note is shortened."""
    if not ticks:
        return
    chanted = {n["position"] for n in notes if isinstance(spoken.get(n["position"]), tuple)}
    for i, n in enumerate(notes):
        if n["position"] not in chanted:
            continue
        role = spoken.pop(n["position"])
        n["position"] += ticks
        spoken[n["position"]] = role
        nxt = notes[i + 1] if i + 1 < len(notes) else None
        if nxt is not None and nxt["position"] not in chanted:
            n["duration"] = min(n["duration"], nxt["position"] - n["position"])
    notes.sort(key=lambda n: n["position"])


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
    ap.add_argument("--english", nargs="?", const=ENGLISH_DIFFSINGER,
                    help="also sing English syllables: they go on a second track with this phonemizer "
                         "(default DiffSingerEnglishPhonemizer); needs a voicebank with English, "
                         "e.g. \"POTG DS 4.0\"")
    ap.add_argument("--relyric", action="append", default=[])
    ap.add_argument("--lyric-edit", action="append", default=[],
                    help="fix the staff's lyric text before syllables are placed (e.g. holds it lacks): "
                         "'Ah (ah) 주=Ah (ah) _ _ _ 주'; unlike --relyric, later syllables move too")
    ap.add_argument("--divisi", choices=("first", "top", "bottom"), default="first",
                    help="where the staff splits into chords: sing the top (e.g. 1st soprano) or bottom "
                         "note; default: the chord's first note as written")
    ap.add_argument("--note-fix", action="append", default=[],
                    help="correct a wrong note in the score: BAR:SYLLABLE=NOTE, e.g. '31:찬=Bb3'")
    ap.add_argument("--transpose", type=int, default=0,
                    help="semitones, e.g. -12 for a tenor written in treble clef without the 8")
    ap.add_argument("--spoken", help="syllables that are spoken or shouted (comma-separated, e.g. 허이)")
    ap.add_argument("--spoken-bars", help="bar ranges spoken throughout, e.g. 60-63,153-156")
    ap.add_argument("--shout", help="pitch of shouts split over notes (허이), ignoring the written pitches: "
                                    "'E,1200' starts the first syllable on the E at or above the part's "
                                    "shout notes and falls that many cents over the last syllable")
    ap.add_argument("--chant-c", help="with --chant: the pitch the melody's C stands for, e.g. B3 "
                                      "(default: the C nearest the part's chanted notes)")
    ap.add_argument("--chant-shift", default="0",
                    help="with --chant: start the chanted notes this much later, as a fraction of a "
                         "whole note (1/32, 3/64, ...), so parts don't attack in perfect unison")
    ap.add_argument("--chant-drop", type=float, default=0,
                    help="with --chant: each syllable also falls this many cents over its length "
                         "(1200: an octave, as a shout)")
    ap.add_argument("--chant", help="talking melody for the --spoken-bars, per syllable, ignoring the written "
                                    "pitches: '여=!C 호=C 와=C,C>A 기=!G>C ...' (letters at or below C, ' for above, # b, "
                                    "> a glide, ! an accent, ~200 the syllable's own drop in cents; "
                                    "a, b for repeats in one phrase)")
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
    words = set(args.spoken.split(",")) if args.spoken else set()
    spoken_bars = [tuple(int(x) for x in r.split("-")) if "-" in r else (int(r), int(r))
                   for r in (args.spoken_bars or "").split(",") if r]
    # --relyric works on the score's notes, before a note of several syllables is split.
    lyrics = [{"lyric": "+" if e.melisma else (e.syllable or "아")} for e in events if e.midi is not None]
    relyric(lyrics, args.relyric)
    lyrics = iter(n["lyric"] for n in lyrics)
    notes, spoken, speaking, track = [], {}, False, 0
    for e in events:
        if e.midi is None:
            speaking = False
            continue
        lyric = next(lyrics)
        pos = round((e.beat - beat0) * TICKS)
        # A spoken syllable's slurred continuation is spoken too.
        speaking = (e.syllable in words) if not e.melisma else speaking
        if args.english and not e.melisma:
            track = 1 if re.match(r"[A-Za-z]", lyric) else 0   # a slur stays on its syllable's track
        is_spoken = speaking or any(a <= e.bar <= b for a, b in spoken_bars)
        dur = round(e.beats * TICKS)
        # The Korean phonemizer takes one syllable per note: a lyric of several ("허이")
        # becomes a sixteenth note per leading syllable and the last syllable on the rest.
        syllables = re.findall(r"[가-힣]", lyric) if re.fullmatch(r"[가-힣]{2,}", lyric) else [lyric]
        lead = min(TICKS // 4, dur // len(syllables)) if len(syllables) > 1 else 0
        for k, syl in enumerate(syllables):
            start = pos + k * lead
            length = lead if k < len(syllables) - 1 else dur - k * lead
            if is_spoken:
                spoken[start] = "word" if len(syllables) == 1 else ("last" if k == len(syllables) - 1 else "lead")
            notes.append({"position": start, "duration": length,
                          "tone": e.midi + args.transpose, "lyric": syl, "track": track})
    if args.shout:
        shout(notes, spoken, args.shout)
    if args.chant:
        chant(notes, spoken, args.chant, args.chant_drop,
              note_midi(args.chant_c) if args.chant_c else None)
        shift_chant(notes, spoken, round(4 * TICKS * float(Fraction(args.chant_shift))))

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
    ]
    # Track 0 sings Korean; with --english, track 1 sings the English syllables.
    phonemizers = [args.phonemizer] + ([args.english] if args.english else [])
    names = [args.staff, f"{args.staff} (English)"]
    for t, phonemizer in enumerate(phonemizers):
        lines += [
            f"- singer: {q(args.singer)}",
            f"  phonemizer: {phonemizer}",
            "  renderer_settings:",
            "    renderer: DIFFSINGER",
            f"  track_name: {q(names[t])}",
            "  mute: false",
            "  solo: false",
            "  volume: 0",
            "  pan: 0",
        ]
    lines.append("voice_parts:")
    for t in range(len(phonemizers)):
        if any(n["track"] == t for n in notes):     # an empty part never gets phrases to render
            lines += part_lines(names[t], t, [n for n in notes if n["track"] == t])
    lines += ["wave_parts: []", ""]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(notes)} notes, {' / '.join(f'{q:g}' for _, q in tempos)} BPM -> {args.out}")
    if args.wav:
        rules = None if args.flat else [r for r in args.rules.split(",") if r]
        render(args.out, args.wav, args.openutau, args.dotnet, rules, spoken)
        if args.piano:
            add_piano(song, args.piano.split(","), beat0, beat1, args.wav, args.piano_db)


def part_lines(name: str, track: int, notes: list[dict]) -> list[str]:
    """One voice part of the .ustx, on that track, starting at the project start."""
    lines = [
        f"- name: {q(name)}",
        "  comment: ''",
        f"  track_no: {track}",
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
    return lines + ["  curves: []"]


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


def render(ustx: str, wav: str, openutau: str, dotnet: str, rules: list[str] | None = None,
           spoken: dict[int, str] | None = None) -> None:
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
        source = tune_ustx.load(ustx)
        # Each part gets the pitch model and the rules in a project of its own (with several
        # parts the exporter can miss a later part's pitch curve), then they are joined again.
        merged = None
        for k, part in enumerate(source["voice_parts"]):
            single = wav_path.with_suffix(f".part{k}.ustx")
            tune_ustx.save(dict(source, voice_parts=[part]), single)
            timing = wav_path.with_suffix(".phonemes.json" if k == 0 else f".part{k}.phonemes.json")
            export(single, "--pitch-model", "--save-ustx", str(single), "--save-only",
                   "--phonemes-json", str(timing))
            project = tune_ustx.load(single)
            tune_ustx.apply_rules(project, rules, phonemes=json.loads(timing.read_text(encoding="utf-8")),
                                  spoken=spoken)
            single.unlink()
            if merged is None:
                merged = project
            else:
                merged["voice_parts"] += project["voice_parts"]
        project = merged
        tune_ustx.save(project, tuned)
        export(tuned)
        print(f"-> {tuned}")
    print(f"-> {wav}")


if __name__ == "__main__":
    main()
