"""Rule-based tuning (조교) of an OpenUtau project, on top of the voicebank's pitch model.

python tools/tune_ustx.py tuned.ustx out.ustx [--rules tame,vibrato,scoop,breaths]

The input is a project whose pitch-deviation curve (PITD) already holds the pitch model's
output (tools/openutau_export --pitch-model --save-ustx). Each rule adds to it; the result
stays an ordinary OpenUtau project that can be opened and edited by hand. Render it with
tools/openutau_export (without --pitch-model, which would overwrite the curve).
tools/nwc_to_ustx.py --wav applies all four rules by default (chosen by ear).

tame       limits how far the model's curve strays from each note (it can sit a semitone
           or more off on short notes, dive early toward the next one, or spike at a note
           start). Its slow part (where the note sits) is soft-limited (tanh) to
           ±--tame-center-cents and its fast part (vibrato) to ±--tame-cents (scaled
           down on notes under 0.6 s, too short for vibrato), both
           widening near the note's boundaries just enough for the glide to the
           neighbouring note. Applied first, so the other rules' additions are not limited.
vibrato    long notes (>= --vibrato-min-sec) whose model curve has little regular
           wobble (< --vibrato-if-below cents) get OpenUtau's note vibrato: it starts
           after the first half of the note and fades in; ±15 cents by default (half of
           the first try, by ear).
scoop      the first note after a rest starts --scoop-cents low and glides up to the
           note over --scoop-ms (cosine), from the vowel onset (the note start).
breaths    a breath note (AP) fills up to --breath-sec of each rest before a phrase.
consonants a note's onset consonants sit in the previous note's time; the duration model
           can make them very long (a 160 ms ㄱ took most of a 0.23 s slurred note). They
           are squeezed toward the note start (phoneme offsets) to at most
           max(--consonant-min-ms, --consonant-frac of the previous note), or
           --consonant-slur-frac of it when it is a slurred continuation. Needs
           --phonemes, the phoneme timing from openutau_export --phonemes-json.
"""
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np
import yaml

PITD = "pitd"
GRID = 5  # ticks between PITD points, as OpenUtau writes them


def tick_seconds(project: dict, tick: int = 0) -> float:
    """Seconds per tick at `tick`, from the project's tempo map."""
    tempos = sorted(project["tempos"], key=lambda t: t["position"])
    bpm = next((float(t["bpm"]) for t in reversed(tempos) if t["position"] <= tick), float(tempos[0]["bpm"]))
    return 60.0 / (bpm * int(project.get("resolution", 480)))  # OpenUtau omits its default


def pitd_curve(part: dict) -> dict:
    for c in part.setdefault("curves", []):
        if c["abbr"] == PITD:
            return c
    c = {"xs": [], "ys": [], "abbr": PITD}
    part["curves"].append(c)
    return c


def sample(curve: dict, xs: np.ndarray) -> np.ndarray:
    """The curve at xs, linear between points, 0 outside them."""
    if not curve["xs"]:
        return np.zeros(len(xs))
    return np.interp(xs, curve["xs"], curve["ys"], left=0, right=0)


def add_to_curve(curve: dict, xs: np.ndarray, delta: np.ndarray) -> None:
    """Add delta at xs, keeping the curve's existing points elsewhere."""
    new = dict(zip(curve["xs"], curve["ys"]))
    for x, y in zip(xs.tolist(), (sample(curve, xs) + delta).tolist()):
        new[int(x)] = int(round(y))
    keys = sorted(new)
    curve["xs"], curve["ys"] = keys, [new[k] for k in keys]


def wobble_cents(curve: dict, start: int, end: int) -> float:
    """Extent (±cents) of the detrended curve between start and end ticks."""
    xs = np.arange(start, end, GRID)
    if len(xs) < 8:
        return 0.0
    y = sample(curve, xs)
    y = y - np.polyval(np.polyfit(xs, y, 1), xs)
    return math.sqrt(2) * float(np.std(y))


def phrase_starts(notes: list[dict]) -> list[int]:
    """Indexes of notes that follow a rest (or start the part)."""
    return [i for i, n in enumerate(notes)
            if i == 0 or notes[i - 1]["position"] + notes[i - 1]["duration"] < n["position"]]


def smooth(y: np.ndarray, width: int) -> np.ndarray:
    """Moving average over `width` points, edges reflected."""
    if width < 2 or len(y) < 2:
        return y.copy()
    pad = min(width // 2, len(y) - 1)
    padded = np.pad(y, pad, mode="reflect")
    out = np.convolve(padded, np.ones(width) / width, mode="same")
    return out[pad:pad + len(y)]


def tame(project: dict, part: dict, cents: float, in_ms: float, out_ms: float,
         center_cents: float = 15, period_ms: float = 170) -> tuple[float, float]:
    """Soft-limit PITD inside each note; returns the largest |deviation| before and after.

    The curve is split into a slow part (where the note sits, drifts, dives early) and a
    fast part (vibrato, shorter than about one vibrato period). Mid-note the slow part is
    limited to ±center_cents and the fast part to ±cents (less on notes too short for two
    vibrato cycles, down to ±10 at 0.25 s); both widen near the note's boundaries by the
    interval to the neighbouring note, for the glide."""
    curve = pitd_curve(part)
    notes = part["notes"]
    before = after = 0.0
    for i, n in enumerate(notes):
        a, b = n["position"], n["position"] + n["duration"]
        sec = tick_seconds(project, a)
        width = max(2, round(period_ms / 1000 / sec / GRID))
        if not any(a <= x < b for x in curve["xs"]):
            continue
        prev = notes[i - 1] if i > 0 and notes[i - 1]["position"] + notes[i - 1]["duration"] == a else None
        nxt = notes[i + 1] if i + 1 < len(notes) and notes[i + 1]["position"] == b else None
        start_extra = 100 * abs(n["tone"] - prev["tone"]) if prev else cents
        end_extra = 100 * abs(nxt["tone"] - n["tone"]) if nxt else 0
        t_in = min(in_ms / 1000 / sec, 0.3 * n["duration"])
        t_out = min(out_ms / 1000 / sec, 0.2 * n["duration"])
        x = np.arange(a - a % GRID, b, GRID)
        x = x[x >= a]
        y = sample(curve, x)
        w_in = np.clip(1 - (x - a) / t_in, 0, 1) if t_in > 0 else 0 * x
        w_out = np.clip(1 - (b - x) / t_out, 0, 1) if t_out > 0 else 0 * x
        extra = start_extra * 0.5 * (1 - np.cos(np.pi * w_in)) + end_extra * 0.5 * (1 - np.cos(np.pi * w_out))
        slow = smooth(y, width)
        fast = y - slow
        # Vibrato needs about two cycles; on shorter notes fast movement is a dive or a wobble.
        vib_room = np.clip((n["duration"] * sec - 0.25) / 0.35, 0, 1)
        slow_limit, fast_limit = center_cents + extra, max(10.0, cents * vib_room) + extra
        tamed = slow_limit * np.tanh(slow / slow_limit) + fast_limit * np.tanh(fast / fast_limit)
        before = max(before, float(np.abs(y).max()))
        after = max(after, float(np.abs(tamed).max()))
        add_to_curve(curve, x, tamed - y)
    return before, after


def limit_consonants(project: dict, part: dict, phonemes: list[dict], frac: float, min_ms: float,
                     slur_frac: float = 0.3) -> list[str]:
    """Onset consonants sit before their note, in the previous note's time. Where they would
    take more than max(min_ms, frac of that note) -- slur_frac when that note is a slurred
    continuation ("+"), whose whole point is its pitch -- squeeze them toward the note start
    with phoneme offsets (as dragging them in OpenUtau), so the previous note keeps its vowel.
    phonemes: where the phonemizer placed each phoneme (openutau_export --phonemes-json)."""
    notes = {n["position"]: n for n in part["notes"]}
    ends = {n["position"] + n["duration"]: n for n in part["notes"]}
    by_note: dict[int, list[dict]] = {}
    for ph in phonemes:
        if ph.get("part", part.get("track_no", 0)) == part.get("track_no", 0):
            by_note.setdefault(ph["note"], []).append(ph)
    done = []
    for pos, phs in sorted(by_note.items()):
        n, prev = notes.get(pos), ends.get(pos)
        if n is None or prev is None or prev["lyric"] == "AP":
            continue
        onset = [ph for ph in phs if ph["position"] < pos]
        if not onset:
            continue
        span = pos - min(ph["position"] for ph in onset)
        f = slur_frac if prev["lyric"].startswith("+") else frac
        allowed = max(min_ms / 1000 / tick_seconds(project, pos), f * prev["duration"])
        if span <= allowed:
            continue
        overrides = n.setdefault("phoneme_overrides", [])
        for ph in onset:
            new = pos - (pos - ph["position"]) * allowed / span
            o = next((o for o in overrides if o.get("index") == ph["index"]), None)
            if o is None:
                o = {"index": ph["index"]}
                overrides.append(o)
            o["offset"] = int(round(new - ph["position"]))
        sec = tick_seconds(project, pos)
        done.append(f"{n['lyric']}@{pos} ({span * sec * 1000:.0f} -> {allowed * sec * 1000:.0f} ms"
                    f"{', after a slur' if prev['lyric'].startswith('+') else ''})")
    return done


ENERGY = {"name": "energy (curve)", "abbr": "ene", "type": "Curve", "min": -100, "max": 100,
          "default_value": 0, "is_flag": False, "flag": "", "skip_output_if_default": False}


def set_spans(project: dict, part: dict, abbr: str, values: dict[int, float]) -> None:
    """Write `values` (tick -> value) into the part's `abbr` curve, back to 0 just outside
    each run, keeping the curve's other points. Registers the energy expression, which
    OpenUtau's DiffSinger renderer knows but projects don't list by default."""
    if not values:
        return
    if abbr == "ene":
        project.setdefault("expressions", {}).setdefault("ene", dict(ENERGY))
    curve = next((c for c in part["curves"] if c["abbr"] == abbr), None)
    if curve is None:
        curve = {"xs": [], "ys": [], "abbr": abbr}
        part["curves"].append(curve)
    points = dict(zip(curve["xs"], curve["ys"]))
    points.update({x: int(round(v)) for x, v in values.items()})
    for x in list(values):
        for edge in (x - GRID, x + GRID):
            if edge not in values and edge not in points:
                points[edge] = 0
    keys = sorted(points)
    curve["xs"], curve["ys"] = keys, [points[x] for x in keys]


def speak(project: dict, part: dict, spoken: dict[int, str], k: dict) -> list[str]:
    """Spoken or shouted notes, {position (ticks): role}: no vibrato, and in place of the
    pitch model's curve a speech-like one around the written pitch, louder by the
    dynamics curve (DYN, in 0.1 dB).
      "lead"  first syllable of a shout split over notes (허 of 허이): short, accented,
              held --spoken-lead-cents above the note.
      "last"  its last syllable (이): falls from --spoken-last-from to --spoken-last-to
              cents, so the shout drops about a third from 허.
      "word"  a spoken word on its own note (a chanted line): up by --spoken-rise cents
              over the first fifth, then down to --spoken-fall cents below.
      ("chant", cents, db)  a note of a talking melody (nwc_to_ustx --chant): held, then
              gliding `cents` over its last 70%, `db` louder."""
    pitd = pitd_curve(part)
    levels: dict[int, float] = {}
    energy: dict[int, float] = {}
    breath: dict[int, float] = {}
    tension: dict[int, float] = {}
    done = []
    for n in part["notes"]:
        role = spoken.get(n["position"])
        if role is None:
            continue
        n["vibrato"]["length"] = 0
        a, d = n["position"], n["duration"]
        xs = np.arange(a, a + d, GRID)
        t = (xs - a) / d
        if isinstance(role, (tuple, list)) and role[0] == "fall":
            # A shout: from the note's pitch, falling `cents` over the whole note: evenly, or
            # quadratically (holding first, falling fast at the end).
            glide, db = role[1], role[2]
            target = glide * (t ** 2 if len(role) > 3 and role[3] == "quadratic" else t)
        elif isinstance(role, (tuple, list)) and role[0] == "chant":
            # Talking melody: the note's pitch, then a glide over the last 70% if any.
            glide, db = role[1], role[2]
            target = np.where(t < 0.3, 0.0, glide * (t - 0.3) / 0.7)
        elif role == "lead":
            target, db = np.full(len(xs), float(k["spoken_lead_cents"])), k["spoken_lead_db"]
        elif role == "last":
            target = k["spoken_last_from"] + (k["spoken_last_to"] - k["spoken_last_from"]) * t
            db = k["spoken_last_db"]
        else:
            rise, fall = k["spoken_rise"], k["spoken_fall"]
            target, db = np.where(t < 0.2, rise * t / 0.2, rise - (rise + fall) * (t - 0.2) / 0.8), k["spoken_word_db"]
        add_to_curve(pitd, xs, target - sample(pitd, xs))
        accent = db >= k["accent_db"]
        for x in xs.tolist():
            if db:
                levels[int(x)] = db * 10
            # Full voice: the variance model fades phrase ends and low notes; spoken
            # notes keep their energy and less breath, accented ones (and, for voices with
            # tension but no energy, more tension) most.
            energy[int(x)] = k["accent_energy"] if accent else k["spoken_energy"]
            breath[int(x)] = k["accent_breathiness"] if accent else k["spoken_breathiness"]
            if accent:
                tension[int(x)] = k["accent_tension"]
        done.append(f"{n['lyric']}@{a}:{role}")
    set_spans(project, part, "dyn", levels)
    set_spans(project, part, "ene", energy)
    set_spans(project, part, "brec", breath)
    set_spans(project, part, "tenc", tension)
    return done


def add_vibrato(project: dict, part: dict, min_sec: float, if_below: float, depth: float,
                rate_hz: float, length_pct: float, fade_in_pct: float, fade_out_pct: float) -> list[str]:
    curve = pitd_curve(part)
    done = []
    for n in part["notes"]:
        sec = tick_seconds(project, n["position"])
        if n["duration"] * sec < min_sec or n["lyric"].startswith("+"):
            continue
        a = n["position"] + int(0.4 * n["duration"])
        b = n["position"] + int(0.95 * n["duration"])
        wob = wobble_cents(curve, a, b)
        if wob >= if_below:
            continue
        n["vibrato"].update({"length": length_pct, "period": round(1000 / rate_hz), "depth": depth,
                             "in": fade_in_pct, "out": fade_out_pct, "shift": 0, "drift": 0})
        done.append(f"{n['lyric']}@{n['position']} (model ±{wob:.0f}c)")
    return done


def add_scoops(project: dict, part: dict, cents: float, ms: float) -> list[str]:
    curve = pitd_curve(part)
    done = []
    for i in phrase_starts(part["notes"]):
        n = part["notes"][i]
        span = max(GRID, round(ms / 1000 / tick_seconds(project, n["position"]) / GRID) * GRID)
        if n["lyric"] == "AP":
            continue
        span_n = min(span, n["duration"] // 2 // GRID * GRID)
        xs = np.arange(n["position"], n["position"] + span_n + GRID, GRID)
        dip = -cents * 0.5 * (1 + np.cos(np.pi * (xs - n["position"]) / span_n))
        add_to_curve(curve, xs, dip)
        done.append(f"{n['lyric']}@{n['position']}")
    return done


def add_breaths(project: dict, part: dict, breath_sec: float, min_rest_sec: float) -> list[str]:
    notes = part["notes"]
    added = []
    for i in phrase_starts(notes):
        n = notes[i]
        sec = tick_seconds(project, n["position"])
        rest_start = 0 if i == 0 else notes[i - 1]["position"] + notes[i - 1]["duration"]
        rest = n["position"] - rest_start
        if rest * sec < min_rest_sec:
            continue
        dur = min(rest, round(breath_sec / sec))
        added.append({"position": n["position"] - dur, "duration": dur, "tone": n["tone"], "lyric": "AP",
                      "pitch": {"data": [{"x": -25, "y": 0, "shape": "io"}, {"x": 25, "y": 0, "shape": "io"}],
                                "snap_first": True},
                      "vibrato": {"length": 0, "period": 175, "depth": 25, "in": 10, "out": 10,
                                  "shift": 0, "drift": 0, "vol_link": 0},
                      "tuning": 0, "phoneme_expressions": [], "phoneme_overrides": []})
    notes.extend(added)
    notes.sort(key=lambda n: n["position"])
    return [f"AP@{b['position']} ({b['duration'] * tick_seconds(project, b['position']):.2f}s)" for b in added]


DEFAULT_RULES = ("tame", "consonants", "vibrato", "scoop", "breaths")
# Chosen by ear on 찬양의 심포니 (HwangMok bass, Lee Jieum soprano); vibrato at half the
# first try's ±30 cents.
DEFAULTS = {
    "tame_cents": 60, "tame_center_cents": 15, "tame_in_ms": 80, "tame_out_ms": 50,
    "vibrato_min_sec": 0.8, "vibrato_if_below": 15, "vibrato_depth": 15, "vibrato_rate": 5.8,
    "vibrato_length": 55, "vibrato_in": 35, "vibrato_out": 15,
    "scoop_cents": 50, "scoop_ms": 100,
    "breath_sec": 0.35, "breath_min_rest_sec": 0.25,
    "consonant_frac": 0.5, "consonant_slur_frac": 0.3, "consonant_min_ms": 60,
    "spoken_rise": 40, "spoken_fall": 250, "spoken_word_db": 0,
    "spoken_lead_cents": 200, "spoken_lead_db": 9, "spoken_energy": 60, "spoken_breathiness": -40,
    "accent_db": 9, "accent_energy": 100, "accent_breathiness": -80, "accent_tension": 60,
    "spoken_last_from": 100, "spoken_last_to": -200, "spoken_last_db": 6,
}


def apply_rules(project: dict, rules=DEFAULT_RULES, log=print, phonemes: list[dict] | None = None,
                spoken: dict[int, str] | None = None, **overrides) -> None:
    """Apply the named rules to every voice part, in the order tame, consonants, vibrato,
    scoop, breaths. consonants needs `phonemes` (openutau_export --phonemes-json). Notes at
    the `spoken` positions (ticks) are then given a spoken contour (speak()), replacing what
    the other rules did to their pitch."""
    unknown = set(rules) - set(DEFAULT_RULES)
    if unknown:
        raise ValueError(f"unknown rules: {sorted(unknown)}")
    k = {**DEFAULTS, **overrides}
    for part in project["voice_parts"]:
        if "tame" in rules:
            b, a = tame(project, part, k["tame_cents"], k["tame_in_ms"], k["tame_out_ms"], k["tame_center_cents"])
            log(f"{part['name']}: tamed, largest in-note deviation {b:.0f} -> {a:.0f} cents")
        if "consonants" in rules:
            if phonemes is None:
                log(f"{part['name']}: consonants skipped (no phoneme timing)")
            else:
                c = limit_consonants(project, part, phonemes, k["consonant_frac"], k["consonant_min_ms"],
                                     k["consonant_slur_frac"])
                log(f"{part['name']}: consonants shortened before {len(c)} notes: {', '.join(c)}")
        if "vibrato" in rules:
            v = add_vibrato(project, part, k["vibrato_min_sec"], k["vibrato_if_below"], k["vibrato_depth"],
                            k["vibrato_rate"], k["vibrato_length"], k["vibrato_in"], k["vibrato_out"])
            log(f"{part['name']}: vibrato on {len(v)} notes: {', '.join(v)}")
        if "scoop" in rules:
            sc = add_scoops(project, part, k["scoop_cents"], k["scoop_ms"])
            log(f"{part['name']}: scoops on {len(sc)} phrase starts")
        if "breaths" in rules:
            br = add_breaths(project, part, k["breath_sec"], k["breath_min_rest_sec"])
            log(f"{part['name']}: {len(br)} breaths: {', '.join(br)}")
        if spoken:
            sp = speak(project, part, spoken, k)
            log(f"{part['name']}: {len(sp)} spoken notes")


class _Loader(yaml.SafeLoader):
    """YAML 1.1 reads on/off/yes/no as booleans; OpenUtau writes the lyric "on" unquoted."""


_Loader.yaml_implicit_resolvers = {
    k: [(tag, rx) for tag, rx in v if tag != "tag:yaml.org,2002:bool"]
    for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()}
_Loader.add_implicit_resolver("tag:yaml.org,2002:bool", re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
                              list("tTfF"))


def load(path) -> dict:
    return yaml.load(Path(path).read_text(encoding="utf-8-sig"), Loader=_Loader)


def save(project: dict, path) -> None:
    Path(path).write_text(yaml.safe_dump(project, allow_unicode=True, sort_keys=False), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ustx")
    ap.add_argument("out")
    ap.add_argument("--rules", default=",".join(DEFAULT_RULES),
                    help="comma-separated, from: " + ", ".join(DEFAULT_RULES) + " (default: all)")
    ap.add_argument("--phonemes", help="phoneme timing JSON (openutau_export --phonemes-json), for consonants")
    for name, value in DEFAULTS.items():
        ap.add_argument("--" + name.replace("_", "-"), type=float, default=value)
    args = ap.parse_args()
    project = load(args.ustx)
    rules = [r for r in args.rules.split(",") if r]
    import json
    phonemes = json.loads(Path(args.phonemes).read_text(encoding="utf-8")) if args.phonemes else None
    apply_rules(project, rules, phonemes=phonemes, **{name: getattr(args, name) for name in DEFAULTS})
    save(project, args.out)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
