#!/usr/bin/env python3
"""
Convert Sensor Logger recordings (iPhone or Android) into the MotionSense format.

    python convert_sensorlogger.py recordings/* --out converted/

Input: Sensor Logger exports (Zipped CSV or JSON) named <label>_<participant>_<session>,
e.g. wlk_T03P1_S1.zip or wlk_T03P1_S1.json (labels are listed in har.py).
Output: converted/wlk_S1/sub_T03P1.csv (12 MotionSense columns, 50 Hz, g, rad/s, rad) and
converted/conversion_report.csv with a status per file: ok | warning (review it) | rejected (re-record) | skipped (fix the name).

What it does: merges the sensor files onto one 50 Hz clock (low-pass filtering faster streams first), trims 3 s at
each end, converts m/s^2 to g, and flips Android signs to the iPhone (MotionSense) convention. It rejects missing
sensors, gaps over 0.5 s and recordings under 10 s, and checks that the phone was top-down in the pocket.
"""
import argparse
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

from har import ACTIVITIES, SEATED_START

G = 9.80665
FS = 50.0
TRIM_S = 3.0
MAX_GAP_S = 0.5
MIN_SECONDS = 10.0
CALIBRATION_S = 2.5
MS_COLUMNS = ["attitude.roll", "attitude.pitch", "attitude.yaw",
              "gravity.x", "gravity.y", "gravity.z",
              "rotationRate.x", "rotationRate.y", "rotationRate.z",
              "userAcceleration.x", "userAcceleration.y", "userAcceleration.z"]
NAME_RULE = re.compile(r"^(?P<label>[a-z]+)_(?P<participant>[A-Za-z0-9]+)_(?P<session>S\d+)$")


class Rejected(Exception):
    """The recording cannot be converted reliably."""


# ----------------------------------------------------------------------------- reading
def open_tables(path: Path) -> dict:
    """One table per sensor, from a zipped CSV export, a JSON export (single file or zipped), or a folder."""
    path = Path(path)
    if path.is_dir():
        files = [(f.name, f.read_bytes()) for f in path.rglob("*") if f.suffix.lower() in (".csv", ".json")]
    elif path.suffix.lower() == ".json":
        files = [(path.name, path.read_bytes())]
    else:
        with zipfile.ZipFile(path) as z:
            files = [(Path(n).name, z.read(n)) for n in z.namelist()
                     if n.lower().endswith((".csv", ".json")) and "__macosx" not in n.lower()]
    tables = {}
    for name, raw in files:
        if not raw.strip():                                  # empty file, e.g. Annotation.csv with no notes
            continue
        if name.lower().endswith(".json"):
            df = pd.DataFrame(json.loads(raw))
            if "sensor" in df.columns:                       # one file with every sensor (Sensor Logger JSON export)
                for sensor, g in df.groupby("sensor"):
                    tables[str(sensor).lower()] = g.dropna(axis=1, how="all").reset_index(drop=True)
            else:
                tables[Path(name).stem.lower()] = df
        else:
            tables[Path(name).stem.lower()] = pd.read_csv(io.BytesIO(raw))
    return tables


def _col(df, name):
    for c in df.columns:
        if str(c).strip().lower() == name:
            return c
    raise Rejected(f"column '{name}' not found (columns: {list(df.columns)})")


def read_stream(tables, stream, names=("x", "y", "z")):
    df = tables.get(stream)
    if df is None or df.empty:
        raise Rejected(f"{stream}: missing or empty - turn this sensor ON in Sensor Logger")
    df = df.drop_duplicates(subset=[_col(df, "time")])
    t = pd.to_numeric(df[_col(df, "time")], errors="coerce").to_numpy(dtype=float)
    v = np.column_stack([pd.to_numeric(df[_col(df, n)], errors="coerce").to_numpy(dtype=float) for n in names])
    if not (np.isfinite(t).all() and np.isfinite(v).all()):
        raise Rejected(f"{stream}: contains empty or non-numeric values")
    if np.nanmedian(t) < 1e17:                                # Sensor Logger 'time' is epoch nanoseconds
        raise Rejected(f"{stream}: 'time' is not in epoch nanoseconds")
    order = np.argsort(t)
    return t[order] / 1e9, v[order]


def read_metadata(tables):
    meta = {"platform": None, "standardised": None, "device": None}
    m = tables.get("metadata")
    if m is None or m.empty:
        return meta
    for k, v in m.iloc[0].items():
        k = str(k).strip().lower()
        if "platform" in k and "version" not in k:
            meta["platform"] = str(v).strip().lower()
        elif "standardi" in k:
            meta["standardised"] = str(v).strip().lower() in ("true", "1", "yes")
        elif "device" in k and meta["device"] is None:
            meta["device"] = str(v).strip()
    return meta


# ----------------------------------------------------------------------------- signal processing
def to_grid(t, v, grid, angles=False):
    """Anti-alias (if logged above 55 Hz) and interpolate one stream onto the 50 Hz grid."""
    if angles:
        v = np.unwrap(v, axis=0)
    rate = 1.0 / np.median(np.diff(t))
    if rate > 55:
        tu = np.arange(t[0], t[-1], 1.0 / rate)
        vu = np.column_stack([np.interp(tu, t, v[:, k]) for k in range(v.shape[1])])
        b, a = butter(4, 20.0 / (rate / 2))
        vu = filtfilt(b, a, vu, axis=0)
        t, v = tu, vu
    out = np.column_stack([np.interp(grid, t, v[:, k]) for k in range(v.shape[1])])
    return (out + np.pi) % (2 * np.pi) - np.pi if angles else out


def convert(path, platform=None, standardised=None, trim_s=TRIM_S, label=None, crop=None):
    """Return (DataFrame in MotionSense format, info dict). Raises Rejected."""
    tables = open_tables(Path(path))
    meta = read_metadata(tables)
    platform = (platform or meta["platform"] or "").lower()
    standardised = meta["standardised"] if standardised is None else standardised
    if platform not in ("ios", "android"):
        raise Rejected("platform unknown (no metadata in the export): pass --platform ios|android")
    if platform == "ios" and standardised is None:
        raise Rejected("unknown 'Standardise Units & Frames' setting: pass --standardised yes|no")
    android_convention = platform == "android" or bool(standardised)
    infos, warnings = [], []

    tg, grav = read_stream(tables, "gravity")
    tr, rot = read_stream(tables, "gyroscope")
    to, att = read_stream(tables, "orientation", ("roll", "pitch", "yaw"))
    if "accelerometer" in tables and not tables["accelerometer"].empty:
        ta, acc = read_stream(tables, "accelerometer")
    else:
        ta, tot = read_stream(tables, "totalacceleration")
        acc = tot - np.column_stack([np.interp(ta, tg, grav[:, k]) for k in range(3)])
        infos.append("user acceleration computed as TotalAcceleration - Gravity")

    streams = {"accelerometer": ta, "gravity": tg, "gyroscope": tr, "orientation": to}
    start, end = max(t[0] for t in streams.values()), min(t[-1] for t in streams.values())
    if crop is not None:                                      # keep only crop = (start_s, end_s) of the recording
        start, end = max(start, start + crop[0]), min(end, start + crop[1])
        infos.append(f"cropped to {crop[0]:g}-{crop[1]:g} s")
    t0, t1 = start + trim_s, end - trim_s
    if t1 - t0 < MIN_SECONDS:
        raise Rejected(f"only {max(t1 - t0, 0):.1f} s left after trimming (minimum {MIN_SECONDS:.0f} s)")
    rates = {}
    for k, t in streams.items():
        rates[k] = round(float(1.0 / np.median(np.diff(t))), 1)
        inside = t[(t >= t0) & (t <= t1)]
        gap = np.max(np.diff(np.r_[t0, inside, t1]))
        if gap > MAX_GAP_S:
            raise Rejected(f"{k}: {gap:.2f} s gap inside the recording (limit {MAX_GAP_S} s) - re-record")
        if rates[k] < 45:
            warnings.append(f"{k} logged at {rates[k]:.0f} Hz (< 50 Hz): increase the sampling rate")

    sign = -1.0 if android_convention else 1.0

    # placement check on the standing-still start (before trimming)
    if label in SEATED_START:
        infos.append("placement check skipped (seated start)")
    else:
        cal = np.arange(start, start + CALIBRATION_S, 1.0 / FS)
        g_cal = sign * to_grid(tg, grav, cal) / G
        if np.median(g_cal[:, 1]) < 0.5:
            warnings.append("gravity.y not about +1 g while standing: phone probably not top-down in the pocket")

    grid = np.arange(t0, t1, 1.0 / FS)
    A = to_grid(to, att, grid, angles=True)
    Gv = sign * to_grid(tg, grav, grid) / G
    Rr = to_grid(tr, rot, grid)
    U = sign * to_grid(ta, acc, grid) / G
    if android_convention:
        A[:, 1], A[:, 2] = -A[:, 1], -A[:, 2]

    gmag = np.median(np.linalg.norm(Gv, axis=1))
    if not 0.9 < gmag < 1.1:
        raise Rejected(f"gravity length is {gmag:.2f} g instead of 1 g: unexpected units")
    out = pd.DataFrame(np.column_stack([A, Gv, Rr, U]), columns=MS_COLUMNS)
    info = {"platform": platform, "standardised": standardised, "device": meta["device"],
            "seconds": round(len(out) / FS, 1), "rates_hz": rates,
            "info": " | ".join(infos), "warnings": " | ".join(warnings)}
    return out, info


# ----------------------------------------------------------------------------- command line
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("converted"))
    ap.add_argument("--platform", choices=["ios", "android"], help="only if the export has no metadata")
    ap.add_argument("--standardised", choices=["yes", "no"], help="only if the export has no metadata")
    ap.add_argument("--overwrite", action="store_true", help="replace existing converted files")
    ap.add_argument("--crops", type=Path, help="CSV with recording_id,start_s,end_s: cuts off pocket handling")
    a = ap.parse_args(argv)
    crops = {}
    if a.crops:
        c = pd.read_csv(a.crops)
        crops = {str(i).strip(): (float(s), float(e)) for i, s, e in zip(c.recording_id, c.start_s, c.end_s)}
    std = None if a.standardised is None else a.standardised == "yes"

    a.out.mkdir(parents=True, exist_ok=True)
    rows, used = [], set()
    for p in a.inputs:
        stem = p.stem if p.suffix.lower() in (".zip", ".json") else p.name
        row = {"source_file": p.name}
        m = NAME_RULE.match(stem)
        if not m or m["label"] not in ACTIVITIES:
            why = "unknown activity label" if m else "name must look like wlk_T03P1_S1.zip or wlk_T03P1_S1.json"
            row.update(status="skipped", messages=f"{why} (labels: {', '.join(ACTIVITIES)})")
        else:
            label, person, session = m["label"], m["participant"], m["session"]
            dest = a.out / f"{label}_{session}" / f"sub_{person}.csv"
            row.update(recording_id=f"{label}_{person}_{session}", activity=label, participant=person,
                       session=session, output=str(dest))
            try:
                if dest in used:
                    raise Rejected("another input in this run has the same activity, participant and session")
                if dest.exists() and not a.overwrite:
                    raise Rejected(f"{dest} already exists (use --overwrite to replace it)")
                df, info = convert(p, a.platform, std, label=label, crop=crops.get(stem))
                dest.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(dest)
                used.add(dest)
                row.update(status="warning" if info["warnings"] else "ok",
                           platform=info["platform"], standardised=info["standardised"], device=info["device"],
                           seconds=info["seconds"], rates_hz=info["rates_hz"],
                           messages=" | ".join(x for x in [info["warnings"], info["info"]] if x))
            except (Rejected, zipfile.BadZipFile, KeyError, ValueError) as e:
                row.update(status="rejected", messages=str(e))
        rows.append(row)
        print(f"{row['status'].upper():9s} {p.name}" + (f"  - {row['messages']}" if row.get("messages") else ""))

    rep = pd.DataFrame(rows)
    rep.to_csv(a.out / "conversion_report.csv", index=False)
    counts = rep.status.value_counts().to_dict()
    print(f"\nsummary: {counts}  ->  {a.out / 'conversion_report.csv'}")
    return 1 if counts.get("rejected", 0) or counts.get("skipped", 0) else 0


if __name__ == "__main__":
    sys.exit(main())
