"""Camera metadata from the footage itself, used as *priors* for the solve.

* DJI drones: the .SRT "video caption" file written next to the clip carries
  per-frame focal length (35 mm equivalent), GPS and altitude.  GPS gives the
  solve real-world scale.  The MP4 also names the camera model.
* Sony: XAVC files embed (and write a sidecar *M01.XML with) the camera body
  and lens names.  Body -> sensor width, lens name -> prime focal or zoom range.

Nothing here is trusted blindly: focal values are only starting points that
the solver refines, and the GPS scale is only applied if it fits the solved
camera path well.
"""

import math
import os
import re

import numpy as np

# camera model id -> (name, sensor width mm, focal mm or None)
DJI_MODELS = {
    b"FC7303": ("DJI Mini 2", 6.17, 4.49),
    b"FC7203": ("DJI Mavic Mini", 6.17, 4.49),
    b"FC7703": ("DJI Mini 2 SE", 6.17, 4.49),
    b"FC3170": ("DJI Mavic Air 2", 6.4, 4.49),
    b"FC3411": ("DJI Air 2S", 13.2, 8.38),
}
SONY_SENSORS = [  # (regex on model name, sensor width mm, label)
    (r"ILCE-6\d{3}|ILME-FX30|ZV-E10|NEX-", 23.5, "APS-C"),
    (r"ILCE-[179]|ILCE-1|ILME-FX[36]|ILME-FX9|ZV-E1\b|ILCE-7", 35.9, "Full frame"),
    (r"ZV-1|DSC-RX100|DSC-RX10|RX0", 13.2, "1-inch"),
]


def _read_head_tail(path, n=4 << 20):
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            head = f.read(n)
            tail = b""
            if size > n:
                f.seek(max(n, size - n))
                tail = f.read(n)
        return head + tail
    except OSError:
        return b""


def _sidecars(path, exts):
    folder, name = os.path.split(path)
    stem = os.path.splitext(name)[0]
    out = []
    try:
        files = os.listdir(folder or ".")
    except OSError:
        return out
    low = {f.lower(): f for f in files}
    for e in exts:
        for cand in (stem + e, stem + e.upper(), stem + "M01" + e, stem + "M01" + e.upper()):
            if cand.lower() in low:
                out.append(os.path.join(folder, low[cand.lower()]))
    return list(dict.fromkeys(out))


def parse_dji_srt(path, fps):
    """Per-frame values from a DJI .SRT file -> dict of arrays indexed by frame."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    blocks = re.split(r"\n\s*\n", text.replace("\r", ""))
    rows = []
    num = r"(-?\d+(?:\.\d+)?)"
    for b in blocks:
        m = re.search(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->", b)
        if not m:
            continue
        t = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000.0
        row = {"t": t}
        for key, pat in (("focal", r"focal_len\s*:\s*" + num), ("lat", r"latitude\s*:\s*" + num),
                         ("lon", r"longitude\s*:\s*" + num), ("rel_alt", r"rel_alt\s*:\s*" + num),
                         ("abs_alt", r"abs_alt\s*:\s*" + num), ("shutter", r"shutter\s*:\s*1/" + num)):
            mm = re.search(pat, b)
            if mm:
                row[key] = float(mm.group(1))
        g = re.search(r"GPS\s*\(\s*" + num + r"\s*,\s*" + num + r"\s*,\s*" + num, b)  # older firmware
        if g and "lat" not in row:
            row["lon"], row["lat"], row["abs_alt"] = float(g.group(1)), float(g.group(2)), float(g.group(3))
        rows.append(row)
    if not rows:
        return None
    n = int(round(rows[-1]["t"] * fps)) + 2
    out = {}
    for key in ("focal", "lat", "lon", "rel_alt", "abs_alt", "shutter"):
        arr = np.full(n, np.nan)
        for r in rows:
            if key in r:
                i = int(round(r["t"] * fps))
                if 0 <= i < n:
                    arr[i] = r[key]
        if np.isfinite(arr).any():
            good = np.isfinite(arr)
            arr = np.interp(np.arange(n), np.nonzero(good)[0], arr[good])
            out[key] = arr
    if "focal" in out and np.nanmedian(out["focal"]) > 150:  # some firmware writes 240 for 24 mm
        out["focal"] = out["focal"] / 10.0
    return out


def gps_to_enu(lat, lon, alt):
    """Local East-North-Up metres relative to the first sample."""
    R = 6378137.0
    lat0, lon0 = math.radians(lat[0]), math.radians(lon[0])
    e = (np.radians(lon) - lon0) * R * math.cos(lat0)
    n = (np.radians(lat) - lat0) * R
    u = alt - alt[0]
    return np.stack([e, n, u], 1)


def read(path, width, height, fps, log=print):
    """Collect priors for a clip. Returns dict (all keys optional)."""
    info = {}
    if not path or not os.path.isfile(path):
        return info
    blob = _read_head_tail(path)
    # ---------------------------------------------------------------- DJI
    for mid, (name, sensor, focal) in DJI_MODELS.items():
        if mid in blob:
            info.update(camera=name, sensor_mm=sensor, lens="prime")
            if focal:
                info["focal_mm"] = focal
            break
    if "camera" not in info and b"DJI" in blob[:2 << 20]:
        info.setdefault("camera", "DJI")
    srt = _sidecars(path, [".srt"])
    if srt:
        try:
            d = parse_dji_srt(srt[0], fps or 30.0)
        except Exception as e:  # pragma: no cover
            d = None
            log("Could not read %s: %s" % (os.path.basename(srt[0]), e))
        if d:
            info["srt"] = os.path.basename(srt[0])
            if "focal" in d:
                eq = float(np.median(d["focal"]))
                diag = math.hypot(width, height)
                info["focal_px_prior"] = eq / 43.27 * diag  # 35 mm-equivalent is defined on the diagonal
                info["focal_eq_mm"] = eq
                if np.nanmax(d["focal"]) / max(np.nanmin(d["focal"]), 1e-6) > 1.03:
                    info["lens"] = "zoom"
            if "lat" in d and "lon" in d:
                alt = d.get("rel_alt", d.get("abs_alt", np.zeros_like(d["lat"])))
                info["gps_enu"] = gps_to_enu(d["lat"], d["lon"], alt)
    # --------------------------------------------------------------- Sony
    xml = b""
    for sc in _sidecars(path, [".xml"]):
        try:
            with open(sc, "rb") as f:
                xml += f.read(1 << 20)
        except OSError:
            pass
    k = blob.find(b"<NonRealTimeMeta")
    if k >= 0:
        xml += blob[k:k + 200000]
    if xml:
        m = re.search(rb'<Device[^>]*modelName="([^"]+)"', xml)
        if m:
            model = m.group(1).decode("ascii", "replace")
            info["camera"] = "Sony " + model
            for pat, sw, label in SONY_SENSORS:
                if re.search(pat, model):
                    info["sensor_mm"] = sw
                    info["sensor_label"] = label
                    break
        m = re.search(rb'<Lens[^>]*modelName="([^"]+)"', xml)
        if m:
            lens = m.group(1).decode("ascii", "replace")
            info["lens_name"] = lens
            z = re.search(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*mm", lens)
            p = re.search(r"(\d+(?:\.\d+)?)\s*mm", lens)
            if z:
                info["lens"] = "zoom"
                info["zoom_range_mm"] = (float(z.group(1)), float(z.group(2)))
            elif p:
                info["lens"] = "prime"
                info["focal_mm"] = float(p.group(1))
        fm = re.search(rb'FocalLength[^0-9]{0,40}?(\d+(?:\.\d+)?)', xml)
        if fm and "focal_mm" not in info:
            info["focal_mm_hint"] = float(fm.group(1))
    if "focal_mm" in info and "sensor_mm" in info and "focal_px_prior" not in info:
        info["focal_px_prior"] = info["focal_mm"] / info["sensor_mm"] * width
    return info
