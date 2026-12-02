"""Frame sources: video files (FFmpeg, hardware decode when available) and
image sequences (PNG/JPG/TIFF/EXR...).  Frames are decoded and downscaled to
the tracking proxy in a background thread so decoding overlaps tracking."""

import os
import queue
import re
import threading

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".exr", ".bmp", ".webp", ".jp2", ".hdr"}


def is_image_file(path):
    return os.path.splitext(path)[1].lower() in IMAGE_EXTS


def find_sequence(path):
    """Given one file of an image sequence return the sorted list of frames."""
    folder, name = os.path.split(path)
    stem, ext = os.path.splitext(name)
    m = re.search(r"(\d+)(?!.*\d)", stem)
    if not m:
        return [path]
    prefix, suffix = stem[: m.start()], stem[m.end():]
    pat = re.compile(re.escape(prefix) + r"(\d+)" + re.escape(suffix) + re.escape(ext) + "$", re.IGNORECASE)
    files = []
    for f in os.listdir(folder or "."):
        mm = pat.match(f)
        if mm:
            files.append((int(mm.group(1)), os.path.join(folder, f)))
    files.sort()
    return [f for _, f in files] or [path]


def imread_any(path):
    """cv2.imread that also works with non-ASCII paths on Windows."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if img is not None:
            return img
    except Exception:
        pass
    return cv2.imread(path, cv2.IMREAD_UNCHANGED)


def _to_uint8(img):
    if img is None:
        return None
    if img.dtype == np.uint8:
        out = img
    elif img.dtype == np.uint16:
        out = (img >> 8).astype(np.uint8)
    else:  # float (EXR / HDR): simple display transform
        x = np.clip(np.nan_to_num(img.astype(np.float32)), 0.0, None)
        x = x / (1.0 + x) * 1.6  # soft roll-off keeps highlights trackable
        out = (np.clip(x, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    elif out.shape[2] == 4:
        out = cv2.cvtColor(out, cv2.COLOR_BGRA2BGR)
    return out


class FrameSource:
    """Sequential frame reader.  Yields (frame_index, bgr_uint8)."""

    def __init__(self, path, first=0, last=None, expected_size=None, hw_accel=True, log=print):
        self.path = path
        self.first = max(0, int(first))
        self.last = last
        self.log = log
        self.files = None
        self.cap = None
        self.hw = False
        if is_image_file(path):
            self.files = find_sequence(path)
            img = _to_uint8(imread_any(self.files[0]))
            if img is None:
                raise RuntimeError("Cannot read image: %s" % self.files[0])
            self.height, self.width = img.shape[:2]
            self.fps = 24.0
            self.count = len(self.files)
        else:
            self.cap = self._open_video(path, hw_accel)
            self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            # Match Blender's idea of the frame orientation (rotation metadata).
            if expected_size and expected_size[0] > 0:
                ew, eh = expected_size
                if (self.width, self.height) == (eh, ew) and ew != eh:
                    try:
                        auto = self.cap.get(cv2.CAP_PROP_ORIENTATION_AUTO)
                        self.cap.release()
                        self.cap = self._open_video(path, hw_accel, orientation_auto=0 if auto else 1)
                        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        log("Adjusted video orientation to match Blender (%dx%d)" % (self.width, self.height))
                    except Exception:
                        pass
            self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 24.0)
            self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if self.width <= 0 or self.height <= 0:
            raise RuntimeError("Could not determine frame size of %s" % path)
        n_avail = self.count if self.count > 0 else 10 ** 9
        self.end = n_avail if last is None else min(int(last) + 1, n_avail)

    def _open_video(self, path, hw_accel, orientation_auto=None):
        cap = None
        if hw_accel:
            try:
                params = [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY]
                if orientation_auto is not None:
                    params += [cv2.CAP_PROP_ORIENTATION_AUTO, orientation_auto]
                cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG, params)
                if cap.isOpened():
                    ok, _ = cap.read()
                    if ok:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        accel = int(cap.get(cv2.CAP_PROP_HW_ACCELERATION) or 0)
                        self.hw = accel > 0
                        if self.hw:
                            self.log("Hardware video decoding enabled")
                        # re-open: seeking back is not reliable for every codec
                        cap.release()
                        cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG, params)
                    else:
                        cap.release()
                        cap = None
                else:
                    cap = None
            except Exception:
                cap = None
        if cap is None:
            self.hw = False
            cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
            if orientation_auto is not None:
                try:
                    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, orientation_auto)
                except Exception:
                    pass
            if not cap.isOpened():
                cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError("Cannot open video: %s" % path)
        return cap

    def frames(self):
        if self.files is not None:
            for i in range(self.first, min(self.end, len(self.files))):
                img = _to_uint8(imread_any(self.files[i]))
                if img is None:
                    self.log("Warning: unreadable frame %s" % self.files[i])
                    return
                yield i, img
            return
        i = 0
        # frame-accurate: decode sequentially up to the first frame
        while i < self.first:
            if not self.cap.grab():
                return
            i += 1
        while i < self.end:
            ok, img = self.cap.read()
            if not ok or img is None:
                return
            yield i, _to_uint8(img)
            i += 1

    def close(self):
        if self.cap is not None:
            self.cap.release()


class ProxyReader:
    """Decode + downscale in a background thread.

    Yields (index, gray_proxy, bgr_proxy)."""

    def __init__(self, source, proxy_w, proxy_h, maxsize=16):
        self.source = source
        self.size = (int(proxy_w), int(proxy_h))
        self.q = queue.Queue(maxsize=maxsize)
        self.error = None
        self._stop = False
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        try:
            for idx, img in self.source.frames():
                if self._stop:
                    break
                if (img.shape[1], img.shape[0]) != self.size:
                    small = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
                else:
                    small = img
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                while not self._stop:
                    try:
                        self.q.put((idx, gray, small), timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except Exception as e:  # pragma: no cover - surfaced to caller
            self.error = e
        finally:
            while True:
                try:
                    self.q.put(None, timeout=0.2)
                    break
                except queue.Full:
                    if self._stop:
                        break

    def __iter__(self):
        while True:
            item = self.q.get()
            if item is None:
                if self.error is not None:
                    raise self.error
                return
            yield item

    def stop(self):
        self._stop = True
