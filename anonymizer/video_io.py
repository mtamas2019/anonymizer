"""Videó be- és kimenet: OpenCV olvasás, ffmpeg írás (eredeti hang megtartásával)."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm", ".mpg", ".mpeg", ".ts", ".mts", ".h264", ".264"}


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    frames: int  # becsült (a konténer alapján)


def probe(path: Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Nem nyitható meg a videó: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if not 1.0 <= fps <= 240.0:
        fps = 25.0
    info = VideoInfo(
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        fps=float(fps),
        frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
    )
    cap.release()
    return info


def read_frames(path: Path) -> Iterator[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Nem nyitható meg a videó: {path}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def has_audio(path: Path) -> bool:
    if not shutil.which("ffprobe"):
        return False
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
         "-of", "json", str(path)],
        capture_output=True, text=True,
    )
    try:
        return bool(json.loads(r.stdout).get("streams"))
    except Exception:
        return False


def _nvenc_works() -> bool:
    if not shutil.which("ffmpeg"):
        return False
    r = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
         "color=c=black:s=256x256:d=0.1", "-c:v", "h264_nvenc", "-f", "null", "-"],
        capture_output=True,
    )
    return r.returncode == 0


def pick_encoder(preferred: str = "auto") -> str:
    if preferred != "auto":
        return preferred
    return "h264_nvenc" if _nvenc_works() else "libx264"


class VideoWriter:
    """Nyers BGR képkockák -> ffmpeg -> H.264 mp4, az eredeti hangsávval.

    A metaadatokat (pl. GPS, készülékinfó) csak keep_metadata esetén másoljuk át.
    """

    def __init__(self, src: Path, dst: Path, width: int, height: int, fps: float,
                 encoder: str = "auto", crf: int = 20, keep_audio: bool = True,
                 keep_metadata: bool = False):
        if not shutil.which("ffmpeg"):
            raise RuntimeError("Az ffmpeg nincs telepítve.")
        self.dst = Path(dst)
        self.dst.parent.mkdir(parents=True, exist_ok=True)
        self.encoder = pick_encoder(encoder)
        audio = keep_audio and has_audio(src)
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps}", "-i", "-"]
        if audio or keep_metadata:
            cmd += ["-i", str(src)]
        cmd += ["-map", "0:v:0"]
        if audio:
            cmd += ["-map", "1:a:0", "-c:a", "aac", "-b:a", "128k", "-shortest"]
        if self.encoder == "h264_nvenc":
            cmd += ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", str(crf), "-b:v", "0"]
        else:
            cmd += ["-c:v", self.encoder, "-preset", "medium", "-crf", str(crf)]
        cmd += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",  # a yuv420p páros méretet kér
                "-pix_fmt", "yuv420p", "-map_metadata", "1" if keep_metadata else "-1", "-movflags", "+faststart", str(self.dst)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray):
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        if self.proc.stdin:
            self.proc.stdin.close()
        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(f"Az ffmpeg hibával állt le (kód: {rc})")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        if exc_type is None:
            self.close()
        else:
            try:
                self.proc.kill()
            except Exception:
                pass
