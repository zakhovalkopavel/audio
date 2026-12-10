from __future__ import annotations

"""ASR run checkpoints: resume after interrupt; skip if already complete."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


CKPT_VERSION = 1


def checkpoint_path(out_dir: Path, media_stem: str, model_id: str) -> Path:
    return out_dir / f"{media_stem}.{model_id}.asr.ckpt.json"


def make_fingerprint(
    *,
    media_stem: str,
    model_id: str,
    runtime: str,
    languages: list[str] | None,
    autodetect: bool,
    dictionary: Path | None,
    audio_path: Path,
) -> str:
    """Stable id for “same media + model + options + audio bytes identity”."""
    dict_key = ""
    if dictionary is not None and dictionary.is_file():
        st = dictionary.stat()
        dict_key = f"{dictionary.resolve()}|{st.st_size}|{int(st.st_mtime)}"
    audio_key = ""
    if audio_path.is_file():
        st = audio_path.stat()
        audio_key = f"{st.st_size}|{int(st.st_mtime)}"
    langs = ",".join(languages or []) if not autodetect else "auto"
    raw = "|".join(
        [
            media_stem,
            model_id,
            runtime,
            langs,
            "1" if autodetect else "0",
            dict_key,
            audio_key,
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


@dataclass
class Checkpoint:
    path: Path
    fingerprint: str
    status: str  # running | complete
    version_stem: str
    stamp: str
    resume_after_sec: float
    segments: list[dict[str, Any]]
    meta: dict[str, Any]

    @property
    def is_complete(self) -> bool:
        return self.status == "complete"

    @property
    def is_resumable(self) -> bool:
        return self.status == "running" and bool(self.segments)


def load_checkpoint(path: Path) -> Checkpoint | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if int(data.get("version", 0)) != CKPT_VERSION:
        return None
    return Checkpoint(
        path=path,
        fingerprint=str(data.get("fingerprint") or ""),
        status=str(data.get("status") or "running"),
        version_stem=str(data.get("version_stem") or ""),
        stamp=str(data.get("stamp") or ""),
        resume_after_sec=float(data.get("resume_after_sec") or 0.0),
        segments=list(data.get("segments") or []),
        meta=dict(data.get("meta") or {}),
    )


def save_checkpoint(ckpt: Checkpoint) -> None:
    payload = {
        "version": CKPT_VERSION,
        "fingerprint": ckpt.fingerprint,
        "status": ckpt.status,
        "version_stem": ckpt.version_stem,
        "stamp": ckpt.stamp,
        "resume_after_sec": ckpt.resume_after_sec,
        "segment_count": len(ckpt.segments),
        "segments": ckpt.segments,
        "meta": ckpt.meta,
    }
    ckpt.path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt.path.with_suffix(ckpt.path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp.replace(ckpt.path)


def new_checkpoint(
    path: Path,
    *,
    fingerprint: str,
    version_stem: str,
    stamp: str,
    meta: dict[str, Any],
) -> Checkpoint:
    return Checkpoint(
        path=path,
        fingerprint=fingerprint,
        status="running",
        version_stem=version_stem,
        stamp=stamp,
        resume_after_sec=0.0,
        segments=[],
        meta=meta,
    )


def mark_complete(ckpt: Checkpoint) -> None:
    ckpt.status = "complete"
    save_checkpoint(ckpt)
