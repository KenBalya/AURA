from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from aura.core.time_utils import seconds_to_timestamp, timestamp_to_seconds

def normalize_words(words: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized = []

    for w in words:
        if "word" not in w or "start" not in w or "end" not in w:
            continue

        word = str(w["word"]).strip()
        if not word:
            continue

        normalized.append({
            "word": word,
            "start": float(w["start"]),
            "end": float(w["end"]),
        })

    if not normalized:
        raise ValueError("No valid words found in input JSON.")

    normalized.sort(key=lambda x: (x["start"], x["end"]))
    return normalized

def get_video_name(data: Dict[str, Any], input_json_path: str) -> str:
    video_path = data.get("video_path", "")
    if video_path:
        return Path(video_path).stem
    return Path(input_json_path).stem

def get_duration_seconds(data: Dict[str, Any], words: List[Dict[str, Any]]) -> float:
    raw = data.get("raw_result", {}) or {}

    duration = (
        raw.get("duration")
        or raw.get("usage", {}).get("seconds")
        or data.get("duration")
    )

    if duration is not None:
        return float(duration)

    return float(words[-1]["end"])

def build_compact_word_timeline(words: List[Dict[str, Any]]) -> str:
    """
    Token-cheap input to LLM.

    Format:
    start end word

    Example:
    16.000 16.700 Pastikan
    16.700 17.160 mesin
    """
    return "\n".join(
        f"{w['start']:.3f} {w['end']:.3f} {w['word']}"
        for w in words
    )

def validate_and_fix_time_segments(
    llm_result: Dict[str, Any],
    *,
    video_name: str,
    duration_seconds: float,
) -> Dict[str, Any]:
    details = llm_result.get("details")

    if not isinstance(details, list) or not details:
        raise ValueError(
            "LLM output must contain non-empty `details` list.\n"
            + json.dumps(llm_result, ensure_ascii=False, indent=2)[:3000]
        )

    fixed = []
    last_end = -1.0

    for seg in details:
        if "start_time" not in seg or "end_time" not in seg:
            raise ValueError(f"Segment missing start_time/end_time: {seg}")

        start_sec = timestamp_to_seconds(str(seg["start_time"]))
        end_sec = timestamp_to_seconds(str(seg["end_time"]))

        start_sec = max(0.0, min(start_sec, duration_seconds))
        end_sec = max(0.0, min(end_sec, duration_seconds))

        if end_sec <= start_sec:
            continue

        # Non-continuous allowed, but overlap is not allowed.
        if start_sec < last_end:
            start_sec = last_end

        if end_sec <= start_sec:
            continue

        fixed.append({
            "segment_id": len(fixed) + 1,
            "start_time": seconds_to_timestamp(start_sec),
            "end_time": seconds_to_timestamp(end_sec),
        })

        last_end = end_sec

    if not fixed:
        raise ValueError("No valid segments after validation.")

    return {
        "video_name": video_name,
        "details": fixed,
    }

def reconstruct_speech_content_from_time_range(
    words: List[Dict[str, Any]],
    *,
    start_time: str,
    end_time: str,
) -> str:
    start_sec = timestamp_to_seconds(start_time)
    end_sec = timestamp_to_seconds(end_time)

    selected = []

    for w in words:
        midpoint = (float(w["start"]) + float(w["end"])) / 2.0

        if start_sec <= midpoint < end_sec:
            selected.append(w["word"])

    return " ".join(selected).strip()

def add_literal_speech_content(
    segmented: Dict[str, Any],
    words: List[Dict[str, Any]],
) -> Dict[str, Any]:
    output = {
        "video_name": segmented["video_name"],
        "details": [],
    }

    for seg in segmented["details"]:
        speech_content = reconstruct_speech_content_from_time_range(
            words,
            start_time=seg["start_time"],
            end_time=seg["end_time"],
        )

        # Skip silence / no-content segments.
        if not speech_content.strip():
            continue

        output["details"].append({
            "segment_id": len(output["details"]) + 1,
            "start_time": seg["start_time"],
            "end_time": seg["end_time"],
            "speech_content": speech_content,
        })

    return output

def merge_bad_micro_segments(
    result: Dict[str, Any],
    *,
    min_word_count: int = 4,
) -> Dict[str, Any]:
    details = result["details"]
    merged = []

    for seg in details:
        words = seg["speech_content"].split()

        is_bad_micro_segment = len(words) < min_word_count

        if is_bad_micro_segment and merged:
            prev = merged[-1]
            prev["end_time"] = seg["end_time"]
            prev["speech_content"] = (prev["speech_content"] + " " + seg["speech_content"]).strip()
        else:
            merged.append(dict(seg))

    for i, seg in enumerate(merged, start=1):
        seg["segment_id"] = i

    return {
        "video_name": result["video_name"],
        "details": merged,
    }

