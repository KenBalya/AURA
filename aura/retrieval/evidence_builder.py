from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Tuple


def clean_text(value: Any) -> str:
    return " ".join(str(value or "").split())


def safe_time_sort(value: Any) -> float:
    if value is None:
        return 0.0

    raw = str(value).strip()
    if not raw:
        return 0.0

    if ":" in raw:
        parts = raw.split(":")
        try:
            nums = [float(p) for p in parts]

            if len(nums) == 2:
                return nums[0] * 60 + nums[1]

            if len(nums) == 3:
                return nums[0] * 3600 + nums[1] * 60 + nums[2]

        except ValueError:
            return 0.0

    try:
        return float(raw)
    except ValueError:
        return 0.0


def format_time(value: Any) -> str:
    """
    Adaptive timestamp formatter.

    Supports:
    - 75 / 75.4 / "75.4" -> 01:15
    - "01:15" -> 01:15
    - "01:02:03" -> 01:02:03
    - weird string -> original string
    """

    if value is None:
        return "00:00"

    raw = str(value).strip()
    if not raw:
        return "00:00"

    if ":" in raw:
        parts = raw.split(":")
        try:
            nums = [int(float(p)) for p in parts]

            if len(nums) == 2:
                minutes, seconds = nums
                return f"{minutes:02d}:{seconds:02d}"

            if len(nums) == 3:
                hours, minutes, seconds = nums
                return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

        except ValueError:
            return raw

    try:
        total_seconds = int(float(raw))
    except ValueError:
        return raw

    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    return f"{minutes:02d}:{seconds:02d}"


def normalize_video_title(video: Any) -> str:
    video_title = clean_text(video) or "UNKNOWN_VIDEO"

    if not video_title.lower().endswith(".mp4"):
        video_title = f"{video_title}.mp4"

    return video_title


def build_evidence_block(rows: List[Dict[str, Any]]) -> str:
    """
    Baseline-aligned evidence block with adaptive time formatting.

    Format:
    Video: <video>.mp4
    Summary: <procedure_summary>

    [MM:SS–MM:SS]
    Caption : ...
    Speech Content: ...
    """

    if not rows:
        return "No evidence found."

    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)

    for row in rows:
        video = clean_text(row.get("video"))
        procedure_id = clean_text(row.get("procedure_id"))
        grouped[(video, procedure_id)].append(row)

    blocks: List[str] = []

    for (video, _procedure_id), proc_rows in grouped.items():
        proc_rows = sorted(
            proc_rows,
            key=lambda r: (
                int(float(r.get("step_idx") or 0)),
                safe_time_sort(r.get("t0")),
            ),
        )

        video_title = normalize_video_title(video)
        summary = clean_text(proc_rows[0].get("procedure_summary"))

        block_lines: List[str] = []
        block_lines.append(f"Video: {video_title}")

        if summary:
            block_lines.append(f"Summary: {summary}")

        block_lines.append("")

        for row in proc_rows:
            t0 = format_time(row.get("t0"))
            t1 = format_time(row.get("t1"))

            caption = clean_text(row.get("caption"))
            speech = clean_text(row.get("speech"))

            block_lines.append(f"[{t0}–{t1}]")

            if caption:
                block_lines.append(f"Caption : {caption}")

            if speech:
                block_lines.append(f"Speech Content: {speech}")

            block_lines.append("")

        blocks.append("\n".join(block_lines).strip())

    return "\n\n---\n\n".join(blocks)


class EvidenceBuilder:
    def build(self, rows: List[Dict[str, Any]]) -> str:
        return build_evidence_block(rows)