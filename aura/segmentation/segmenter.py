from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from aura.core.json_utils import load_json
from aura.segmentation.postprocessor import (
    add_literal_speech_content,
    build_compact_word_timeline,
    get_duration_seconds,
    get_video_name,
    merge_bad_micro_segments,
    normalize_words,
    validate_and_fix_time_segments,
)
from aura.segmentation.strategies.llm_action_segmenter import LLMActionSegmentationStrategy, SEGMENTATION_MODEL


class VideoSegmenter:
    def __init__(self, *, strategy: Optional[LLMActionSegmentationStrategy] = None):
        self.strategy = strategy or LLMActionSegmentationStrategy()

    def segment_word_level_data(
        self,
        source_data: Dict[str, Any],
        *,
        input_json_path: str = "",
        output_json_path: Optional[str] = None,
        model: str = SEGMENTATION_MODEL,
        max_token = 4096,
    ) -> Dict[str, Any]:
        if "words" not in source_data:
            raise ValueError("Input JSON must contain `words`.")

        words = normalize_words(source_data["words"])
        video_name = get_video_name(source_data, input_json_path or source_data.get("video_path", "video"))
        duration_seconds = get_duration_seconds(source_data, words)

        word_timeline = build_compact_word_timeline(words)

        llm_result = self.strategy.segment_time_ranges(
            video_name=video_name,
            duration_seconds=duration_seconds,
            word_timeline=word_timeline,
            model=model,
            max_token=max_token
        )

        time_segments = validate_and_fix_time_segments(
            llm_result,
            video_name=video_name,
            duration_seconds=duration_seconds,
        )

        final_output = add_literal_speech_content(
            time_segments,
            words,
        )
        final_output = merge_bad_micro_segments(final_output)

        if output_json_path is not None:
            with open(output_json_path, "w", encoding="utf-8") as f:
                json.dump(final_output, f, ensure_ascii=False, indent=2)

        return final_output

    def segment_word_level_json(
        self,
        input_json_path: str,
        *,
        output_json_path: Optional[str] = None,
        model: str = SEGMENTATION_MODEL,
    ) -> Dict[str, Any]:
        source_data = load_json(input_json_path)

        if output_json_path is None:
            input_path = Path(input_json_path)
            output_json_path = str(
                input_path.with_name(input_path.stem + "_segments.json")
            )

        return self.segment_word_level_data(
            source_data,
            input_json_path=input_json_path,
            output_json_path=output_json_path,
            model=model,
        )


def segment_word_level_json_to_action_segments(
    input_json_path: str,
    *,
    output_json_path: Optional[str] = None,
    model: str = SEGMENTATION_MODEL,
) -> Dict[str, Any]:
    return VideoSegmenter().segment_word_level_json(
        input_json_path=input_json_path,
        output_json_path=output_json_path,
        model=model,
    )
