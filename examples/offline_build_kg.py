from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from aura.core.config import AuraConfig
from aura.kg.generator import KGGenerator
from aura.kg.strategies.llm_nested_kg_generator import LLMNestedKGGenerationStrategy
from aura.llm.strategies.openrouter_chat import OpenRouterChatInvoker
from aura.pipelines.offline_kg_pipeline import OfflineKGPipeline
from aura.segmentation.segmenter import VideoSegmenter
from aura.segmentation.strategies.llm_action_segmenter import LLMActionSegmentationStrategy
from aura.transcription.strategies.openai_whisper_transcriber import OpenAIWhisperTranscriptionStrategy
from aura.transcription.transcriber import VideoTranscriber


if __name__ == "__main__":
    config = AuraConfig.from_env()
    openrouter_invoker = OpenRouterChatInvoker(config.openrouter)

    transcriber = VideoTranscriber(
        transcription_strategy=OpenAIWhisperTranscriptionStrategy(config.openai),
        config=config.transcription,
    )
    segmenter = VideoSegmenter(
        strategy=LLMActionSegmentationStrategy(
            invoker=openrouter_invoker,
            model=config.models.segmentation_model,
        )
    )
    kg_generator = KGGenerator(
        strategy=LLMNestedKGGenerationStrategy(
            invoker=openrouter_invoker,
            model=config.models.kg_generation_model,
        )
    )

    pipeline = OfflineKGPipeline(
        transcriber=transcriber,
        segmenter=segmenter,
        kg_generator=kg_generator,
    )

    video_dir = "video"

    domain_hints = {
        "domain": "E-Siap Application Tutorial",
        "known_machine_or_domain": ["E-Siap"],
        "known_terms": [
            "Excel",
            "Data",
            "Stock",
            "Sales"
        ],
    }
    additional_details = """
        Any video given must belong to exactly to this cloud: E-Siap Tutorial
    """

    result = pipeline.run_folder(
        video_dir,
        domain_hints=domain_hints,
        output_dir="offline_outputs",
        whisper_model=config.models.whisper_model,
        segmentation_model=config.models.segmentation_model,
        kg_model=config.models.kg_generation_model,
        kg_reasoning_enabled=False,
        kg_max_tokens=8192,
        max_concurrency=4,
        kg_additional_details=additional_details,
        segmenter_max_token=4096
    )

    print(json.dumps(result["paths"], ensure_ascii=False, indent=2))