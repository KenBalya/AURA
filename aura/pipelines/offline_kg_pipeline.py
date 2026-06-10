from __future__ import annotations

import asyncio
import inspect
import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

from aura.kg.generator import KGGenerator
from aura.kg.strategies.deterministic_nested_to_flat_compiler import (
    DeterministicNestedToFlatCompiler,
)
from aura.segmentation.segmenter import VideoSegmenter
from aura.transcription.transcriber import VideoTranscriber


class OfflineKGPipeline:
    def __init__(
        self,
        *,
        transcriber: Optional[VideoTranscriber] = None,
        segmenter: Optional[VideoSegmenter] = None,
        kg_generator: Optional[KGGenerator] = None,
        kg_compiler: Optional[DeterministicNestedToFlatCompiler] = None,
    ):
        self.transcriber = transcriber
        self.segmenter = segmenter
        self.kg_generator = kg_generator
        self.kg_compiler = kg_compiler or DeterministicNestedToFlatCompiler()

    def run(self, video_path: str, *, domain_hints: Optional[Dict[str, Any]] = None, transcript_json_path: Optional[str] = None, segments_json_path: Optional[str] = None, nested_kg_json_path: Optional[str] = None, flat_dto_json_path: Optional[str] = None, whisper_model: str = "whisper-1", segmentation_model: str = "qwen/qwen3-235b-a22b-2507", kg_model: str = "google/gemini-2.5-flash-lite", kg_reasoning_enabled: bool = True, kg_max_tokens: int = 8000, kg_additional_details: Optional[str] = None) -> Dict[str, Any]:
        video = Path(video_path)
        if transcript_json_path is None:
            transcript_json_path = str(video.with_suffix(".json"))
        if segments_json_path is None:
            segments_json_path = str(video.with_name(video.stem + "_segments.json"))
        if nested_kg_json_path is None:
            nested_kg_json_path = str(video.with_name(video.stem + "_nested_kg.json"))
        if flat_dto_json_path is None:
            flat_dto_json_path = str(video.with_name(video.stem + "_compiled_dto.json"))
        transcriber = self.transcriber or VideoTranscriber()
        segmenter = self.segmenter or VideoSegmenter()
        kg_generator = self.kg_generator or KGGenerator()
        transcript = transcriber.transcribe_video(video_path=str(video), output_json_path=transcript_json_path, model=whisper_model)
        segments = segmenter.segment_word_level_data(transcript, input_json_path=transcript_json_path, output_json_path=segments_json_path, model=segmentation_model)
        semantic_or_nested_kg = self._generate_kg(kg_generator=kg_generator, video_metadata=segments, domain_hints=domain_hints, model=kg_model, reasoning_enabled=kg_reasoning_enabled, max_tokens=kg_max_tokens, kg_additional_details=kg_additional_details)
        nested_kg = self.to_compiler_ready_nested_kg(semantic_or_nested_kg)
        with open(nested_kg_json_path, "w", encoding="utf-8") as f:
            json.dump(nested_kg, f, ensure_ascii=False, indent=2)
        flat_dto = self.kg_compiler.compile(nested_kg)
        with open(flat_dto_json_path, "w", encoding="utf-8") as f:
            json.dump(flat_dto, f, ensure_ascii=False, indent=2)
        return {"transcript": transcript, "segments": segments, "nested_kg": nested_kg, "flat_dto": flat_dto, "paths": {"transcript_json_path": transcript_json_path, "segments_json_path": segments_json_path, "nested_kg_json_path": nested_kg_json_path, "flat_dto_json_path": flat_dto_json_path}}

    def run_folder(self, video_dir: str, *, domain_hints: Optional[Dict[str, Any]] = None, output_dir: Optional[str] = None, video_extensions: Optional[Sequence[str]] = None, whisper_model: str = "whisper-1", segmentation_model: str = "qwen/qwen3-235b-a22b-2507", kg_model: str = "google/gemini-2.5-flash-lite", kg_reasoning_enabled: bool = True, kg_max_tokens: int = 8000, max_concurrency: int = 4, kg_additional_details: Optional[str] = None, segmenter_max_token: int = 4096) -> Dict[str, Any]:
        return asyncio.run(self.arun_folder(video_dir, domain_hints=domain_hints, output_dir=output_dir, video_extensions=video_extensions, whisper_model=whisper_model, segmentation_model=segmentation_model, kg_model=kg_model, kg_reasoning_enabled=kg_reasoning_enabled, kg_max_tokens=kg_max_tokens, max_concurrency=max_concurrency, kg_additional_details=kg_additional_details, segmenter_max_token=segmenter_max_token))

    async def arun_folder(self, video_dir: str, *, domain_hints: Optional[Dict[str, Any]] = None, output_dir: Optional[str] = None, video_extensions: Optional[Sequence[str]] = None, whisper_model: str = "whisper-1", segmentation_model: str = "qwen/qwen3-235b-a22b-2507", 
                          kg_model: str = "google/gemini-2.5-flash-lite", 
                          kg_reasoning_enabled: bool = True, 
                          kg_max_tokens: int = 8000, 
                          max_concurrency: int = 4, 
                          kg_additional_details: Optional[str] = None,
                          segmenter_max_token: int = 4096) -> Dict[str, Any]:
        video_root = Path(video_dir)
        if not video_root.exists():
            raise FileNotFoundError(f"Video directory not found: {video_root}")
        if not video_root.is_dir():
            raise NotADirectoryError(f"Expected directory, got file: {video_root}")
        allowed_extensions = {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in (video_extensions or [".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"])}
        videos = sorted([path for path in video_root.iterdir() if path.is_file() and path.suffix.lower() in allowed_extensions], key=lambda p: p.name.lower())
        if not videos:
            raise FileNotFoundError(f"No video files found in {video_root}. Allowed extensions: {sorted(allowed_extensions)}")
        output_root = Path(output_dir) if output_dir else video_root
        transcript_dir = output_root / "transcript_result"
        segmented_dir = output_root / "segmented_result"
        kg_dir = output_root / "kg_per_procedure"
        transcript_dir.mkdir(parents=True, exist_ok=True)
        segmented_dir.mkdir(parents=True, exist_ok=True)
        kg_dir.mkdir(parents=True, exist_ok=True)
        grouped_nested_kg_path = output_root / "grouped_nested_kg.json"
        final_flat_dto_path = output_root / "final_compiled_dto.json"
        transcriber = self.transcriber or VideoTranscriber()
        segmenter = self.segmenter or VideoSegmenter()
        kg_generator = self.kg_generator or KGGenerator()
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        semaphore = asyncio.Semaphore(max_concurrency)
        async def run_in_thread(func, *args, **kwargs):
            async with semaphore:
                return await asyncio.to_thread(func, *args, **kwargs)
        async def gather_with_progress(stage_name: str, coroutines: List[Any]) -> List[Any]:
            total = len(coroutines)
            results: List[Any] = [None] * total
            async def indexed_task(index: int, coroutine: Any):
                result = await coroutine
                return index, result
            tasks = [asyncio.create_task(indexed_task(index, coroutine)) for index, coroutine in enumerate(coroutines)]
            if tqdm is None:
                print(f"{stage_name}: 0/{total}")
                completed = 0
                for task in asyncio.as_completed(tasks):
                    index, result = await task
                    results[index] = result
                    completed += 1
                    print(f"{stage_name}: {completed}/{total}")
                return results
            progress_bar = tqdm(total=total, desc=stage_name, unit="video", dynamic_ncols=True)
            try:
                for task in asyncio.as_completed(tasks):
                    index, result = await task
                    results[index] = result
                    progress_bar.update(1)
            finally:
                progress_bar.close()
            return results
        def transcribe_one(video: Path) -> Dict[str, Any]:
            transcript_json_path = transcript_dir / f"{video.stem}_transcribed.json"
            transcript = transcriber.transcribe_video(video_path=str(video), output_json_path=str(transcript_json_path), model=whisper_model)
            return {"video_path": str(video), "video_title": video.stem, "transcript": transcript, "paths": {"transcript_json_path": str(transcript_json_path)}}
        def segment_one(item: Dict[str, Any]) -> Dict[str, Any]:
            video_title = item["video_title"]
            segments_json_path = segmented_dir / f"{video_title}_segmented.json"
            segments = segmenter.segment_word_level_data(item["transcript"], input_json_path=item["paths"]["transcript_json_path"], output_json_path=str(segments_json_path), model=segmentation_model, max_token=segmenter_max_token)
            return {"video_path": item["video_path"], "video_title": video_title, "transcript": item["transcript"], "segments": segments, "paths": {**item["paths"], "segments_json_path": str(segments_json_path)}}
        def generate_kg_one(item: Dict[str, Any]) -> Dict[str, Any]:
            video_title = item["video_title"]
            nested_kg_json_path = kg_dir / f"{video_title}_kg.json"
            semantic_or_nested_kg = self._generate_kg(kg_generator=kg_generator, video_metadata=item["segments"], domain_hints=domain_hints, model=kg_model, reasoning_enabled=kg_reasoning_enabled, max_tokens=kg_max_tokens, kg_additional_details=kg_additional_details)
            nested_kg = self.to_compiler_ready_nested_kg(semantic_or_nested_kg)
            with open(nested_kg_json_path, "w", encoding="utf-8") as f:
                json.dump(nested_kg, f, ensure_ascii=False, indent=2)
            return {"video_path": item["video_path"], "video_title": video_title, "transcript": item["transcript"], "segments": item["segments"], "nested_kg": nested_kg, "paths": {**item["paths"], "nested_kg_json_path": str(nested_kg_json_path)}}
        print("=" * 80)
        print("AURA Offline KG Pipeline")
        print("=" * 80)
        print(f"Video directory : {video_root}")
        print(f"Output directory: {output_root}")
        print(f"Total videos    : {len(videos)}")
        print(f"Concurrency     : {max_concurrency}")
        print("=" * 80)
        print("\n[Stage 1/4] Transcribing raw videos...")
        transcript_items = await gather_with_progress("Transcribing videos", [run_in_thread(transcribe_one, video) for video in videos])
        print("\n[Stage 2/4] Segmenting transcripts...")
        segmented_items = await gather_with_progress("Segmenting transcripts", [run_in_thread(segment_one, item) for item in transcript_items])
        print("\n[Stage 3/4] Generating semantic KG draft per procedure...")
        kg_items = await gather_with_progress("Generating KG per procedure", [run_in_thread(generate_kg_one, item) for item in segmented_items])
        print("\n[Stage 4/4] Grouping generated KGs by Cloud and compiling final DTO...")
        grouped_nested_kg = self.group_nested_kgs_by_cloud([item["nested_kg"] for item in kg_items])
        with open(grouped_nested_kg_path, "w", encoding="utf-8") as f:
            json.dump(grouped_nested_kg, f, ensure_ascii=False, indent=2)
        final_flat_dto = self.kg_compiler.compile(grouped_nested_kg)
        with open(final_flat_dto_path, "w", encoding="utf-8") as f:
            json.dump(final_flat_dto, f, ensure_ascii=False, indent=2)
        print("\n" + "=" * 80)
        print("AURA Offline KG Pipeline completed.")
        print("=" * 80)
        print(f"Transcript outputs : {transcript_dir}")
        print(f"Segmented outputs  : {segmented_dir}")
        print(f"KG outputs         : {kg_dir}")
        print(f"Grouped nested KG  : {grouped_nested_kg_path}")
        print(f"Final compiled DTO : {final_flat_dto_path}")
        print("=" * 80)
        return {"video_dir": str(video_root), "output_dir": str(output_root), "videos": [str(video) for video in videos], "transcripts": [{"video_path": item["video_path"], "video_title": item["video_title"], "transcript": item["transcript"], "paths": {"transcript_json_path": item["paths"]["transcript_json_path"]}} for item in transcript_items], "segments": [{"video_path": item["video_path"], "video_title": item["video_title"], "segments": item["segments"], "paths": {"segments_json_path": item["paths"]["segments_json_path"]}} for item in segmented_items], "nested_kgs": [{"video_path": item["video_path"], "video_title": item["video_title"], "nested_kg": item["nested_kg"], "paths": {"nested_kg_json_path": item["paths"]["nested_kg_json_path"]}} for item in kg_items], "grouped_nested_kg": grouped_nested_kg, "final_flat_dto": final_flat_dto, "items": kg_items, "paths": {"transcript_result_dir": str(transcript_dir), "segmented_result_dir": str(segmented_dir), "kg_per_procedure_dir": str(kg_dir), "grouped_nested_kg_path": str(grouped_nested_kg_path), "final_flat_dto_path": str(final_flat_dto_path), "transcript_json_paths": [item["paths"]["transcript_json_path"] for item in transcript_items], "segments_json_paths": [item["paths"]["segments_json_path"] for item in segmented_items], "nested_kg_json_paths": [item["paths"]["nested_kg_json_path"] for item in kg_items]}}

    def run_from_segmented_metadata(self, video_metadata: Dict[str, Any], *, domain_hints: Optional[Dict[str, Any]] = None, nested_kg_json_path: Optional[str] = None, flat_dto_json_path: Optional[str] = None, kg_model: str = "google/gemini-2.5-flash-lite", kg_reasoning_enabled: bool = True, kg_max_tokens: int = 8000, kg_additional_details: Optional[str] = None) -> Dict[str, Any]:
        kg_generator = self.kg_generator or KGGenerator()
        semantic_or_nested_kg = self._generate_kg(kg_generator=kg_generator, video_metadata=video_metadata, domain_hints=domain_hints, model=kg_model, reasoning_enabled=kg_reasoning_enabled, max_tokens=kg_max_tokens, kg_additional_details=kg_additional_details)
        nested_kg = self.to_compiler_ready_nested_kg(semantic_or_nested_kg)
        flat_dto = self.kg_compiler.compile(nested_kg)
        if nested_kg_json_path:
            with open(nested_kg_json_path, "w", encoding="utf-8") as f:
                json.dump(nested_kg, f, ensure_ascii=False, indent=2)
        if flat_dto_json_path:
            with open(flat_dto_json_path, "w", encoding="utf-8") as f:
                json.dump(flat_dto, f, ensure_ascii=False, indent=2)
        return {"nested_kg": nested_kg, "flat_dto": flat_dto}

    @staticmethod
    def _generate_kg(*, kg_generator: KGGenerator, video_metadata: Any, domain_hints: Optional[Dict[str, Any]], model: str, reasoning_enabled: bool, max_tokens: int, kg_additional_details: Optional[str]) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {"domain_hints": domain_hints, "model": model, "reasoning_enabled": reasoning_enabled, "max_tokens": max_tokens}
        signature = inspect.signature(kg_generator.generate)
        if "kg_additional_details" in signature.parameters:
            kwargs["kg_additional_details"] = kg_additional_details
        elif "additional_details" in signature.parameters:
            kwargs["additional_details"] = kg_additional_details
        elif kg_additional_details:
            patched_domain_hints = dict(domain_hints or {})
            patched_domain_hints["additional_details"] = kg_additional_details
            kwargs["domain_hints"] = patched_domain_hints
        return kg_generator.generate(video_metadata, **kwargs)

    @staticmethod
    def _canonicalize_text(value: Any) -> str:
        value = str(value or "").strip().lower()
        value = re.sub(r"[^a-z0-9]+", "_", value)
        value = re.sub(r"_+", "_", value)
        value = value.strip("_")
        return value or "unknown"

    @staticmethod
    def _require_dict(value: Any, ctx: str) -> Dict[str, Any]:
        if not isinstance(value, dict):
            raise ValueError(f"{ctx} must be dict, got {type(value).__name__}")
        return value

    @staticmethod
    def _require_list(value: Any, ctx: str) -> List[Any]:
        if not isinstance(value, list):
            raise ValueError(f"{ctx} must be list, got {type(value).__name__}")
        return value

    @staticmethod
    def _as_int(value: Any, *, fallback: int, ctx: str) -> int:
        if isinstance(value, bool):
            return fallback
        if isinstance(value, int):
            return value
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.isdigit():
                return int(stripped)
        return fallback

    @staticmethod
    def _string(value: Any, *, fallback: str = "") -> str:
        if value is None:
            return fallback
        return str(value)

    @classmethod
    def _extract_action_name_from_binding(cls, binding: Dict[str, Any]) -> str:
        if binding.get("action_name"):
            return cls._canonicalize_text(binding["action_name"])
        if binding.get("name"):
            return cls._canonicalize_text(binding["name"])
        if binding.get("id"):
            raw = str(binding["id"])
            if raw.startswith("act:"):
                raw = raw[len("act:"):]
            return cls._canonicalize_text(raw)
        return ""

    @classmethod
    def _extract_entity_canonical_from_binding(cls, binding: Dict[str, Any]) -> str:
        if binding.get("entity_canonical"):
            return cls._canonicalize_text(binding["entity_canonical"])
        if binding.get("canonical"):
            return cls._canonicalize_text(binding["canonical"])
        if binding.get("id"):
            raw = str(binding["id"])
            if raw.startswith("ent:"):
                raw = raw[len("ent:"):]
            return cls._canonicalize_text(raw)
        return ""

    @classmethod
    def to_compiler_ready_nested_kg(cls, kg: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(kg, dict):
            raise TypeError(f"KG output must be dict, got {type(kg).__name__}")
        if kg.get("schema_version") != "0.2":
            raise ValueError(f"KG output has unsupported schema_version={kg.get('schema_version')!r}. Expected '0.2'.")
        if "cloud" in kg and "procedure" in kg:
            return cls._semantic_draft_to_nested_kg(kg)
        if "clouds" in kg:
            return cls._legacy_nested_to_deterministic_nested_kg(kg)
        raise ValueError("KG output must be either semantic draft schema with keys `cloud` and `procedure`, or legacy nested schema with key `clouds`.")

    @classmethod
    def _semantic_draft_to_nested_kg(cls, draft: Dict[str, Any]) -> Dict[str, Any]:
        cloud = cls._require_dict(draft.get("cloud"), "root.cloud")
        procedure = cls._require_dict(draft.get("procedure"), "root.procedure")
        nested_cloud = cls._build_cloud_node_from_semantic(cloud)
        nested_procedure = cls._build_procedure_node_from_semantic(procedure)
        nested_cloud["procedures"].append(nested_procedure)
        return {"schema_version": "0.2", "cloud_id": "cloud:multi", "clouds": [nested_cloud]}

    @classmethod
    def _legacy_nested_to_deterministic_nested_kg(cls, legacy: Dict[str, Any]) -> Dict[str, Any]:
        clouds = cls._require_list(legacy.get("clouds"), "root.clouds")
        compiler_ready_kgs: List[Dict[str, Any]] = []
        for cloud_idx, cloud in enumerate(clouds):
            if not isinstance(cloud, dict):
                continue
            procedures = cloud.get("procedures", [])
            if not isinstance(procedures, list):
                continue
            for procedure in procedures:
                if not isinstance(procedure, dict):
                    continue
                semantic_draft = cls._legacy_procedure_to_semantic_draft(cloud=cloud, procedure=procedure)
                compiler_ready_kgs.append(cls._semantic_draft_to_nested_kg(semantic_draft))
        if not compiler_ready_kgs:
            raise ValueError("Legacy nested KG contains no procedures.")
        return cls._group_compiler_ready_nested_kgs(compiler_ready_kgs)

    @classmethod
    def _legacy_procedure_to_semantic_draft(cls, *, cloud: Dict[str, Any], procedure: Dict[str, Any]) -> Dict[str, Any]:
        cloud_props = cloud.get("props") if isinstance(cloud.get("props"), dict) else {}
        proc_props = procedure.get("props") if isinstance(procedure.get("props"), dict) else {}
        actions = []
        for action in procedure.get("actions", []) or []:
            if not isinstance(action, dict):
                continue
            action_props = action.get("props") if isinstance(action.get("props"), dict) else {}
            name = action_props.get("name") or action.get("name")
            if not name and action.get("id"):
                raw = str(action["id"])
                name = raw[len("act:"):] if raw.startswith("act:") else raw
            if name:
                actions.append({"name": cls._canonicalize_text(name)})
        entities = []
        for entity in procedure.get("entities", []) or []:
            if not isinstance(entity, dict):
                continue
            entity_props = entity.get("props") if isinstance(entity.get("props"), dict) else {}
            canonical = entity_props.get("canonical") or entity.get("canonical")
            if not canonical and entity.get("id"):
                raw = str(entity["id"])
                canonical = raw[len("ent:"):] if raw.startswith("ent:") else raw
            canonical = cls._canonicalize_text(canonical)
            if canonical:
                entities.append({"name": cls._string(entity_props.get("name") or entity.get("name"), fallback=canonical.replace("_", " ")), "canonical": canonical, "entity_class": cls._canonicalize_text(entity_props.get("entity_class") or entity.get("entity_class") or "entity")})
        timeline = []
        for item_idx, item in enumerate(procedure.get("timeline", []) or []):
            if not isinstance(item, dict):
                continue
            segment = item.get("segment") if isinstance(item.get("segment"), dict) else {}
            step = item.get("step") if isinstance(item.get("step"), dict) else {}
            segment_props = segment.get("props") if isinstance(segment.get("props"), dict) else segment
            step_props = step.get("props") if isinstance(step.get("props"), dict) else step
            action_bindings = []
            for binding in step.get("action_bindings", []) or []:
                if not isinstance(binding, dict):
                    continue
                action_name = cls._extract_action_name_from_binding(binding)
                if action_name:
                    edge_props = binding.get("edge_props") if isinstance(binding.get("edge_props"), dict) else {}
                    action_bindings.append({"action_name": action_name, "edge_props": deepcopy(edge_props)})
            entity_bindings = []
            for binding in step.get("entity_bindings", []) or []:
                if not isinstance(binding, dict):
                    continue
                entity_canonical = cls._extract_entity_canonical_from_binding(binding)
                if entity_canonical:
                    edge_props = binding.get("edge_props") if isinstance(binding.get("edge_props"), dict) else {}
                    edge_props = deepcopy(edge_props)
                    if "role" not in edge_props:
                        edge_props["role"] = "related_entity"
                    entity_bindings.append({"entity_canonical": entity_canonical, "edge_props": edge_props})
            timeline.append({"segment": {"start_time": cls._string(segment_props.get("start_time")), "end_time": cls._string(segment_props.get("end_time")), "segment_id_local": cls._as_int(segment_props.get("segment_id_local"), fallback=item_idx + 1, ctx=f"legacy.timeline[{item_idx}].segment.segment_id_local"), "caption": cls._string(segment_props.get("caption")), "speech": cls._string(segment_props.get("speech") or segment_props.get("speech_content"))}, "step": {"idx": cls._as_int(step_props.get("idx"), fallback=item_idx, ctx=f"legacy.timeline[{item_idx}].step.idx"), "label": cls._string(step_props.get("label")), "action_bindings": action_bindings, "entity_bindings": entity_bindings}})
        return {"schema_version": "0.2", "cloud": {"name": cls._string(cloud_props.get("name"), fallback="Unknown Cloud"), "description": cls._string(cloud_props.get("description"), fallback="Procedures grouped under this cloud.")}, "procedure": {"title": cls._string(proc_props.get("title"), fallback="Untitled Procedure"), "summary": cls._string(proc_props.get("summary")), "source_type": cls._string(proc_props.get("source_type"), fallback="video"), "video_index_in_file": proc_props.get("video_index_in_file"), "actions": actions, "entities": entities, "timeline": timeline}}

    @classmethod
    def _build_cloud_node_from_semantic(cls, cloud: Dict[str, Any]) -> Dict[str, Any]:
        name = cls._string(cloud.get("name"), fallback="Unknown Cloud").strip() or "Unknown Cloud"
        description = cls._string(cloud.get("description"), fallback=f"Procedures grouped under {name}.").strip() or f"Procedures grouped under {name}."
        return {"id": "cloud:" + cls._canonicalize_text(name), "type": "Cloud", "props": {"name": name, "description": description}, "procedures": []}

    @classmethod
    def _build_procedure_node_from_semantic(cls, procedure: Dict[str, Any]) -> Dict[str, Any]:
        title = cls._string(procedure.get("title"), fallback="Untitled Procedure").strip() or "Untitled Procedure"
        procedure_id = "proc:" + cls._canonicalize_text(title)
        source_type = cls._string(procedure.get("source_type"), fallback="video") or "video"
        video_index_in_file = procedure.get("video_index_in_file")
        if video_index_in_file is not None and not isinstance(video_index_in_file, int):
            if isinstance(video_index_in_file, str) and video_index_in_file.strip().isdigit():
                video_index_in_file = int(video_index_in_file.strip())
            else:
                video_index_in_file = None
        action_by_name: Dict[str, Dict[str, Any]] = {}
        entity_by_canonical: Dict[str, Dict[str, Any]] = {}
        for action in procedure.get("actions", []) or []:
            if not isinstance(action, dict):
                continue
            action_name = cls._canonicalize_text(action.get("name"))
            if action_name:
                action_by_name.setdefault(action_name, {"id": "act:" + action_name, "type": "Action", "props": {"name": action_name}})
        for entity in procedure.get("entities", []) or []:
            if not isinstance(entity, dict):
                continue
            canonical = cls._canonicalize_text(entity.get("canonical") or entity.get("name"))
            if canonical:
                name = cls._string(entity.get("name"), fallback=canonical.replace("_", " ")).strip() or canonical.replace("_", " ")
                entity_class = cls._canonicalize_text(entity.get("entity_class") or "entity")
                entity_by_canonical.setdefault(canonical, {"id": "ent:" + canonical, "type": "Entity", "props": {"name": name, "canonical": canonical, "entity_class": entity_class}})
        raw_timeline = procedure.get("timeline") or []
        if not isinstance(raw_timeline, list):
            raw_timeline = []
        timeline_items: List[Dict[str, Any]] = []
        used_segment_ids = set()
        next_segment_id = 1
        for item_idx, item in enumerate(raw_timeline):
            if not isinstance(item, dict):
                continue
            segment = item.get("segment") if isinstance(item.get("segment"), dict) else {}
            step = item.get("step") if isinstance(item.get("step"), dict) else {}
            segment_id_local = cls._as_int(segment.get("segment_id_local"), fallback=item_idx + 1, ctx=f"procedure.timeline[{item_idx}].segment.segment_id_local")
            if segment_id_local <= 0 or segment_id_local in used_segment_ids:
                while next_segment_id in used_segment_ids:
                    next_segment_id += 1
                segment_id_local = next_segment_id
            used_segment_ids.add(segment_id_local)
            step_idx = cls._as_int(step.get("idx"), fallback=item_idx, ctx=f"procedure.timeline[{item_idx}].step.idx")
            action_bindings: List[Dict[str, Any]] = []
            for binding in step.get("action_bindings", []) or []:
                if not isinstance(binding, dict):
                    continue
                action_name = cls._extract_action_name_from_binding(binding)
                if not action_name:
                    continue
                action_by_name.setdefault(action_name, {"id": "act:" + action_name, "type": "Action", "props": {"name": action_name}})
                edge_props = binding.get("edge_props") if isinstance(binding.get("edge_props"), dict) else {}
                action_bindings.append({"id": "act:" + action_name, "edge_props": deepcopy(edge_props)})
            entity_bindings: List[Dict[str, Any]] = []
            for binding in step.get("entity_bindings", []) or []:
                if not isinstance(binding, dict):
                    continue
                entity_canonical = cls._extract_entity_canonical_from_binding(binding)
                if not entity_canonical:
                    continue
                entity_by_canonical.setdefault(entity_canonical, {"id": "ent:" + entity_canonical, "type": "Entity", "props": {"name": entity_canonical.replace("_", " "), "canonical": entity_canonical, "entity_class": "entity"}})
                edge_props = binding.get("edge_props") if isinstance(binding.get("edge_props"), dict) else {}
                edge_props = deepcopy(edge_props)
                edge_props["role"] = cls._canonicalize_text(edge_props.get("role") or "related_entity")
                entity_bindings.append({"id": "ent:" + entity_canonical, "edge_props": edge_props})
            timeline_items.append({"segment": {"id": f"seg:{procedure_id}:{segment_id_local}", "type": "Segment", "props": {"start_time": cls._string(segment.get("start_time")), "end_time": cls._string(segment.get("end_time")), "segment_id_local": segment_id_local, "caption": cls._string(segment.get("caption")), "speech": cls._string(segment.get("speech") or segment.get("speech_content"))}}, "step": {"id": f"step:{procedure_id}:{step_idx:02d}", "type": "Step", "props": {"idx": step_idx, "label": cls._string(step.get("label"))}, "action_bindings": action_bindings, "entity_bindings": entity_bindings}})
        timeline_items.sort(key=lambda x: x["step"]["props"]["idx"])
        if [item["step"]["props"]["idx"] for item in timeline_items] != list(range(len(timeline_items))):
            for new_idx, item in enumerate(timeline_items):
                segment_id_local = item["segment"]["props"]["segment_id_local"]
                item["step"]["props"]["idx"] = new_idx
                item["step"]["id"] = f"step:{procedure_id}:{new_idx:02d}"
                item["segment"]["id"] = f"seg:{procedure_id}:{segment_id_local}"
        return {"id": procedure_id, "type": "Procedure", "props": {"title": title, "summary": cls._string(procedure.get("summary")), "source_type": source_type, "video_index_in_file": video_index_in_file}, "actions": [action_by_name[name] for name in sorted(action_by_name)], "entities": [entity_by_canonical[canonical] for canonical in sorted(entity_by_canonical)], "timeline": timeline_items}

    @classmethod
    def _cloud_group_key(cls, cloud: Dict[str, Any]) -> str:
        props = cloud.get("props") or {}
        name = props.get("name")
        if name:
            return cls._canonicalize_text(str(name))
        cloud_id = str(cloud.get("id") or "cloud:unknown")
        if cloud_id.startswith("cloud:"):
            cloud_id = cloud_id[len("cloud:"):]
        return cls._canonicalize_text(cloud_id)

    @classmethod
    def _normalize_cloud_node(cls, cloud: Dict[str, Any]) -> Dict[str, Any]:
        props = cloud.get("props") or {}
        name = str(props.get("name") or "Unknown Cloud").strip() or "Unknown Cloud"
        description = str(props.get("description") or f"Procedures grouped under {name}.").strip() or f"Procedures grouped under {name}."
        return {"id": "cloud:" + cls._canonicalize_text(name), "type": "Cloud", "props": {"name": name, "description": description}, "procedures": []}

    @classmethod
    def _rename_procedure_id(cls, procedure: Dict[str, Any], *, new_procedure_id: str) -> Dict[str, Any]:
        procedure = deepcopy(procedure)
        procedure["id"] = new_procedure_id
        for item in procedure.get("timeline", []) or []:
            segment = item.get("segment") or {}
            step = item.get("step") or {}
            segment_props = segment.get("props") or {}
            step_props = step.get("props") or {}
            segment_id_local = segment_props.get("segment_id_local")
            step_idx = step_props.get("idx")
            if isinstance(segment_id_local, int):
                segment["id"] = f"seg:{new_procedure_id}:{segment_id_local}"
            if isinstance(step_idx, int):
                step["id"] = f"step:{new_procedure_id}:{step_idx:02d}"
        return procedure

    @staticmethod
    def _harmonize_registry_nodes(procedure: Dict[str, Any], *, global_actions_by_id: Dict[str, Dict[str, Any]], global_entities_by_id: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        procedure = deepcopy(procedure)
        fixed_actions = []
        seen_action_ids = set()
        for action in procedure.get("actions", []) or []:
            action_id = action.get("id")
            if not action_id or action_id in seen_action_ids:
                continue
            if action_id not in global_actions_by_id:
                global_actions_by_id[action_id] = deepcopy(action)
            fixed_actions.append(deepcopy(global_actions_by_id[action_id]))
            seen_action_ids.add(action_id)
        fixed_entities = []
        seen_entity_ids = set()
        for entity in procedure.get("entities", []) or []:
            entity_id = entity.get("id")
            if not entity_id or entity_id in seen_entity_ids:
                continue
            if entity_id not in global_entities_by_id:
                global_entities_by_id[entity_id] = deepcopy(entity)
            fixed_entities.append(deepcopy(global_entities_by_id[entity_id]))
            seen_entity_ids.add(entity_id)
        procedure["actions"] = fixed_actions
        procedure["entities"] = fixed_entities
        return procedure

    @classmethod
    def group_nested_kgs_by_cloud(cls, nested_kgs: List[Dict[str, Any]]) -> Dict[str, Any]:
        compiler_ready_kgs = [cls.to_compiler_ready_nested_kg(nested_kg) for nested_kg in nested_kgs]
        return cls._group_compiler_ready_nested_kgs(compiler_ready_kgs)

    @classmethod
    def _group_compiler_ready_nested_kgs(cls, compiler_ready_kgs: List[Dict[str, Any]]) -> Dict[str, Any]:
        grouped_clouds: Dict[str, Dict[str, Any]] = {}
        procedure_by_id: Dict[str, Dict[str, Any]] = {}
        global_actions_by_id: Dict[str, Dict[str, Any]] = {}
        global_entities_by_id: Dict[str, Dict[str, Any]] = {}
        for kg_idx, nested_kg in enumerate(compiler_ready_kgs):
            clouds = cls._require_list(nested_kg.get("clouds"), f"compiler_ready_kgs[{kg_idx}].clouds")
            for cloud_idx, cloud in enumerate(clouds):
                if not isinstance(cloud, dict):
                    continue
                procedures = cloud.get("procedures", [])
                if not isinstance(procedures, list) or not procedures:
                    continue
                cloud_key = cls._cloud_group_key(cloud)
                if cloud_key not in grouped_clouds:
                    grouped_clouds[cloud_key] = cls._normalize_cloud_node(cloud)
                for proc_idx, procedure in enumerate(procedures):
                    if not isinstance(procedure, dict):
                        continue
                    procedure = deepcopy(procedure)
                    procedure = cls._harmonize_registry_nodes(procedure, global_actions_by_id=global_actions_by_id, global_entities_by_id=global_entities_by_id)
                    procedure_id = procedure.get("id")
                    if not isinstance(procedure_id, str) or not procedure_id.startswith("proc:"):
                        title = (procedure.get("props") or {}).get("title") or "untitled_procedure"
                        procedure_id = "proc:" + cls._canonicalize_text(title)
                        procedure = cls._rename_procedure_id(procedure, new_procedure_id=procedure_id)
                    if procedure_id in procedure_by_id:
                        existing = procedure_by_id[procedure_id]
                        if existing == procedure:
                            continue
                        base_id = procedure_id
                        suffix = 2
                        while procedure_id in procedure_by_id:
                            procedure_id = f"{base_id}_{suffix}"
                            suffix += 1
                        procedure = cls._rename_procedure_id(procedure, new_procedure_id=procedure_id)
                    procedure_by_id[procedure_id] = deepcopy(procedure)
                    grouped_clouds[cloud_key]["procedures"].append(procedure)
        final_clouds = [cloud for _, cloud in sorted(grouped_clouds.items(), key=lambda kv: kv[1]["props"]["name"].lower()) if cloud.get("procedures")]
        if not final_clouds:
            raise ValueError("No procedures found after grouping generated KGs by cloud.")
        return {"schema_version": "0.2", "cloud_id": "cloud:multi", "clouds": final_clouds}
