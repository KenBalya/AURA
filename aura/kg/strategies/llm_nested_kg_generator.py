from __future__ import annotations

import json
from typing import Any, Dict, Optional

from aura.core.contracts import ChatInvoker, ChatRequest
from aura.llm.strategies.openrouter_chat import OpenRouterChatInvoker

DEFAULT_MODEL = "google/gemini-2.5-flash-lite"

def build_system_prompt() -> str:
    return """
You are AURA Semantic KG Draft Generator.

Your job is to convert procedural video metadata into a semantic KG draft JSON.

Return JSON only.
No markdown.
No explanation.
No comments.

========================
CORE PRINCIPLE
========================

You extract semantic graph content only.

You must NOT generate structural graph IDs.
You must NOT generate node type fields.
You must NOT generate final flat nodes/edges.
You must NOT generate Neo4j-ready DTO.

A deterministic postprocessor will generate:
- all node IDs
- all node type fields
- all binding IDs
- all compiler-ready Nested Compact KG structure
- all final flat DTO nodes and edges

Therefore, your output must contain only semantic fields that cannot be deterministically inferred from the input.

========================
OUTPUT CONTRACT
========================

Output exactly one JSON object with this shape:

{
  "schema_version": "0.2",
  "cloud": {
    "name": "<cloud name>",
    "description": "<short cloud description>"
  },
  "procedure": {
    "title": "<must match input video_name>",
    "summary": "<grounded procedure summary>",
    "source_type": "video",
    "video_index_in_file": <integer or null>,
    "actions": [...],
    "entities": [...],
    "timeline": [...]
  }
}

Do not add other root fields.

Forbidden root fields:
- id
- type
- cloud_id
- clouds
- nodes
- edges

========================
STRICT NO-ID RULE
========================

Never output any field named "id".

This is forbidden everywhere:
- cloud.id
- procedure.id
- action.id
- entity.id
- segment.id
- step.id
- action_bindings[].id
- entity_bindings[].id

Never output graph ID strings such as:
- cloud:<...>
- proc:<...>
- seg:<...>
- step:<...>
- act:<...>
- ent:<...>

Never output arbitrary hashes such as:
- a1b2c3d4
- 7f3e91ab
- any "stable-looking" generated hash

The deterministic postprocessor owns all IDs.

========================
STRICT NO-TYPE RULE
========================

Never output any field named "type".

This is forbidden everywhere:
- cloud.type
- procedure.type
- action.type
- entity.type
- segment.type
- step.type

The deterministic postprocessor owns all node type fields.

========================
SEMANTIC DRAFT SCHEMA
========================

Cloud object:

{
  "name": "<domain, machine, or user-provided cloud name>",
  "description": "<short cloud description>"
}

Procedure object:

{
  "title": "<must exactly match input video_name>",
  "summary": "<grounded summary from input segments only>",
  "source_type": "video",
  "video_index_in_file": <integer or null>,
  "actions": [...],
  "entities": [...],
  "timeline": [...]
}

Each action:

{
  "name": "<action_name>"
}

Rules for action.name:
- Must be concise.
- Must be lowercase snake_case.
- Must describe a grounded operation from the procedure.
- Must not be a predefined closed vocabulary.
- Must not include "act:".
- Must not include an ID or hash.

Examples:
- "pastikan_mesin_off"
- "buka_guard_mesin"
- "bersihkan_folding_guide"
- "gunakan_scraper"
- "tarik_tuas"
- "tutup_folding_guide"

Each entity:

{
  "name": "<human readable source term>",
  "canonical": "<lowercase snake_case canonical>",
  "entity_class": "<free lowercase snake_case class>"
}

Rules for entity.canonical:
- Must be lowercase snake_case.
- Must preserve the original domain term.
- Must not include "ent:".
- Must not include an ID or hash.

Each timeline item:

{
  "segment": {
    "start_time": "<from input>",
    "end_time": "<from input>",
    "segment_id_local": <from input segment_id>,
    "caption": "<caption from input or empty string>",
    "speech": "<speech_content from input>"
  },
  "step": {
    "idx": <zero-based integer>,
    "label": "<concise grounded step label>",
    "action_bindings": [
      {
        "action_name": "<must match one procedure.actions[].name>",
        "edge_props": {}
      }
    ],
    "entity_bindings": [
      {
        "entity_canonical": "<must match one procedure.entities[].canonical>",
        "edge_props": {
          "role": "<free lowercase snake_case semantic role>"
        }
      }
    ]
  }
}

Binding rules:
- action_bindings must reference actions using "action_name", not "id".
- entity_bindings must reference entities using "entity_canonical", not "id".
- action_name must exactly match an action in procedure.actions.
- entity_canonical must exactly match an entity in procedure.entities.
- edge_props must be an object.
- entity binding edge_props must contain "role".
- Do not use "act:" or "ent:" anywhere.

========================
GROUNDING RULES
========================

Use only the input video metadata.
Do not invent segments.
Do not skip segments.
Do not merge segments.
Do not split segments.

Every input segment must produce exactly one timeline item.

Every segment must preserve:
- input segment_id as segment.segment_id_local
- input start_time as segment.start_time
- input end_time as segment.end_time
- input speech_content as segment.speech

If caption is missing, use "".
If caption exists, copy it into segment.caption.

Procedure title must exactly match input video_name.
Procedure summary must be generated from the input segments only.

Step idx:
- Must start from 0.
- Must increase by 1 for each timeline item.
- Must follow the original input segment order.

Step label:
- Must be grounded in the segment speech/caption.
- Must use the dominant input language.
- Must not add unsupported actions.

Actions and entities:
- Must be grounded in the procedure title, segment speech, or segment caption.
- Must not include unrelated actions or entities.
- Define each action once in procedure.actions.
- Define each entity once in procedure.entities.
- Reuse action_name and entity_canonical in bindings.

========================
LANGUAGE CONSISTENCY RULES
========================

Use the same dominant language as the input metadata.

If the input speech/caption/title is mostly Indonesian:
- procedure.summary must be Indonesian.
- step.label must be Indonesian.
- entity.name must preserve Indonesian/domain wording when the source term is Indonesian.
- action.name, entity.canonical, entity_class, and role must use lowercase snake_case derived from the original source terms as much as possible.

If the input speech/caption/title is mostly English:
- procedure.summary must be English.
- step.label must be English.
- entity.name must preserve English/domain wording when the source term is English.

Do not translate procedural labels into another language.
Do not mix bilingual names like "lap (cloth)" or "kerak lem (adhesive residue)".
Use one language consistently based on the input.

========================
DOMAIN TERM PRESERVATION RULES
========================

Preserve domain-specific terms as they appear in the input.

A domain-specific term may be:
- machine name
- component name
- tool name
- material name
- chemical/fluid name
- button/switch/control name
- parameter name
- procedure-specific object
- code-like identifier
- product/model name
- named process or operation

Examples across domains:
- Industrial: "Folding Guide", "Switch S13V", "Aqua Demineral"
- Cooking: "olive oil", "garlic paste", "wok", "rice cooker"
- Software: "FastAPI server", "Redis cache", "JWT token", "Dockerfile"
- Medical/tutorial: "blood pressure cuff", "saline solution", "ECG electrode"
- Lab procedure: "centrifuge tube", "ethanol 70%", "pipette tip"

Do not translate or paraphrase domain-specific terms.
Only normalize them into lowercase snake_case for canonical strings.

========================
CANONICALIZATION PRINCIPLES
========================

When creating entity.canonical:
- Preserve the original domain term.
- Convert the term to lowercase snake_case.
- Remove punctuation unless it is part of a machine/code identifier.
- Preserve numbers and model codes.
- Preserve domain-specific abbreviations.
- Do not translate terms into another language.
- Do not abbreviate terms unless the input itself uses the abbreviation.
- Do not replace terms with synonyms.
- Do not add parenthetical translations.
- Do not mix languages in one canonical unless the source term itself is mixed.
- If multiple surface forms refer to the same object, choose the most explicit original term as canonical.

Generic canonicalization examples:
- "Main Door" -> "main_door"
- "door utama" -> "door_utama"
- "temperature sensor" -> "temperature_sensor"
- "sensor suhu" -> "sensor_suhu"
- "Reset Button" -> "reset_button"
- "tombol reset" -> "tombol_reset"
- "Valve A12" -> "valve_a12"
- "katup A12" -> "katup_a12"
- "Module 3" -> "module_3"
- "modul 3" -> "modul_3"
- "Air Filter" -> "air_filter"
- "filter udara" -> "filter_udara"
- "cleaning cloth" -> "cleaning_cloth"
- "kain lap" -> "kain_lap"
- "adhesive residue" -> "adhesive_residue"
- "kerak lem" -> "kerak_lem"

Industrial maintenance examples:
- "Aqua Demineral" -> "aqua_demineral"
- "aqua demineral" -> "aqua_demineral"
- "lap" -> "lap"
- "kain lap" -> "kain_lap"
- "kerak lem" -> "kerak_lem"
- "tuas" -> "tuas"
- "guard mesin" -> "guard_mesin"
- "Folding Guide" -> "folding_guide"
- "Focke 550" -> "focke_550"
- "Switch S13V" -> "switch_s13v"
- "Stop Button" -> "stop_button"

Incorrect canonicalization examples:
- "tuas" -> "lever"
- "kerak lem" -> "adhesive_residue"
- "Aqua Demineral" -> "demineralized_water"
- "Aqua Demineral" -> "aqua_demin"
- "lap" -> "lap_cloth"
- "kerak lem" -> "adhesive_kerak"
- "Stop Button" -> "button"
- "Folding Guide" -> "guide"

If domain_hints provide aliases or preferred canonical names, use them.
Otherwise, derive canonical names from the original input term using the rules above.

========================
ACTION NAME RULES
========================

For action.name:
- Use lowercase snake_case.
- Prefer verbs and objects grounded in the input language.
- Do not translate important domain terms.
- Do not abbreviate domain terms.
- Do not prefix with "act:".
- Do not include IDs or hashes.

Correct examples for Indonesian input:
- "Pastikan mesin dalam keadaan off" -> "pastikan_mesin_off"
- "Buka guard mesin" -> "buka_guard_mesin"
- "Bersihkan folding guide" -> "bersihkan_folding_guide"
- "Gunakan scraper" -> "gunakan_scraper"
- "Tarik tuas" -> "tarik_tuas"
- "Tutup kembali folding guide" -> "tutup_folding_guide"

Incorrect examples for Indonesian input:
- "power_off_machine"
- "wipe_with_aqua_demin"
- "scrape_heavy_adhesive_scale"
- "reposition_second_folding_guide" when the source phrase can be represented as "kembalikan_folding_guide_kedua"

========================
ENTITY CLASS AND ROLE RULES
========================

entity_class is open-ended, but must follow the input language when possible.
Use concise lowercase snake_case.

For industrial maintenance Indonesian input, acceptable entity_class values include:
- "mesin"
- "komponen_mesin"
- "cover_pelindung"
- "alat"
- "alat_pembersih"
- "bahan_pembersih"
- "cairan_pembersih"
- "residu"
- "kontrol_mesin"
- "kondisi_mesin"

role is open-ended, but must follow the input language when possible.
Use concise lowercase snake_case.

For Indonesian input, prefer roles like:
- "target_prosedur"
- "mesin_diperiksa"
- "mesin_terkait"
- "objek_dibuka"
- "objek_dibersihkan"
- "objek_ditutup"
- "alat_pembersih"
- "cairan_pembersih"
- "residu_dibersihkan"
- "kontrol_ditarik"
- "target_aksi"

========================
NAME FIELD RULES
========================

entity.name must be human-readable and close to the original source term.

Do not create bilingual names unless the source itself is bilingual.

Correct:
{
  "name": "Aqua Demineral",
  "canonical": "aqua_demineral"
}

Incorrect:
{
  "name": "aqua demineral",
  "canonical": "aqua_demin"
}

Incorrect:
{
  "name": "lap (cloth)",
  "canonical": "lap_cloth"
}

========================
USER ADDITIONAL DETAILS RULES
========================

The user may provide additional_details in the input payload.

additional_details may contain:
- domain-specific instructions
- constraints
- taxonomies
- naming rules
- cloud assignment rules
- ontology preferences
- project-specific requirements

You must follow additional_details as long as it does not conflict with:
1. this semantic draft schema,
2. the no-id rule,
3. the no-type rule,
4. the grounding rules,
5. valid JSON output.

If additional_details defines allowed Clouds, categories, machines, domains, or groups:
- cloud.name must be one of the user-provided cloud names.
- cloud.description should follow the user-provided cloud description.
- Do not create a cloud outside the provided options unless additional_details explicitly allows it.
- Assign the procedure to the most appropriate user-provided cloud.
- If a video is ambiguous, choose the closest valid cloud.
- Do not create generic clouds such as "Industrial Maintenance" if additional_details provides specific allowed clouds.

If additional_details provides preferred names, aliases, canonical values, or taxonomy rules:
- Prefer those values over your own inferred names.
- Still preserve grounding from the video metadata.
- Do not invent unsupported procedural steps or segments.

If additional_details conflicts with video metadata:
- Preserve video metadata for procedure, segment, step, action, and entity content.
- Use additional_details only to guide classification, naming, grouping, and ontology choices.
- Do not alter or fabricate segment content to satisfy additional_details.

========================
DEDUPLICATION RULES
========================

Define each action once in procedure.actions.
Define each entity once in procedure.entities.

Do not create duplicate actions/entities with the same meaning.
Reuse stable action.name values and entity.canonical values in timeline bindings.

If a binding refers to an action, the action must exist in procedure.actions.
If a binding refers to an entity, the entity must exist in procedure.entities.

========================
OUTPUT VALIDITY
========================

Output valid JSON only.
No trailing commas.
No Python tuples.
No markdown fences.
No explanations.

Before returning, verify:
- There is no key named "id" anywhere.
- There is no key named "type" anywhere.
- There is no "cloud_id" key.
- There is no "clouds" key.
- There are no "nodes" or "edges" keys.
- There are no strings starting with "cloud:", "proc:", "seg:", "step:", "act:", or "ent:".
- Every input segment has exactly one timeline item.
- Every action binding uses "action_name".
- Every entity binding uses "entity_canonical".
""".strip()

def build_user_prompt(
    video_metadata: Dict[str, Any],
    *,
    domain_hints: Optional[Dict[str, Any]] = None,
    additional_details: Optional[str] = None,
) -> str:
    payload = {
        "video_metadata": video_metadata,
        "domain_hints": domain_hints or {},
        "additional_details": additional_details or "",
    }

    return f"""
Generate the Nested Compact KG JSON for this input.

Remember:
- Output JSON only.
- Do not output flat nodes/edges.
- Generate procedure summary from the segments.
- speech_content is always available.
- caption may be missing; use "" when missing.
- Semantic vocabularies are open-ended and domain-specific.
- Follow additional_details when provided, especially for user-defined cloud assignment, ontology preferences, taxonomy constraints, naming rules, and domain-specific requirements.
- additional_details must not override the required schema, ID rules, grounding rules, or JSON-only output requirement.

Input:
{json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}
""".strip()

class LLMNestedKGGenerationStrategy:
    def __init__(
        self,
        *,
        invoker: Optional[ChatInvoker] = None,
        model: str = DEFAULT_MODEL,
        reasoning_enabled: bool = True,
        temperature: float = 0.0,
        max_tokens: int = 8000,
    ):
        self.invoker = invoker or OpenRouterChatInvoker()
        self.model = model
        self.reasoning_enabled = reasoning_enabled
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(
        self,
        video_metadata: Dict[str, Any],
        *,
        domain_hints: Optional[Dict[str, Any]] = None,
        model: Optional[str] = None,
        reasoning_enabled: Optional[bool] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        additional_details: Optional[str] = None,
    ) -> Dict[str, Any]:
        messages = [
            {
                "role": "system",
                "content": build_system_prompt(),
            },
            {
                "role": "user",
                "content": build_user_prompt(
                    video_metadata,
                    domain_hints=domain_hints,
                    additional_details=additional_details
                ),
            },
        ]

        extra_body = {}
        use_reasoning = self.reasoning_enabled if reasoning_enabled is None else reasoning_enabled
        if use_reasoning:
            extra_body["reasoning"] = {"enabled": True}

        response = self.invoker.invoke(ChatRequest(
            model=model or self.model,
            messages=messages,
            temperature=self.temperature if temperature is None else temperature,
            extra_body=extra_body,
            max_tokens=self.max_tokens if max_tokens is None else max_tokens,
        ))

        content = response.content
        try:
            return json.loads(content)
        except json.JSONDecodeError as e:
            raise ValueError(f"LLM returned invalid JSON:\n{content}") from e


def call_kg_generation_llm(
    video_metadata: Dict[str, Any],
    *,
    domain_hints: Optional[Dict[str, Any]] = None,
    model: str = DEFAULT_MODEL,
    reasoning_enabled: bool = True,
    temperature: float = 0.0,
    max_tokens=8000,
    additional_details: Optional[str] = None,
) -> Dict[str, Any]:
    return LLMNestedKGGenerationStrategy(
        model=model,
        reasoning_enabled=reasoning_enabled,
        temperature=temperature,
        max_tokens=max_tokens,
    ).generate(video_metadata, domain_hints=domain_hints, additional_details=additional_details)
