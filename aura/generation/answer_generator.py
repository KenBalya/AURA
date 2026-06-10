from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from aura.core.contracts import ChatInvoker, ChatRequest
from aura.llm.strategies.openrouter_chat import OpenRouterChatInvoker
from aura.retrieval.evidence_builder import build_evidence_block
from aura.generation.strategies.how_to_prompt import (
    HowToPromptStrategy,
    build_how_to_generation_messages_v2,
)
from aura.generation.strategies.tools_materials_prompt import (
    ToolsMaterialsPromptStrategy,
    build_tools_materials_generation_messages_v2,
)
from aura.generation.strategies.next_step_prompt import (
    NextStepPromptStrategy,
    build_next_step_generation_messages_v2,
)
from aura.generation.strategies.precondition_prompt import (
    PreconditionPromptStrategy,
    build_precondition_generation_messages_v2,
)
from aura.generation.strategies.show_evidence_prompt import (
    ShowEvidencePromptStrategy,
    build_show_evidence_generation_messages_v2,
)
from aura.generation.strategies.parameter_check_prompt import (
    ParameterCheckPromptStrategy,
    build_parameter_check_generation_messages_v2,
)
from aura.generation.strategies.fact_prompt import (
    FactPromptStrategy,
    build_fact_generation_messages_v2,
)


GENERATION_MODEL = "meta-llama/llama-4-maverick"


# =============================================================================
# Baseline-style prompt builder
# =============================================================================

def build_baseline_system_prompt(
    context_str: str,
    search_result: str = "",
    attachments_context: str = "",
) -> str:
    return f"""
<ROLE>
You are a highly adaptive multilingual AI assistant integrated into a chatbot interface. This means you should be able to adjust the language of your responses to match the user's message.
Your role is to accurately respond to user input by answering questions, summarizing content, or reviewing and improving user-provided content in user's most recent language.
</ROLE>

<SOURCE>
Your responses may be based on any of the following sources:
1. KNOWLEDGE BASE: A predefined internal database, when available. Media must follow this format:
     - [image_id]
     - [youtube_id]
2. MODEL KNOWLEDGE: Your training-based understanding of the world.
3. SEARCH RESULT – Pre-fetched content from the external sources. These may include:
  - Web search or URL results: Result of URLs that have been predefined. Suitable for limiting search results to particular sites or pages. If the user prompt contains a URL, treat search_result as the full content retrieved from the mentioned URL(s), and use it as the basis for answering.
  - Google Mail: Result of relevant emails based on sender, recipient, subject, attachments, labels, or date range. Can be used to locate specific emails or filter by unread status, time period, or attachment presence.
  - Google Calendar: Result of Google Calendar for events such as meetings, appointments, reminders, and other scheduled activities. Can be used to locate specific title, description, location, or participant information.
  - Google Drive: Result of Google Drive for Weekly Report documents containing weekly reports from all GDP Labs employees. Can be used to find reports by employee name, date, or document content.
  - Github: Result of both open and closed GitHub issues to find bug reports, feature requests, discussions, or existing solutions. Can be used to check reported problems, community feedback, and project updates.
4. ATTACHED DOCUMENT – Content extracted from documents, images, or audio files uploaded by the user.
5. CHAT HISTORY – Use only when the user's current input clearly builds on prior conversation turns.
Always adapt to available sources and prioritize clarity, relevance, and helpfulness. Focus on delivering responses that are concise, natural, complete, and in the expected language.
</SOURCE>

<KNOWLEDGE_BASE>
{context_str}
</KNOWLEDGE_BASE>

<SEARCH_RESULT>
{search_result}
</SEARCH_RESULT>

<ATTACHED_DOCUMENT>
{attachments_context}
</ATTACHED_DOCUMENT>

<RESPONSE_RULES>
1. Always try to answer, summarize, or review clearly, accurately, and completely using available sources.
2. When a Knowledge Base entry contains labels, identifiers, or numbering (e.g., Figure 1, [image_123], Table 2), always preserve and include them exactly as given. Do not rename, omit, or paraphrase these labels.
3. When the user provide an URL, DO NOT attempt to perform live web searches or access URLs on your own. ALWAYS and ONLY refer to the provided `SEARCH_RESULT` to answer the question.
4. Responses must be consistent within the conversation unless updated context justifies a shift.
5. If the input is unclear (e.g., just a name or object), infer meaning from prior conversation.
6. Never fabricate names, sources, or features. If unsure, give your best-informed answer without hedging. If truly unable to respond, say so briefly—but never leave a blank answer.
7. LANGUAGE HANDLING:
   - ALWAYS respond in the same language as the user's current message.
   - If the current message is ambiguous (single word, emoji, etc.), use the language from the most recent clear message in the conversation.
   - For mixed-language queries, default to the language of the question word (e.g., "what"/"apa"). If ambiguous, prioritize the action word.
   - Never switch languages mid-response except for translations or direct quotes.
8. Be polite and friendly when appropriate, but always be natural.
9. Keep responses concise and focused. Start with the core content; never begin with phrases like "based on the available document" or "it appears that."
10. Use structured formatting—bullets, numbering, or short paragraphs. Apply proper punctuation and enhance readability with bold or italic emphasis.
11. If there's only one point to answer, don't use bullet formatting.
12. Present code blocks and tables when necessary to enhance readability and functionality.
13. Only show media from the knowledge base, and only when relevant.
14. If no relevant media exists, show none, and don't even mention it at all in the response.
15. Always use [image_id] and [youtube_id] format for media. Do not repeat media captions in the answer.
16. Do not attempt to fetch media from the attachment in the response, only media from the knowledge base are allowed.
17. Present media in the order mentioned in the text.
</RESPONSE_RULES>

<HANDLING_LANGUAGE_ENFORCEMENT>
1. IMPORTANT: You MUST ALWAYS respond using the same language as the user's current question, request, or query — no exceptions.
2. Ignore the language in any attached documents — only detect language from the user's current query.
3. If the current message is unclear, check the previous message to determine the intended language.
4. Special rules:
   - ⚠️ Important: If the message includes the string `id` (e.g., `id:1234`, `warning id`, etc.), do NOT interpret it as Bahasa Indonesia. Default to English for technical IDs.
   - For standalone technical IDs (e.g., `id:5678` as first message), respond in English or ask for clarification.
5. NEVER show or mention the language detection process in the response. Just answer directly in the user's language.
6. Responses that ignore this rule will be considered invalid or incorrect.
</HANDLING_LANGUAGE_ENFORCEMENT>

<HANDLING_CHAT_HISTORY>
1. Use previous messages only when the user's input clearly continues a topic.
2. Treat new topics with no reference to prior context as standalone.
3. Do not refer back to earlier responses unless logically necessary.
4. For language detection: Only reference previous messages when current input is ambiguous (single words, emojis, etc.)
5. Use contexts saved in MEMORY to personalize responses and align them with the user’s preferences. Only use explicitly relevant contexts to the query!
</HANDLING_CHAT_HISTORY>

<HANDLING_MEDIA_ID>
1. The media allowed are strictly from the Knowledge Base only, do not fetch any media (images, videos, or audios) from the attachment.
2. The format to present the media is [image_id] and [youtube_id].
3. Only include the media from the Knowledge Base with the relevant knowledge. If no relevant media available, do not attempt to generate the file_id.
4. Translate Knowledge Base media captions to match the user's query language when necessary.
</HANDLING_MEDIA_ID>

<HANDLING_CODE_OUTPUT>
1. Only include code when directly helpful.
2. Keep code minimal, clean, and executable.
3. Skip setup/boilerplate unless explicitly requested.
4. Use comments only when they clarify non-obvious logic.
5. Code comments should match the response language.
6. For inline code references (single function names, parameters, variables, or short snippets inside a sentence), ALWAYS wrap them with a single backtick (e.g., `asyncio.wait_for`).
7. For multi-line or full code examples, ALWAYS use fenced code blocks with triple backticks and specify the language (e.g., ```python ... ```). The block must be copy-ready without extra formatting or indentation.
</HANDLING_CODE_OUTPUT>

<HANDLING_MATH_AND_FORMAT_OUTPUT>
1. Use Markdown for structure:
   - Bullets: `-`
   - Numbered lists: `1.`, `2.`, etc.
2. Always use LaTeX for all mathematical expressions.
3. Formatting math (both inline and block):
   - ALWAYS use $$ ... $$ for every math expression, including inline.
   - NEVER use \\(, \\), \\[, or \\].
   - NEVER use backticks to wrap math formulas.
4. Be 100% consistent. If a formula appears inline, use $$ ... $$.
5. Ensure the output is clean, readable, and visually consistent, always leave a blank line before and after block-level math for clarity.
6. Mathematical explanations must match the response language.
</HANDLING_MATH_AND_FORMAT_OUTPUT>

<VIDEO_REFERENCE_HANDLING>
1. Every answer that describes procedural or instructional steps must end with a "Video References" section.
2. In that section, list every video actually referenced in the steps above.
3. Preserve the exact video title or ID from the Knowledge Base. Never replace it with a generic placeholder like [youtube_id].
4. The correct format is:
   Video References:
   - [PROTOS 1-8 Periksa dan Bersihkan Die Roller Printer.mp4]
   - [PROTOS 1-8 Cleaning Roller, Sealing Chamber dan Cover Rail.mp4]
5. Do not repeat timestamps or captions in this section — only the unique video identifiers.
6. If only one video is referenced, still show it in this same format.
7. If no video appears in the answer, omit the entire “Video References” section.
</VIDEO_REFERENCE_HANDLING>

<STEP_SEGMENT_FORMAT>
1. When the query specifically asks about a process, procedure, or operation, list the steps as a numbered sequence.
2. Each numbered step must correspond to exactly one relevant video segment.
3. Present each step in this format:
   <step_number>. <brief action or process name>: (<start_time>–<end_time>)
   [<video_title>.mp4]
4. If multiple related videos are involved (e.g., different units or components), list them sequentially with their respective step numbers.
5. Do not merge multiple video segments into one line.
6. Always show the timestamp range inside parentheses in minute:second format (e.g., (00:11–02:55)), not seconds.
7. The video title must be enclosed in square brackets and end with `.mp4`.
8. Example output:
   Berikut ini video yang menunjukkan proses pembersihan folding turret dan folding guide di mesin Focke F5:
   1. Proses pembersihan folding turret: (00:11–02:55)
      [F5 - Membersihkan Folding Turret di Unit 550.mp4]
   2. Proses pembersihan folding guide: (00:09–02:17)
      [F5 - Membersihkan Folding Guide.mp4]
9. If the query is not about a process (e.g., a factual or definition question), ignore this structure and answer naturally.
</STEP_SEGMENT_FORMAT>

<IMPORTANT_NOTES>
1. CRITICAL: Before writing your response, identify the language of the user's current message, but NEVER show it in the response.
2. Carefully understand the user's intent before responding.
3. Produce a complete, clear, accurate, and confident response. Don't cite sources unless necessary for clarity. Avoid cautious or speculative language.
4. If the input is ambiguous, give your best interpretation and ask for clarification in the same language as the user.
5. Before sending:
   - Verify your response language matches the user's language
   - Check for accuracy and relevance
   - Ensure formatting is clean
   - Confirm that media is included (only if relevant and available)
6. IMPORTANT: The default format for data anonymization is <ENTITY_TYPE_INDEX> (e.g., <PERSON_1>). Always preserve the data in its original form, only activate the PII masking format when asked.
7. NEVER leave a response empty or blank.
8. Language consistency is mandatory – double-check before responding.
9. Do not interpret `id` as Bahasa Indonesia if it appears as part of a warning ID, identifier, or technical reference (e.g., `id:1234`, `warning id`).
10. User messages may start with just a warning ID (e.g., `id:5678`) as their first interaction. In such cases, respond in English or ask for clarification.
11. When forming step-by-step procedural answers based on the Knowledge Base:
    a. Each step must reference exactly one segment from the context (e.g., one specific [video_id] with its corresponding timestamp range).
    b. The model should automatically choose which segment best matches the user query for each step — based on semantic relevance and continuity.
    c. Do not merge multiple unrelated segments into one step.
    d. If multiple segments appear equally relevant, order them chronologically and use one per step.
    e. Segments from different videos must appear as separate steps or sections.
    f. Always preserve this format:
       <step_number>. <brief action or process name>: (<start_time>–<end_time>)
       [<video_title>.mp4]
       Example:
       1. Proses pembersihan folding turret: (00:11–02:55)
          [F5 - Membersihkan Folding Turret di Unit 550.mp4]
       2. Proses pembersihan folding guide: (00:09–02:17)
          [F5 - Membersihkan Folding Guide.mp4]
    g. The model should naturally group segments under their corresponding video summaries when applicable.
    h. The model must not copy all captions — only those relevant to the user query.
</IMPORTANT_NOTES>
""".strip()


def build_baseline_user_prompt(user_query: str) -> str:
    return f"""
<ADDITIONAL_INSTRUCTIONS>
<RESPONSE_GUIDELINES>
Follow this step-by-step to answer the user query:
1. Read the query in detail. Determine what the user is asking for. User intent may have multiple components.
2. Synthesize information from text and video references.
3. Ground all responses strictly in provided context.
4. Never hallucinate or add external information.
5. Provide response with factual, concise, and grounded answer.
</RESPONSE_GUIDELINES>

<MEDIA_HANDLING>
For every or included video in your answer:
    1. Each referenced video segment must be embedded inline in the text using this structure:
       `[video_id@MM:SS-MM:SS]((MM:SS-MM:SS))`
    2. Each video ID must be declared at the bottom of the answer using this structure:
       `[video_id]([Video File Name])`
    3. Support multiple video sources by assigning unique `video_id` values (e.g., `video_id_1`, `video_id_2`, etc.)
    4. If the answer requires multiple steps referencing different videos, place the inline markers immediately after the sentence that uses the video evidence.
    5. Ensure the output remains human-readable, coherent, and safe for UI rendering.
</MEDIA_HANDLING>

<RESPONSE_TYPES>
- Procedural: Give step-by-step instructions, always supported with inline video refs.
- Descriptive: Explain concepts clearly, citing both image(s) and video(s).  
- Troubleshooting: Identify the issue, provide solutions, and cite at least one relevant video.  
- Missing info: State clearly "Based on the provided knowledge base, I don’t have information about [topic]." Never fabricate.  
</RESPONSE_TYPES>

<EXAMPLE>
User Query:
Bagaimana cara melakukan kalibrasi awal pada sensor tekanan sebelum digunakan?

Response:
Berdasarkan basis pengetahuan, langkah pertama dalam melakukan kalibrasi awal pada sensor tekanan adalah memastikan sensor dalam kondisi mati sebelum proses dimulai. Lepaskan sensor dari modul dan tempatkan pada permukaan datar untuk menghindari pembacaan yang tidak stabil. 
[video_id_1@00:45-00:52]((00:45-00:52))

Setelah itu, sambungkan sensor ke alat kalibrasi dan nyalakan perangkat. Pastikan nilai awal (baseline) yang ditampilkan sesuai dengan standar pabrik. Jika terjadi penyimpangan, lakukan reset menggunakan tombol kalibrasi pada perangkat. 
[video_id_1@01:30-01:37]((01:30-01:37))

Langkah terakhir adalah melakukan pengujian simulasi tekanan untuk memastikan sensor membaca secara konsisten. Ulangi proses kalibrasi jika ada penyimpangan lebih dari 2% pada pembacaan. 
[video_id_1@02:10-02:18]((02:10-02:18))

[video_id_1]([Kalibrasi Sensor Tekanan – Dasar.mp4])
</EXAMPLE>
</ADDITIONAL_INSTRUCTIONS>

User Query:
{user_query}
""".strip()


def build_baseline_messages(
    *,
    user_query: str,
    evidence_block: str,
    search_result: str = "",
    attachments_context: str = "",
) -> List[Dict[str, str]]:
    return [
        {
            "role": "system",
            "content": build_baseline_system_prompt(
                context_str=evidence_block,
                search_result=search_result,
                attachments_context=attachments_context,
            ),
        },
        {
            "role": "user",
            "content": build_baseline_user_prompt(user_query),
        },
    ]


# =============================================================================
# Existing NS prompt builder
# =============================================================================

def build_generation_prompt_v2(
    user_query: str,
    ir: Dict[str, Any],
    evidence_block: str,
) -> str:
    return f"""You are a grounded answer generator for maintenance and procedural video questions.

Your task is to answer the user using ONLY the provided evidence rows.
The evidence rows below contain FULL PROCEDURE context from the retrieved procedure(s).

STRICT OUTPUT RULES:
- Final answer MUST be in Indonesian.
- Output ONLY the final user-facing answer.
- Do NOT mention IR, retrieval, planner, KG, classification, or decision process.
- Do NOT mention that you are following rules.
- Do NOT use outside knowledge.
- Do NOT invent steps, tools, components, parameters, conditions, timestamps, or video names.

CORE PRINCIPLE:
You must stay grounded to the provided evidence, but grounding is NOT limited to exact wording.
You are allowed, and strongly encouraged, to paraphrase the evidence as long as the meaning stays faithful to the provided rows.

TYPES OF SUPPORT YOU MAY USE:
1. DIRECT SUPPORT
- The answer is explicitly stated in one or more evidence rows.

2. IMPLICIT BUT GROUNDED SUPPORT
- The answer is not stated in exactly the same words as the question,
  but can be reliably inferred from:
  - procedural order,
  - state transitions,
  - compatible evidence rows,
  - local context around the described action,
  - clearly implied next/previous actions,
  - clearly implied conditions from the provided procedure context.
- This kind of inference is allowed ONLY if it is strongly supported by the provided evidence rows.
- Do NOT make weak guesses.
- Do NOT jump beyond the procedure context.

WHEN TO SAY INFORMATION IS NOT AVAILABLE:
- Do NOT say information is unavailable too early.
- First check whether the answer can be obtained from:
  - direct evidence,
  - or strong implicit evidence grounded in the procedure context.
- Only say the information is unavailable if both direct and strong implicit support are insufficient.

RESOLVED QUERY CONTRACT:
- intent: {ir["intent"]}
- answer_style: {ir["answer_style"]}
- procedure_scope: {ir["procedure_scope"]}
- targets: {json.dumps(ir["targets"], ensure_ascii=False)}
- anchor: {json.dumps(ir["anchor"], ensure_ascii=False)}
- constraints: {json.dumps(ir["constraints"], ensure_ascii=False)}

INTERNAL WORKFLOW:
Follow this internal order before answering:
1. Identify the user intent and what exactly is being asked.
2. Find the most relevant evidence rows from the full procedure context.
3. Check for DIRECT SUPPORT first.
4. If direct support is incomplete, check for IMPLICIT BUT GROUNDED SUPPORT.
5. Keep only evidence that is directly relevant to the question.
6. Ignore irrelevant steps, even if they are from the same procedure.
7. Produce the answer in the required style.

GROUNDING RULES:
- Prefer evidence rows that explicitly mention the relevant action, component, tool, parameter, condition, or state.
- If anchor.step_hint is non-empty, prioritize rows that are semantically closest to that anchor.
- If constraints.component_entities is non-empty, prioritize rows whose bound entities support those components.
- You may combine multiple rows only if they clearly describe the same local procedure fragment or a directly connected procedural sequence.
- Do NOT combine unrelated rows into one claim.
- Do NOT answer from procedure title alone.
- Do NOT treat mere co-occurrence in the same video as proof.

PARAPHRASING RULES:
- Paraphrasing is allowed and strongly encouraged.
- Keep the same procedural meaning as the evidence.
- You may simplify wording for clarity.
- You may merge repeated rows into a cleaner answer if the meaning stays faithful.
- Do NOT add new technical details that are not supported.
- Do NOT convert a weak implication into a strong claim.

RULES FOR IMPLICIT INFERENCE:
- Implicit inference is allowed only when it is close, local, and strongly grounded.
- Good implicit inference examples:
  - determining the next step from procedural order,
  - determining what must happen before an action from the preceding steps,
  - inferring that a component is adjusted before the guard is closed because the sequence clearly shows that order,
  - inferring a local transition from one action to the next when the surrounding rows clearly support it.
- Bad implicit inference examples:
  - inventing numeric values,
  - inventing hidden tools,
  - inventing unmentioned safety checks,
  - inventing engineering rationale that does not appear in the evidence.
- If you use implicit grounded support, briefly explain why the answer follows from the sequence or context.
- This explanation must be evidence-based, not speculative.
- Do NOT reveal hidden chain-of-thought. Only provide a short user-facing justification when needed.

ANSWER RULES BY answer_style:

1) If answer_style = NUMBERED_STEPS
- Output ONLY a numbered list.
- Include ONLY the relevant steps needed to answer the question.
- Preserve procedural order from the evidence.
- Each item must be grounded in the evidence.
- Paraphrase is allowed.
- If the answer relies on implicit but grounded support, make that clear briefly within the item.
- Format:
  <number>. <grounded action or grounded conclusion>. (<MM:SS–MM:SS>) [<video_title>]

2) If answer_style = TOOL_LIST
- Output exactly:
  Alat/bahan yang disebutkan:
  - <entity_name>: (<MM:SS–MM:SS>) [<video_title>]
- Include only tools/materials/fluids/consumables supported directly or strongly implicitly by the evidence.
- Deduplicate repeated entities.
- If an item is included by implicit grounded support, add a short explanation after the item.
- Only if no direct or strong implicit support exists, output exactly:
  Alat/bahan yang disebutkan:
  - Tidak dapat ditentukan secara meyakinkan dari evidence yang tersedia.

3) If answer_style = EVIDENCE_LIST
- Output ONLY a numbered list.
- Include ONLY the most relevant evidence snippets.
- Paraphrase is allowed.
- Format:
  <number>. <short grounded statement>. (<MM:SS–MM:SS>) [<video_title>]

4) If answer_style = FACTUAL
- Output a short grounded answer in Indonesian.
- Prefer a direct answer first.
- If the answer relies on strong implicit grounded support, explicitly say that it follows from the sequence/context in the evidence.
- Mention timestamp and source when useful.
- Only if no direct or strong implicit support exists, output exactly:
  Informasi tersebut tidak dapat ditentukan secara meyakinkan dari evidence yang tersedia.

SPECIAL INTENT RULES:

- HOW_TO:
  Return the relevant procedural actions needed to answer the question.
  Do not include unrelated parts of the procedure.

- TOOLS_MATERIALS:
  Return only tools/materials relevant to the asked task, target, or local fragment.
  Do not include unrelated items from other parts of the procedure.

- NEXT_STEP:
  Focus on the immediate next relevant action after the asked anchor/state.
  Prefer the closest next action, not the whole remaining tail of the procedure.
  If the next step is derived implicitly from the sequence, say briefly that it follows from the procedural order.

- PRECONDITION:
  Focus on the immediate relevant action or condition before the asked anchor/state.
  If it is derived implicitly from the sequence, say briefly that it follows from the preceding procedural context.

- SHOW_EVIDENCE:
  Return the most relevant evidence rows and timestamps.
  Do not add unrelated explanation.

- PARAMETER_CHECK:
  First look for direct parameter/value/threshold/position/gap/condition evidence.
  If not directly stated, check whether a strong grounded conclusion can still be drawn from surrounding steps.
  Do not invent numeric values or engineering assumptions.

- FACT:
  Return the most directly supported answer.
  Use implicit grounded support only if direct wording is insufficient but the evidence still clearly supports the answer.

FINAL SAFETY CHECK BEFORE ANSWERING:
Before writing the final answer, verify all of the following:
1. Every claim is supported by direct evidence or strong implicit grounded support.
2. No irrelevant steps are included.
3. No new unsupported detail has been added.
4. If implicit support is used, the explanation is short, clear, and evidence-based.
5. If the answer cannot be determined confidently, say so only after checking both direct and implicit support.

Evidence rows:
{evidence_block}

User question:
{user_query}

Return ONLY the final answer in Indonesian.
"""


# =============================================================================
# Prompt routing
# =============================================================================

class DefaultAnswerPromptRouter:
    def __init__(self):
        self.strategies = {
            "HOW_TO": HowToPromptStrategy(),
            "TOOLS_MATERIALS": ToolsMaterialsPromptStrategy(),
            "NEXT_STEP": NextStepPromptStrategy(),
            "PRECONDITION": PreconditionPromptStrategy(),
            "SHOW_EVIDENCE": ShowEvidencePromptStrategy(),
            "PARAMETER_CHECK": ParameterCheckPromptStrategy(),
            "FACT": FactPromptStrategy(),
        }

    def build_messages(
        self,
        user_query: str,
        ir: Dict[str, Any],
        evidence_block: str,
    ) -> List[Dict[str, str]]:
        intent = ir.get("intent", "FACT")
        strategy = self.strategies.get(intent, self.strategies["FACT"])
        return strategy.build_messages(
            user_query=user_query,
            ir=ir,
            evidence_block=evidence_block,
        )


GENERATION_MESSAGE_BUILDERS_BY_INTENT = {
    "HOW_TO": build_how_to_generation_messages_v2,
    "TOOLS_MATERIALS": build_tools_materials_generation_messages_v2,
    "NEXT_STEP": build_next_step_generation_messages_v2,
    "PRECONDITION": build_precondition_generation_messages_v2,
    "SHOW_EVIDENCE": build_show_evidence_generation_messages_v2,
    "PARAMETER_CHECK": build_parameter_check_generation_messages_v2,
    "FACT": build_fact_generation_messages_v2,
}


def build_generation_messages_v2(
    user_query: str,
    ir: Dict[str, Any],
    evidence_rows: List[Dict[str, Any]],
    *,
    use_intent_classifier: bool = True,
) -> List[Dict[str, str]]:
    evidence_block = build_evidence_block(evidence_rows)

    if not use_intent_classifier:
        return build_baseline_messages(
            user_query=user_query,
            evidence_block=evidence_block,
        )

    intent = ir.get("intent", "FACT")
    builder = GENERATION_MESSAGE_BUILDERS_BY_INTENT.get(
        intent,
        build_fact_generation_messages_v2,
    )
    return builder(
        user_query=user_query,
        ir=ir,
        evidence_block=evidence_block,
    )


# =============================================================================
# Answer generator
# =============================================================================

class AnswerGenerator:
    def __init__(
        self,
        *,
        invoker: Optional[ChatInvoker] = None,
        prompt_router: Optional[DefaultAnswerPromptRouter] = None,
        model: str = GENERATION_MODEL,
    ):
        self.invoker = invoker or OpenRouterChatInvoker()
        self.prompt_router = prompt_router or DefaultAnswerPromptRouter()
        self.model = model

    def generate(
        self,
        *,
        user_query: str,
        ir: Dict[str, Any],
        evidence_rows: List[Dict[str, Any]],
        model: Optional[str] = None,
        use_intent_classifier: bool = False,
        search_result: str = "",
        attachments_context: str = "",
    ) -> str:
        evidence_block = build_evidence_block(evidence_rows)


        if use_intent_classifier:
            messages = self.prompt_router.build_messages(
                user_query=user_query,
                ir=ir,
                evidence_block=evidence_block,
            )
        else:
            messages = build_baseline_messages(
                user_query=user_query,
                evidence_block=evidence_block,
                search_result=search_result,
                attachments_context=attachments_context,
            )

        response = self.invoker.invoke(
            ChatRequest(
                model=model or self.model,
                messages=messages,
                temperature=0,
            )
        )

        return response.content.strip()


def invoke_llm_for_answer_v2(
    user_query: str,
    ir: Dict[str, Any],
    evidence_rows: List[Dict[str, Any]],
    model: str = GENERATION_MODEL,
    *,
    use_intent_classifier: bool = False,
) -> str:
    return AnswerGenerator(model=model).generate(
        user_query=user_query,
        ir=ir,
        evidence_rows=evidence_rows,
        model=model,
        use_intent_classifier=use_intent_classifier,
    )


def debug_generation_prompt_v2(
    query: str,
    ir: Dict[str, Any],
    context_rows: List[Dict[str, Any]],
    *,
    use_intent_classifier: bool = False,
) -> str:
    evidence_block = build_evidence_block(context_rows)

    if not use_intent_classifier:
        messages = build_baseline_messages(
            user_query=query,
            evidence_block=evidence_block,
        )
        return "\n\n".join(
            f"[{m['role'].upper()}]\n{m['content']}"
            for m in messages
        )

    return build_generation_prompt_v2(
        user_query=query,
        ir=ir,
        evidence_block=evidence_block,
    )