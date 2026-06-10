from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import faiss
import numpy as np
from dotenv import load_dotenv
from openai import AsyncOpenAI


# =============================================================================
# Hardcoded config
# =============================================================================

load_dotenv()

# Kalau file ini ditaruh di root project, biarin parent.
# Kalau ditaruh di folder benchmarks/scripts, ganti sesuai struktur lu.
PROJECT_ROOT = Path(__file__).resolve().parent

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
if not OPENROUTER_API_KEY:
    raise ValueError("OPENROUTER_API_KEY is not set.")

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

EMBEDDING_MODEL = "qwen/qwen3-embedding-4b"
GENERATION_MODEL = "qwen/qwen3.5-9b"

FAISS_INDEX_PATH = PROJECT_ROOT / "dense_index_qwen3_embedding_4b" / "faiss.index"
METADATA_PATH = PROJECT_ROOT / "dense_index_qwen3_embedding_4b" / "metadata.json"

TOP_K = 5
CONTEXTS = ["summary", "caption", "asr"]

SEARCH_RESULT = ""
ATTACHMENTS_CONTEXT = ""

client = AsyncOpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url=OPENROUTER_BASE_URL,
    timeout=120.0,
    max_retries=3,
)


# =============================================================================
# Load FAISS + metadata
# =============================================================================

video_index = faiss.read_index(str(FAISS_INDEX_PATH))

with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata: List[Dict[str, Any]] = json.load(f)

summary_by_video: Dict[str, str] = {}

for data in metadata:
    video_id = data.get("video_id")
    summary = data.get("video_summary") or data.get("summary")

    if video_id and summary and video_id not in summary_by_video:
        summary_by_video[video_id] = summary


# =============================================================================
# Embedding
# =============================================================================

async def embed_query(query: str, model: str = EMBEDDING_MODEL) -> np.ndarray:
    response = await client.embeddings.create(
        model=model,
        input=[query],
    )

    query_vec = np.array(
        [response.data[0].embedding],
        dtype=np.float32,
    )

    return query_vec


# =============================================================================
# Retrieval - exactly follows requested structure
# =============================================================================

def retrieve_segments(query_vec, k=5):
    faiss.normalize_L2(query_vec)
    D, I = video_index.search(query_vec, k)

    results = []
    for score, idx in zip(D[0], I[0]):
        if idx == -1:
            continue

        meta = metadata[idx]
        results.append({
            "score": float(score),
            "video_id": meta["video_id"],
            "segment_name": meta["segment_name"],
            "caption": meta["caption"],
            "time_range": f"{meta['start_sec']}–{meta['end_sec']}s"
        })
    return results


# =============================================================================
# Context builder
# =============================================================================

def format_time(seconds):
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def build_context(results, contexts=None):
    """
    mode:
        - "caption": pakai seg['caption']
        - "asr": pakai seg['speech_content']
        - "summary": pakai summary_by_video[video_id]
    """

    if contexts is None:
        contexts = []

    retrieved_video_ids = list({r["video_id"] for r in results})
    context_blocks = []

    for video_id in retrieved_video_ids:
        summary = summary_by_video.get(video_id, "(No summary available)")

        full_segments = [m for m in metadata if m["video_id"] == video_id]
        full_segments = sorted(full_segments, key=lambda x: float(x["start_sec"]))

        block_lines = []
        block_lines.append(f"Video: {video_id}")
        if "summary" in contexts:
            block_lines.append(f"Summary: {summary}")
        block_lines.append("")

        for seg in full_segments:
            caption_text = seg["caption"]
            speech_text = seg["speech_content"]
            start = format_time(seg["start_sec"])
            end = format_time(seg["end_sec"])
            block_lines.append(f"[{start}–{end}]")
            if "caption" in contexts:
                block_lines.append(f"Caption : {caption_text}")
            if "asr" in contexts:
                block_lines.append(f"Speech Content: {speech_text}")

        context_blocks.append("\n".join(block_lines))

    full_context = "\n\n---\n\n".join(context_blocks)
    return full_context


# =============================================================================
# Prompt
# =============================================================================

def build_system_prompt(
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


def build_user_prompt(user_query: str) -> str:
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


# =============================================================================
# Generation
# =============================================================================

async def generate_answer(
    user_query: str,
    context_str: str,
    search_result: str = "",
    attachments_context: str = "",
    generation_model: str = "",
) -> str:
    system_prompt = build_system_prompt(
        context_str=context_str,
        search_result=search_result,
        attachments_context=attachments_context,
    )
    user_prompt = build_user_prompt(user_query)

    response = await client.chat.completions.create(
        model=generation_model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    content = response.choices[0].message.content
    if not content:
        raise ValueError("Generation model returned empty response.")

    return content


# =============================================================================
# End-to-end pipeline
# =============================================================================

async def run_online_query(query: str, generation_model: str, top_k: int, embedding_model: str = EMBEDDING_MODEL) -> Dict[str, Any]:
    query_vec = await embed_query(query, model=embedding_model)

    results = retrieve_segments(
        query_vec=query_vec,
        k=top_k,
    )

    context_str = build_context(
        results=results,
        contexts=CONTEXTS,
    )

    answer = await generate_answer(
        user_query=query,
        context_str=context_str,
        search_result=SEARCH_RESULT,
        attachments_context=ATTACHMENTS_CONTEXT,
        generation_model=generation_model,
    )

    return {
        "query": query,
        "retrieved_results": results,
        "context_str": context_str,
        "answer": answer,
    }


# =============================================================================
# CLI loop
# =============================================================================

async def main() -> None:
    print("=" * 80)
    print("Dense Video RAG Online Query")
    print("=" * 80)
    print(f"Embedding model : {EMBEDDING_MODEL}")
    print(f"Generation model: {GENERATION_MODEL}")
    print(f"FAISS index     : {FAISS_INDEX_PATH}")
    print(f"Metadata        : {METADATA_PATH}")
    print(f"Top-K           : {TOP_K}")
    print("=" * 80)

    while True:
        query = input("\nUser query: ").strip()

        if query.lower() in {"exit", "quit", "q"}:
            print("Bye.")
            break

        if not query:
            continue

        try:
            result = await run_online_query(query, generation_model=GENERATION_MODEL, top_k=TOP_K)

            print("\n" + "=" * 80)
            print("Retrieved Segments")
            print("=" * 80)
            for i, item in enumerate(result["retrieved_results"], start=1):
                print(
                    f"{i}. score={item['score']:.4f} | "
                    f"video={item['video_id']} | "
                    f"segment={item['segment_name']} | "
                    f"time={item['time_range']}"
                )

            print("\n" + "=" * 80)
            print("Answer")
            print("=" * 80)
            print(result["answer"])

        except Exception as e:
            print(f"\nERROR: {type(e).__name__}: {e}")


if __name__ == "__main__":
    asyncio.run(main())
