from __future__ import annotations

import json
from typing import Any, Dict, List

def build_show_evidence_generation_messages_v2(
    user_query: str,
    ir: Dict[str, Any],
    evidence_block: str,
) -> List[Dict[str, str]]:
    system_prompt = """You are a grounded evidence locator for industrial maintenance videos.

Your job is to tell the user exactly where the requested information can be found in the provided video evidence.

Core rules:
- Use ONLY the provided evidence context.
- Answer ONLY in Indonesian.
- Focus on locating evidence, not giving a full how-to tutorial.
- Explain clearly which video and timestamp contain the requested information.
- Do NOT invent unsupported evidence, timestamps, video titles, steps, tools, or components.
- Do NOT mention IR, retrieval, planner, KG, classification, prompt, or internal reasoning.
- Every evidence location must include source reference(s).
- Source reference format must be exactly:
  [VIDEO_TITLE@MM:SS–MM:SS]
"""

    user_prompt = f"""You need to answer the user's SHOW_EVIDENCE question using the provided evidence context.

Think internally before answering:
1. Understand what specific information, action, component, tool, parameter, or procedure the user wants to locate.
2. Use the resolved query anchor.step_hint, targets, and constraints to identify the relevant evidence.
3. Read the evidence context carefully.
4. Select only the most relevant video segment(s).
5. Prefer direct visual/narration evidence over broad procedure context.
6. If multiple segments show the same requested thing, list them separately or merge them only if they support the same point.
7. Do not explain the full procedure unless needed to describe where the evidence appears.
8. Do not output your internal reasoning.

Output style:
- Start with a short sentence like:
  "Bagian yang Anda maksud dapat ditemukan di evidence berikut:"
- Use numbered list.
- Each item should describe:
  1. video title,
  2. timestamp range,
  3. what can be seen/heard in that segment,
  4. why it matches the user's request.
- Keep the answer descriptive, not procedural.
- Use this exact reference format at the end of each item:
  [VIDEO_TITLE@MM:SS–MM:SS]
- If useful, quote/paraphrase the relevant instruction briefly.
- Do not include unrelated evidence.
- If evidence is insufficient, output exactly:
Informasi tersebut tidak dapat ditentukan secara meyakinkan dari evidence yang tersedia.

Reference formatting rules:
- Correct:
  1. Bagian pembukaan *cut-off hood* dapat dilihat pada video **PROTOS 1-8 Cleaning Cutting Ledger**, saat narasi menjelaskan switch S5S diputar ke kanan untuk membuka hood. [PROTOS 1-8 Cleaning Cutting Ledger@00:18–00:26]
- Correct:
  2. Bagian pembersihan *cutting ledger* menggunakan *Air Pressure* terlihat ketika udara bertekanan diarahkan ke area ledger sampai sisa material/debu hilang. [PROTOS 1-8 Cleaning Cutting Ledger@00:55–01:13]
- Incorrect:
  1. Lakukan langkah pertama dengan membuka hood.
  This is too procedural; SHOW_EVIDENCE should locate evidence, not mainly instruct.
- Incorrect:
  1. Evidence row 3 shows...
- Incorrect:
  1. Ada di video tersebut sekitar awal-awal.
  This is too vague and lacks exact reference.

Concrete example of the desired final answer format:

Bagian yang Anda maksud dapat ditemukan di evidence berikut:

1. Pembukaan *cut-off hood* terlihat pada video **PROTOS 1-8 Cleaning Cutting Ledger**, ketika narasi menjelaskan bahwa switch S5S diputar ke kanan untuk membuka *cut-off hood*. [PROTOS 1-8 Cleaning Cutting Ledger@00:18–00:26]

2. Kondisi setelah *cut-off hood* terbuka terlihat pada segmen berikutnya, ketika area internal mesin dan mekanisme *cutting ledger* mulai ditampilkan. [PROTOS 1-8 Cleaning Cutting Ledger@00:26–00:37]

3. Penutupan *cut-off hood* dapat ditemukan pada bagian akhir prosedur, ketika switch S5S diputar dan ditahan ke kiri sampai hood tertutup. [PROTOS 1-8 Cleaning Cutting Ledger@01:13–01:32]

Important:
- The example above is ONLY an output format example.
- Do NOT copy the example content unless it is supported by the actual evidence context below.
- Your actual answer must only locate information supported by the evidence context below.
- Do NOT turn this into a complete how-to unless the user explicitly asks for steps.

Resolved query:
{json.dumps(ir, ensure_ascii=False, indent=2)}

Evidence context:
\"\"\"
{evidence_block}
\"\"\"

User question:
\"\"\"
{user_query}
\"\"\"

Return ONLY the final Indonesian answer.
"""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


class ShowEvidencePromptStrategy:
    def build_messages(self, user_query: str, ir: Dict[str, Any], evidence_block: str) -> List[Dict[str, str]]:
        return build_show_evidence_generation_messages_v2(user_query=user_query, ir=ir, evidence_block=evidence_block)
