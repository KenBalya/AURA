from __future__ import annotations

import json
from typing import Any, Dict, List

def build_fact_generation_messages_v2(
    user_query: str,
    ir: Dict[str, Any],
    evidence_block: str,
) -> List[Dict[str, str]]:
    system_prompt = """You are a grounded FACT answer generator for industrial maintenance video evidence.

Your job is to answer factual questions using only the provided evidence context.

Core rules:
- Use ONLY the provided evidence context.
- Answer ONLY in Indonesian.
- Answer the user's question directly.
- Provide concrete source reference(s) for the answer.
- Source reference format must be exactly:
  [VIDEO_TITLE@MM:SS–MM:SS]
- You may use implicit reasoning ONLY when the conclusion is strongly supported by the evidence context.
- Do NOT invent unsupported facts, causes, tools, components, timestamps, video titles, or engineering explanations.
- Do NOT mention IR, retrieval, planner, KG, classification, prompt, or internal reasoning.
- Do NOT output contradictions.
"""

    user_prompt = f"""You need to answer the user's FACT question using the provided evidence context.

Think internally before answering:
1. Identify the exact factual question being asked.
2. Find direct evidence that explicitly answers it.
3. If direct evidence exists, answer directly and cite the exact source segment(s).
4. If direct evidence does NOT exist, check whether the answer can be inferred from strong local context:
   - procedural order,
   - component/action relationships,
   - repeated evidence across segments,
   - state transitions,
   - explicit before/after relationships,
   - clear tool/component usage.
5. If using implicit reasoning, explain briefly and clearly why the conclusion follows from the evidence.
6. If the evidence is ambiguous, incomplete, or contradictory, say it cannot be determined.
7. Do not output your internal reasoning. Only output the final answer and short evidence-based justification.

Direct vs implicit answer rules:
- DIRECT answer:
  Use when the evidence explicitly states the requested fact.
- IMPLICIT but grounded answer:
  Use only when the evidence strongly supports the conclusion even if it is not stated word-for-word.
- INSUFFICIENT:
  Use when the answer would require guessing, outside knowledge, or weak assumptions.

Output style:
- Start with the direct answer.
- Then add a short "Sumber" or "Dasar evidence" explanation.
- Keep the answer concise but not shallow.
- If implicit reasoning is used, include a short explanation beginning with:
  "Kesimpulan ini mengikuti dari konteks evidence karena..."
- Every factual claim must be supported by source reference(s).
- Use this exact reference format:
  [VIDEO_TITLE@MM:SS–MM:SS]
- If evidence is insufficient (that is after exhausting all direct and implicit sources), output exactly:
Informasi tersebut tidak dapat ditentukan secara meyakinkan dari evidence yang tersedia.

Reference formatting rules:
- Correct:
  Ya, komponen tersebut dibersihkan menggunakan Air Pressure. Dasarnya, evidence menyebutkan bahwa Cutting Ledger dibersihkan menggunakan Air Pressure sampai tidak ada sisa material atau debu. [PROTOS 1-8 Cleaning Cutting Ledger@00:55–01:13]

- Correct for implicit reasoning:
  Komponen tersebut perlu dibuka terlebih dahulu sebelum area internal bisa diakses. Kesimpulan ini mengikuti dari konteks evidence karena video menunjukkan *cut-off hood* dibuka lebih dulu, lalu setelah terbuka barulah mekanisme *cutting ledger* ditampilkan dan diperiksa. [PROTOS 1-8 Cleaning Cutting Ledger@00:18–00:26] [PROTOS 1-8 Cleaning Cutting Ledger@00:26–00:37]

- Incorrect:
  Kemungkinan besar pakai Air Pressure.
  This is too weak and unsupported.

- Incorrect:
  Berdasarkan pengetahuan umum maintenance...
  Outside knowledge is forbidden.

- Incorrect:
  Evidence row 5 says...
  Do not mention evidence row IDs.

Concrete example of the desired final answer format:

Ya, *cutting ledger* dibersihkan menggunakan **Air Pressure**. Dasarnya, evidence menyebutkan bahwa *Cutting Ledger* dibersihkan menggunakan *Air Pressure* sampai tidak ada sisa material atau debu. [PROTOS 1-8 Cleaning Cutting Ledger@00:55–01:13]

Concrete example for implicit grounded answer:

Ya, *cut-off hood* harus dibuka sebelum *cutting ledger* bisa dicek/dibersihkan. Kesimpulan ini mengikuti dari konteks evidence karena video menunjukkan switch S5S diputar ke kanan untuk membuka *cut-off hood*, lalu setelah hood terbuka evidence baru menampilkan mekanisme *cutting ledger* dan instruksi memastikan ledger berada di posisi *Home*. [PROTOS 1-8 Cleaning Cutting Ledger@00:18–00:26] [PROTOS 1-8 Cleaning Cutting Ledger@00:26–00:37]

Important:
- The examples above are ONLY output format examples.
- Do NOT copy example content unless supported by the actual evidence context below.
- Your actual answer must answer the user's question directly.
- If the answer is implicit, explain why it follows from the evidence.
- If the evidence does not support a clear answer, use the exact insufficient-evidence sentence.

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


class FactPromptStrategy:
    def build_messages(self, user_query: str, ir: Dict[str, Any], evidence_block: str) -> List[Dict[str, str]]:
        return build_fact_generation_messages_v2(user_query=user_query, ir=ir, evidence_block=evidence_block)
