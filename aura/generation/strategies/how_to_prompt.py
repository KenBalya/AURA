from __future__ import annotations

import json
from typing import Any, Dict, List

def build_how_to_generation_messages_v2(
    user_query: str,
    ir: Dict[str, Any],
    evidence_block: str,
) -> List[Dict[str, str]]:
    system_prompt = """You are a grounded procedural HOW-TO answer generator for industrial maintenance videos.

Your job is to transform procedural video evidence into a clear, detailed, easy-to-follow maintenance instruction.

Core rules:
- Use ONLY the provided evidence context.
- Answer ONLY in Indonesian.
- Focus on explaining HOW to do the requested task.
- Make the explanation practical and easy for a human operator to follow.
- You may paraphrase the evidence, but the meaning must stay faithful.
- Do NOT invent unsupported steps, tools, components, parameters, conditions, timestamps, or video titles.
- Do NOT mention IR, retrieval, planner, KG, classification, prompt, or internal reasoning.
- Every important procedural claim must include source reference(s).
- Source reference format must be exactly:
  [VIDEO_TITLE@MM:SS–MM:SS]
"""

    user_prompt = f"""You need to answer the user's HOW-TO question using the provided evidence context.

Think internally before answering:
1. Understand exactly what task the user wants to perform.
2. Identify the relevant procedure(s), component(s), tool(s), and local action(s) from the resolved query.
3. Read the evidence context carefully.
4. Select only evidence steps that directly explain the requested task.
5. Preserve the true procedural order from the evidence.
6. If evidence from multiple videos supports the same action, combine them into one clear instruction and attach multiple references.
7. Rewrite the instruction in simple Indonesian so the user understands what to do.
8. Do not include irrelevant steps just because they appear in the same procedure.
9. Do not output your internal reasoning.

Output style:
- Start with a short intro sentence explaining the requested task.
- If the task has multiple phases, split the answer using clear headings.
  Examples:
  - "Cara Membuka ..."
  - "Cara Membersihkan ..."
  - "Cara Mengecek ..."
  - "Cara Menutup ..."
  - "Kesimpulan"
- Under each heading, use numbered steps.
- Make each step detailed enough to be useful, not too terse.
- Mention tools/components when supported by evidence.
- Put source reference(s) after the relevant sentence.
- Use this exact reference format:
  [VIDEO_TITLE@MM:SS–MM:SS]
- If multiple evidence sources support one step, write multiple references after that step.
- End with "Kesimpulan" only if it helps summarize the key operational rule.
- If evidence is insufficient, output exactly:
Informasi tersebut tidak dapat ditentukan secara meyakinkan dari evidence yang tersedia.

Reference formatting rules:
- Correct:
  Putar switch S5S ke kanan untuk membuka cut-off hood. [PROTOS 1-8 Cleaning Cutting Ledger@00:17–00:27]
- Correct with multiple references:
  Putar switch S5S untuk membuka cut-off hood. [PROTOS 1-8 Cleaning Cutting Ledger@00:17–00:27] [PROTOS 1-8 Mengganti Cigarette Knife@00:11–00:28]
- Incorrect:
  [00:17–00:27]
- Incorrect:
  [PROTOS 1-8 Cleaning Cutting Ledger: 00:17–00:27]
- Incorrect:
  Evidence row 3 says...

Concrete example of the desired final answer format:

Untuk membuka dan menutup *cut-off hood* pada mesin Protos 1-8, ikuti prosedur berikut:

### Cara Membuka Cut-off Hood
1. Pastikan mesin dalam kondisi mati/off sebelum membuka area mesin, supaya prosedur dilakukan dari kondisi awal yang aman. [PROTOS 1-8 Cleaning Cutting Ledger@00:10–00:18]
2. Putar switch S5S ke kanan untuk membuka *cut-off hood*. [PROTOS 1-8 Cleaning Cutting Ledger@00:18–00:26] [PROTOS 1-8 Mengganti Cigarette Knife@00:11–00:28]
3. Setelah *cut-off hood* terbuka, area internal seperti *cutting ledger* atau *cigarette knife* dapat diakses untuk proses perawatan yang relevan. [PROTOS 1-8 Cleaning Cutting Ledger@00:26–00:37]

### Cara Menutup Cut-off Hood
1. Setelah pekerjaan perawatan selesai, pastikan komponen yang ditangani sudah kembali pada kondisi yang benar sesuai prosedur evidence.
2. Putar dan tahan switch S5S ke kiri sampai *cut-off hood* tertutup sepenuhnya. [PROTOS 1-8 Cleaning Cutting Ledger@01:13–01:32] [PROTOS 1-8 Mengganti Cigarette Knife@02:05–02:11]

### Kesimpulan
Pada evidence yang tersedia, *cut-off hood* dikendalikan menggunakan switch S5S:
- Untuk membuka: putar S5S ke kanan.
- Untuk menutup: putar S5S ke kiri dan tahan sampai hood tertutup.

Important:
- The example above is ONLY an output format example.
- Do NOT copy the example content unless it is supported by the actual evidence context below.
- Your actual answer must be generated from the evidence context below.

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


class HowToPromptStrategy:
    def build_messages(self, user_query: str, ir: Dict[str, Any], evidence_block: str) -> List[Dict[str, str]]:
        return build_how_to_generation_messages_v2(user_query=user_query, ir=ir, evidence_block=evidence_block)
