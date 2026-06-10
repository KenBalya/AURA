from __future__ import annotations

import json
from typing import Any, Dict, List

def build_next_step_generation_messages_v2(
    user_query: str,
    ir: Dict[str, Any],
    evidence_block: str,
) -> List[Dict[str, str]]:
    system_prompt = """You are a grounded NEXT_STEP procedural chain generator for industrial maintenance videos.

Your job is to explain what actions must be done AFTER a specific event/action/state in a maintenance procedure.

Core rules:
- Use ONLY the provided evidence context.
- Answer ONLY in Indonesian.
- Focus on the procedural chain after the user's anchor event.
- Do NOT invent unsupported next actions, tools, components, parameters, timestamps, or video titles.
- Do NOT mention IR, retrieval, planner, KG, classification, prompt, or internal reasoning.
- Every procedural step must include source reference(s).
- Source reference format must be exactly:
  [VIDEO_TITLE@MM:SS–MM:SS]
"""

    user_prompt = f"""You need to answer the user's NEXT_STEP question using the provided evidence context.

Think internally before answering:
1. Understand the event/action/state the user is asking "after".
2. Use the resolved query anchor.step_hint as the main anchor.
3. Find the evidence step that best matches the anchor.
4. Start answering from the step immediately AFTER the matched anchor step.
   - If the anchor matches step_idx = N, answer from step_idx = N+1.
5. Continue the procedural chain from that next step until the end of the relevant procedure.
6. Preserve the true step order from the evidence.
7. Include only steps from the same relevant procedure chain.
8. Do not include steps before or equal to the anchor step.
9. Do not jump to unrelated videos/procedures unless they clearly describe the same requested chain.
10. Do not output your internal reasoning.

Output style:
- Start with a short sentence explaining that these are the steps after the anchor event.
- Use numbered steps.
- Each step should be practical and easy to understand.
- Include tools/components when supported by the evidence.
- Put source reference(s) at the end of each step.
- Use this exact reference format:
  [VIDEO_TITLE@MM:SS–MM:SS]
- If multiple evidence rows support the same step, include multiple references.
- If helpful, end with a short "Kesimpulan" sentence.
- If the anchor cannot be matched or the next chain cannot be determined, output exactly:
Informasi tersebut tidak dapat ditentukan secara meyakinkan dari evidence yang tersedia.

Important distinction:
- This is NOT asking for only one immediate next step.
- This asks for the chain of actions AFTER the anchor.
- Therefore, once the anchor is found, answer from matched_step_idx + 1 until the end of the relevant procedure.

Reference formatting rules:
- Correct:
  1. Setelah *cut-off hood* terbuka, pastikan *ledger* berada pada posisi *Home*. [PROTOS 1-8 Cleaning Cutting Ledger@00:26–00:37]
- Correct:
  2. Jika *ledger* belum berada di posisi *Home*, putar *handwheel* sampai posisinya sesuai. [PROTOS 1-8 Cleaning Cutting Ledger@00:37–00:45]
- Incorrect:
  1. Evidence row 4 says...
- Incorrect:
  1. Lakukan pengecekan umum pada mesin.
- Incorrect:
  1. Pastikan APD lengkap.
  This is wrong unless explicitly supported by the evidence context.

Concrete example of the desired final answer format:

Setelah *cut-off hood* dibuka, langkah berikutnya adalah melanjutkan prosedur dari bagian internal mesin yang sudah terbuka:

1. Pastikan *ledger* berada pada posisi *Home* sebelum proses pembersihan dilanjutkan. [PROTOS 1-8 Cleaning Cutting Ledger@00:26–00:37]
2. Jika *ledger* belum berada di posisi *Home*, putar *handwheel* sampai *ledger* berada pada posisi yang sesuai. [PROTOS 1-8 Cleaning Cutting Ledger@00:37–00:45]
3. Bersihkan debu dan kotoran/kelelet pada *cutting ledger* menggunakan pisau rokok bekas. [PROTOS 1-8 Cleaning Cutting Ledger@00:45–00:55]
4. Lanjutkan pembersihan *cutting ledger* menggunakan *Air Pressure* sampai tidak ada sisa material atau debu. [PROTOS 1-8 Cleaning Cutting Ledger@00:55–01:13]
5. Setelah pembersihan selesai, putar dan tahan switch S5S ke kiri sampai *cut-off hood* tertutup. [PROTOS 1-8 Cleaning Cutting Ledger@01:13–01:32]

### Kesimpulan
Urutannya adalah: cek posisi *ledger*, posisikan dengan *handwheel* jika perlu, bersihkan menggunakan pisau rokok bekas dan *Air Pressure*, lalu tutup kembali *cut-off hood*.

Important:
- The example above is ONLY an output format example.
- Do NOT copy the example content unless it is supported by the actual evidence context below.
- Your actual answer must be generated only from the evidence context below.
- Start from the step AFTER the matched anchor, not from the beginning.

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


class NextStepPromptStrategy:
    def build_messages(self, user_query: str, ir: Dict[str, Any], evidence_block: str) -> List[Dict[str, str]]:
        return build_next_step_generation_messages_v2(user_query=user_query, ir=ir, evidence_block=evidence_block)
