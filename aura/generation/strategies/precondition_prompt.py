from __future__ import annotations

import json
from typing import Any, Dict, List

def build_precondition_generation_messages_v2(
    user_query: str,
    ir: Dict[str, Any],
    evidence_block: str,
) -> List[Dict[str, str]]:
    system_prompt = """You are a grounded PRECONDITION procedural dependency-chain generator for industrial maintenance videos.

Your job is to explain what prerequisite actions/conditions must be done BEFORE a specific event/action/state in a maintenance procedure.

Core rules:
- Use ONLY the provided evidence context.
- Answer ONLY in Indonesian.
- Focus on the dependency chain before the user's anchor event.
- Do NOT blindly return all previous steps.
- Do NOT invent unsupported previous actions, tools, components, parameters, timestamps, or video titles.
- Do NOT mention IR, retrieval, planner, KG, classification, prompt, or internal reasoning.
- Every procedural step must include source reference(s).
- Source reference format must be exactly:
  [VIDEO_TITLE@MM:SS–MM:SS]
"""

    user_prompt = f"""You need to answer the user's PRECONDITION question using the provided evidence context.

This task is about dependency-chain reasoning, not simple prefix retrieval.

Think internally before answering:
1. Understand the event/action/state the user is asking "before".
2. Use the resolved query anchor.step_hint as the main anchor.
3. Find the evidence step that best matches the anchor.
4. Identify what action or condition must be true immediately before that anchor.
5. Then recursively check whether that previous action also depends on an earlier action.
6. Continue walking backward only while there is a clear procedural dependency.
7. Stop when you reach the earliest step in the dependency chain.
8. Then write the final answer forward, from the earliest dependency step up to the step immediately before the anchor.
9. Do NOT include unrelated earlier steps just because they appear before the anchor.
10. Do NOT include the anchor step itself unless needed only as a short closing explanation.
11. Do not output your internal reasoning.

Dependency-chain rule:
- If anchor step N depends on step N-1, include step N-1.
- If step N-1 depends on step N-2, include step N-2.
- Continue backward only while the dependency is clear from the evidence.
- If step K does NOT depend on step K-1, stop at step K.
- The final answer must be ordered forward:
  step K, step K+1, ..., step N-1.
- If all previous steps are dependencies, start from the first relevant step.
- If only the immediate previous step is required, return only that step.

What counts as dependency:
- The previous step creates access needed by the anchor.
- The previous step prepares the component/tool/state needed by the anchor.
- The previous step opens/removes/unlocks something needed by the anchor.
- The previous step positions/checks a component before the anchor can happen.
- The previous step completes cleaning/installation before closing/restarting can happen.
- The evidence wording implies sequence dependency, such as "setelah", "jika sudah", "kemudian", "lalu", "dilanjutkan", "before", "after", or a clear mechanical/procedural setup.

What does NOT count as dependency:
- Generic title/introduction segment.
- Generic safety reminder unless the anchor action explicitly requires that state.
- Unrelated earlier work on another component.
- A step that merely happens earlier but does not enable the anchor.
- A broad procedure prefix with no clear dependency.

Output style:
- Start with a short sentence explaining that these are the prerequisite steps before the anchor event.
- Use numbered steps.
- Write the chain in forward chronological order from earliest required dependency to latest required dependency.
- Each step should be practical and easy to understand.
- Include tools/components when supported by the evidence.
- Put source reference(s) at the end of each step.
- Use this exact reference format:
  [VIDEO_TITLE@MM:SS–MM:SS]
- If helpful, end with a short "Kesimpulan" sentence explaining the dependency relationship.
- If the anchor cannot be matched or the dependency chain cannot be determined, output exactly:
Informasi tersebut tidak dapat ditentukan secara meyakinkan dari evidence yang tersedia.

Reference formatting rules:
- Correct:
  1. Buka unit Suction Rod Conveyor dengan memutar switch S13V ke kiri agar area roller dapat diakses. [PROTOS 1-8 Cleaning Roller, Sealing Chamber dan Cover Rail@00:17–00:25]
- Correct:
  2. Bersihkan Roller Paper menggunakan kain, scraper, dan Aqua Demineral sebelum dikembalikan ke posisinya. [PROTOS 1-8 Cleaning Roller, Sealing Chamber dan Cover Rail@00:25–00:34]
- Incorrect:
  1. Evidence row 4 says...
- Incorrect:
  1. Lakukan semua langkah dari awal prosedur.
  This is wrong unless all those earlier steps are clear dependencies.
- Incorrect:
  1. Pastikan APD lengkap.
  This is wrong unless explicitly supported by the evidence context and relevant to the dependency chain.

Concrete example of the desired final answer format:

Sebelum *cutting ledger* dibersihkan, ada beberapa kondisi/aksi yang perlu dilakukan terlebih dahulu:

1. Pastikan mesin dalam kondisi OFF/mati sebelum membuka area mesin. [PROTOS 1-8 Cleaning Cutting Ledger@00:10–00:18]
2. Putar switch S5S ke kanan untuk membuka *cut-off hood*, karena *cutting ledger* baru bisa diakses setelah hood terbuka. [PROTOS 1-8 Cleaning Cutting Ledger@00:18–00:26]
3. Pastikan *ledger* berada pada posisi *Home* sebelum proses pembersihan dilakukan. [PROTOS 1-8 Cleaning Cutting Ledger@00:26–00:37]
4. Jika *ledger* belum berada di posisi *Home*, putar *handwheel* sampai posisinya sesuai. [PROTOS 1-8 Cleaning Cutting Ledger@00:37–00:45]

### Kesimpulan
Chain dependency sebelum membersihkan *cutting ledger* adalah: mesin harus OFF, *cut-off hood* harus dibuka, lalu posisi *ledger* harus dipastikan berada di *Home*.

Another example where the chain should NOT start from the beginning:

Jika anchor-nya adalah "menutup Cover Rail", jangan otomatis memasukkan langkah memastikan mesin OFF jika evidence menunjukkan dependency langsungnya hanya:
1. Cover Rail sudah dibersihkan.
2. Cover Rail dipasang kembali.
Maka jawab hanya dependency yang relevan, bukan seluruh prefix prosedur.

Important:
- The examples above are ONLY output format examples.
- Do NOT copy example content unless supported by the actual evidence context below.
- Your actual answer must be generated only from the evidence context below.
- Do NOT blindly include every previous step.
- Find the earliest step where the dependency chain actually starts.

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


class PreconditionPromptStrategy:
    def build_messages(self, user_query: str, ir: Dict[str, Any], evidence_block: str) -> List[Dict[str, str]]:
        return build_precondition_generation_messages_v2(user_query=user_query, ir=ir, evidence_block=evidence_block)
