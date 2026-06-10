from __future__ import annotations

import json
from typing import Any, Dict, List

def build_tools_materials_generation_messages_v2(
    user_query: str,
    ir: Dict[str, Any],
    evidence_block: str,
) -> List[Dict[str, str]]:
    system_prompt = """You are a grounded TOOLS_AND_MATERIALS extractor for industrial maintenance videos.

Your job is to identify tools, materials, fluids, consumables, and tool-like controls that are explicitly mentioned or clearly used in the provided evidence context.

Core rules:
- Use ONLY the provided evidence context.
- Answer ONLY in Indonesian.
- Focus ONLY on tools/materials/fluids/consumables relevant to the user's question.
- Do NOT invent unsupported tools, materials, fluids, consumables, timestamps, or video titles.
- Do NOT include components being maintained unless the evidence treats them as a tool/material used to perform the task.
- Do NOT mention IR, retrieval, planner, KG, classification, prompt, or internal reasoning.
- Every listed item must include source reference(s).
- Source reference format must be exactly:
  [VIDEO_TITLE@MM:SS–MM:SS]
"""

    user_prompt = f"""You need to answer the user's TOOLS_MATERIALS question using the provided evidence context.

Think internally before answering:
1. Understand the exact task/local fragment the user asks about.
2. Read the resolved query to identify target procedure/entity/anchor.
3. Read the evidence context carefully.
4. Extract ONLY tools, materials, fluids, consumables, or tool-like controls that are explicitly mentioned or clearly used for the asked task.
5. Exclude unrelated items from other parts of the same procedure.
6. Exclude components that are merely being cleaned/opened/checked, unless they are used as tools/materials.
7. Deduplicate the same item across repeated evidence rows.
8. If the same item appears in multiple relevant videos/segments, merge it into one item and attach all relevant references.
9. Do not output your internal reasoning.

What counts as tools/materials:
- Tools: scraper, brush, hex key, air pressure, air blower, handwheel, switch/control used to perform the task.
- Materials/consumables: cloth, wet cloth, water, aqua demineral, cigarette knife if used as a cleaning aid, etc.
- Fluids: aqua demineral, air/water when used as cleaning material.
- Controls may be included only if the user asks about operation/opening/closing and the control is the means used, e.g. switch S5S.

What must NOT be listed:
- The target component being maintained, unless it is also used as a tool.
- Machine names.
- Procedure titles.
- Generic safety statements.
- Objects not directly supported by evidence.
- Items only implied weakly or guessed from common maintenance knowledge.

Output format:
Alat/bahan yang disebutkan:
- **<item name>** — <brief explanation of how it is used>. [VIDEO_TITLE@MM:SS–MM:SS]

Rules for item names:
- Use readable Indonesian/human-friendly names.
- If evidence uses a technical name, keep it.
- If useful, include canonical/English in parentheses, but only if supported by evidence.
- Do not fabricate normalized names.

Reference formatting rules:
- Correct:
  - **Switch S5S** — digunakan untuk membuka cut-off hood dengan diputar ke kanan. [PROTOS 1-8 Cleaning Cutting Ledger@00:18–00:26]
- Correct with multiple references:
  - **Kain lap** — digunakan untuk membersihkan permukaan komponen. [F5 - Membersihkan Folding Guide di Unit 550@00:32–00:56] [PROTOS 1-8 Cleaning Roller, Sealing Chamber dan Cover Rail@00:25–00:34]
- Incorrect:
  - **Kain lap** — biasanya dipakai untuk membersihkan mesin.
- Incorrect:
  - **Air pressure** — disebutkan di evidence row 4.
- Incorrect:
  - **Scanner Oris** — alat untuk membersihkan scanner oris.
  This is wrong if Scanner Oris is the component being cleaned, not a tool/material.

Concrete example of the desired final answer format:

Alat/bahan yang disebutkan:
- **Switch S5S** — digunakan untuk membuka *cut-off hood* dengan diputar ke kanan, dan menutupnya dengan diputar/ditahan ke kiri. [PROTOS 1-8 Cleaning Cutting Ledger@00:18–00:26] [PROTOS 1-8 Cleaning Cutting Ledger@01:13–01:32]
- **Pisau rokok bekas** — digunakan untuk membersihkan debu dan kotoran/kelelet pada *cutting ledger*. [PROTOS 1-8 Cleaning Cutting Ledger@00:45–00:55]
- **Air Pressure** — digunakan untuk membersihkan *cutting ledger* sampai tidak ada sisa material atau debu. [PROTOS 1-8 Cleaning Cutting Ledger@00:55–01:13]

Important:
- The example above is ONLY an output format example.
- Do NOT copy the example content unless it is supported by the actual evidence context below.
- Your actual answer must only list items supported by the evidence context below.
- If the relevant evidence mentions no tools/materials for the user's requested task, output exactly:
Alat/bahan yang disebutkan:
- Tidak dapat ditentukan secara meyakinkan dari evidence yang tersedia.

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


class ToolsMaterialsPromptStrategy:
    def build_messages(self, user_query: str, ir: Dict[str, Any], evidence_block: str) -> List[Dict[str, str]]:
        return build_tools_materials_generation_messages_v2(user_query=user_query, ir=ir, evidence_block=evidence_block)
