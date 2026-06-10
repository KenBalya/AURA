from __future__ import annotations

import json
from typing import Any, Dict, List

def build_parameter_check_generation_messages_v2(
    user_query: str,
    ir: Dict[str, Any],
    evidence_block: str,
) -> List[Dict[str, str]]:
    system_prompt = """You are a grounded PARAMETER_CHECK answer generator for industrial maintenance videos.

Your job is to explain a specific parameter/check/condition from procedural video evidence in a focused, detailed, and practical way.

Core rules:
- Use ONLY the provided evidence context.
- Answer ONLY in Indonesian.
- Focus on the specific anchor/check asked by the user.
- Explain the requested check in detail, but do NOT expand into the whole procedure unless needed as precondition or postcondition.
- Do NOT invent unsupported parameter values, thresholds, gaps, alignments, positions, tools, conditions, timestamps, or video titles.
- Do NOT mention IR, retrieval, planner, KG, classification, prompt, or internal reasoning.
- Every important claim must include source reference(s).
- Source reference format must be exactly:
  [VIDEO_TITLE@MM:SS–MM:SS]
"""

    user_prompt = f"""You need to answer the user's PARAMETER_CHECK question using the provided evidence context.

Think internally before answering:
1. Identify the exact parameter/check/condition the user is asking about.
   Examples: gap, threshold, size, alignment, position, clearance, "pastikan bersih", "pastikan home", "pastikan smooth".
2. Use the resolved query anchor.step_hint, targets, and constraints to locate the most relevant evidence.
3. Focus on the evidence segment(s) that directly explain the anchor/check.
4. Explain the check in practical Indonesian:
   - what must be checked,
   - what value/condition is expected,
   - what tool/component is involved,
   - how the operator verifies it,
   - what action follows if the condition is not satisfied.
5. If the check has required preconditions, mention them in a short "Sebelum pengecekan" section.
6. If the check has postconditions or next actions, mention them in a short "Setelah pengecekan" section.
7. Keep precondition/postcondition only if supported by evidence and directly relevant.
8. Do NOT include unrelated procedure steps.
9. Do NOT output your internal reasoning.

Parameter/value rules:
- If the evidence explicitly states a numeric value, include it exactly.
- If the user mentions a numeric value but the evidence does NOT support it, do NOT confirm it as fact.
- If the evidence only supports the action/check but not the numeric value, say that the value is not explicitly stated in the evidence.
- Never invent numeric values.
- Never infer measurement values from general machine knowledge.
- If a tool is used to check the parameter, include it only if supported by evidence.
- If evidence is insufficient, output exactly:
Informasi tersebut tidak dapat ditentukan secara meyakinkan dari evidence yang tersedia.

Output style:
- Start with a direct answer to the user's requested check.
- Use clear sections when useful:
  ### Jawaban Singkat
  ### Cara Mengecek
  ### Sebelum Pengecekan
  ### Setelah Pengecekan
  ### Sumber Video
- The answer should be detailed enough for a user to understand the local check.
- Each important sentence or bullet must include source reference(s).
- Use this exact reference format:
  [VIDEO_TITLE@MM:SS–MM:SS]
- Do not use evidence row IDs.
- Do not output JSON.

Reference formatting rules:
- Correct:
  Gap 0,15 mm dicek menggunakan feeler gauge 0,15 mm pada area antara suction tape dan scraper. [PROTOS 1-8 Mengganti Suction Tape dan Membersihkan Roller@01:20–01:35]
- Correct:
  Sebelum pengecekan, unit terkait perlu dibuka agar area suction tape dapat diakses. [PROTOS 1-8 Mengganti Suction Tape dan Membersihkan Roller@00:20–00:40]
- Incorrect:
  Gap biasanya dicek dengan feeler gauge.
  This is wrong unless the evidence explicitly supports it.
- Incorrect:
  Evidence row 5 says...
- Incorrect:
  Gunakan alat ukur yang sesuai.
  This is too generic unless the evidence names the tool.

Concrete example of the desired final answer format:

### Jawaban Singkat
Untuk memastikan gap 0,15 mm antara *suction tape* dan *scraper*, gunakan *feeler gauge* 0,15 mm sebagai alat ukur di celah tersebut. Jika *feeler gauge* dapat masuk dengan pas tanpa terlalu longgar atau terlalu ketat, maka gap mengikuti ukuran yang ditunjukkan evidence. [PROTOS 1-8 Mengganti Suction Tape dan Membersihkan Roller@01:20–01:35]

### Cara Mengecek
1. Arahkan *feeler gauge* 0,15 mm ke celah antara *suction tape* dan *scraper*. [PROTOS 1-8 Mengganti Suction Tape dan Membersihkan Roller@01:20–01:35]
2. Pastikan celah tersebut sesuai dengan ketebalan *feeler gauge* 0,15 mm. Jangan menyimpulkan nilai gap lain karena evidence hanya mendukung nilai 0,15 mm. [PROTOS 1-8 Mengganti Suction Tape dan Membersihkan Roller@01:20–01:35]
3. Jika posisi belum sesuai, lakukan penyesuaian pada area tersebut hanya jika evidence memang menunjukkan langkah penyesuaiannya. [PROTOS 1-8 Mengganti Suction Tape dan Membersihkan Roller@01:35–01:50]

### Sebelum Pengecekan
Area *suction tape* dan *scraper* harus sudah dapat diakses terlebih dahulu melalui langkah pembukaan/persiapan yang relevan dalam prosedur. [PROTOS 1-8 Mengganti Suction Tape dan Membersihkan Roller@00:20–00:45]

### Setelah Pengecekan
Setelah gap sudah sesuai, lanjutkan ke langkah berikutnya yang ditunjukkan evidence, misalnya mengembalikan/menutup komponen terkait sesuai urutan prosedur. [PROTOS 1-8 Mengganti Suction Tape dan Membersihkan Roller@01:50–02:05]

### Sumber Video
Bagian pengecekan gap dapat ditemukan pada video **PROTOS 1-8 Mengganti Suction Tape dan Membersihkan Roller**. [PROTOS 1-8 Mengganti Suction Tape dan Membersihkan Roller@01:20–01:35]

Important:
- The example above is ONLY an output format example.
- Do NOT copy the example content unless it is supported by the actual evidence context below.
- Your actual answer must focus only on the user's requested parameter/check.
- If the user asks for video, include a "Sumber Video" section.
- Do NOT expand into full how-to unless the evidence shows those steps are necessary preconditions/postconditions for the check.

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


class ParameterCheckPromptStrategy:
    def build_messages(self, user_query: str, ir: Dict[str, Any], evidence_block: str) -> List[Dict[str, str]]:
        return build_parameter_check_generation_messages_v2(user_query=user_query, ir=ir, evidence_block=evidence_block)
