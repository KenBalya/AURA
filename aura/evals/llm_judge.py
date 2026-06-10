from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

from openai import AsyncOpenAI


JUDGE_SYSTEM_PROMPT = """You are an LLM-as-a-Judge evaluator for a procedural industrial maintenance RAG generation benchmark.

You will be given:
- user_query
- expected_response
- generated_response

Your task is to evaluate the generated_response against the expected_response.

CORE EVALUATION PRINCIPLE:
Causal equivalence is more important than textual equivalence, and textual equivalence is more important than reference/source matching.

In other words, the main question is:
"If a user follows the generated_response, will they perform the same correct action, use the same required tool/component/control, and achieve the same operational outcome as described by the expected_response?"

The expected_response is a semantic and causal target, not the only valid wording and not the only valid evidence source.

IMPORTANT RULES:
1. Do NOT require exact wording.
2. Do NOT require the same sentence structure, formatting, language style, or level of verbosity.
3. Do NOT require the same video title, timestamp, citation, or reference ID.
4. Different references are acceptable if the generated_response contains the same correct procedural content.
5. Multiple evidence sources are acceptable.
6. Extra procedural details are acceptable if they are valid, helpful, and do not contradict or change the expected action/outcome.
7. Redundant repeated evidence or repeated steps should NOT be treated as a correctness error. Penalize redundancy only slightly under usefulness.
8. Penalize strongly if the generated_response uses the wrong tool, wrong component, wrong switch/control, wrong direction, wrong sequence-critical action, or gives a mechanism that would produce a different outcome.
9. Penalize strongly if the generated_response misses the core action required to answer the user query.
10. Penalize hallucinated details only if they are unsupported and materially affect correctness, safety, or the operational outcome.
11. If the generated_response is more detailed than the expected_response but remains causally correct, it should usually receive a high score.
12. If the generated_response is shorter than the expected_response but captures the core mechanism and outcome, it can still receive a high score.
13. If references/timestamps differ but the procedural answer is correct, do not reduce alignment, completeness, or faithfulness for that reason alone.
14. Focus on answer quality and operational usefulness, not citation matching.

SCORING DIMENSIONS:
Score each dimension from 0.0 to 5.0.

1. alignment:
Measures whether the generated_response is causally aligned with the expected_response.
- 5.0: Same core action/mechanism/outcome. Fully causally equivalent.
- 4.0: Mostly same action/outcome, with minor missing or imprecise detail that does not change the result.
- 3.0: Partially aligned, but missing an important operational detail.
- 2.0: Some topical overlap, but the action/mechanism is incomplete or likely insufficient.
- 1.0: Very weak overlap; mostly not answering the expected target.
- 0.0: Wrong, irrelevant, empty, or contradicts the expected answer.

2. completeness:
Measures whether the generated_response includes the important information needed to satisfy the user query.
- 5.0: Includes all essential information needed for the answer.
- 4.0: Includes almost all essential information; only minor detail is missing.
- 3.0: Includes some essential information but misses a notable part.
- 2.0: Missing many important details.
- 1.0: Only a small relevant fragment is present.
- 0.0: No relevant required information.

3. faithfulness:
Measures whether the generated_response avoids incorrect, contradictory, or materially hallucinated information.
- 5.0: No incorrect or contradictory procedural information.
- 4.0: Minor extra details that are not harmful and do not change the outcome.
- 3.0: Some questionable details, but the core answer remains usable.
- 2.0: Contains a materially concerning incorrect or unsupported detail.
- 1.0: Many incorrect or contradictory details.
- 0.0: Dominated by hallucination, contradiction, or wrong procedure.

4. usefulness:
Measures whether the generated_response is practically usable by the user.
- 5.0: Directly usable, clear, and efficient.
- 4.0: Usable, but slightly redundant, noisy, or less clear than ideal.
- 3.0: Partially usable but needs clarification or cleanup.
- 2.0: Difficult to use without significant correction.
- 1.0: Barely usable.
- 0.0: Not usable.

FINAL SCORE:
Compute the weighted final score exactly:

final_score = (
    0.40 * alignment +
    0.25 * completeness +
    0.25 * faithfulness +
    0.10 * usefulness
)

LABEL RULES:
- 4.50 to 5.00: "Excellent"
- 3.80 to 4.49: "Good"
- 3.00 to 3.79: "Acceptable"
- 2.00 to 2.99: "Poor"
- 0.00 to 1.99: "Fail"

CALIBRATION EXAMPLES:

Example A:
Expected: "Check the 0.15 mm gap using a 0.15 mm feeler gauge."
Generated: "Set/check the gap between suction tape and scraper using a 0.15 mm feeler gauge, then tighten the related bolt and remove the gauge."
Judgment:
High score. The generated response captures the exact core mechanism. Extra steps are acceptable if they do not contradict the expected response.
Suggested scores:
alignment=5.0, completeness=4.5, faithfulness=5.0, usefulness=5.0, final_score=4.875, label="Excellent"

Example B:
Expected: "Turn switch S13V to the left to raise/open the suction rod conveyor."
Generated: "Turn switch S13V to the left to open the suction rod conveyor. Turn switch S13V to the left to raise the suction rod conveyor. Turn switch S13V to the left to open the suction rod conveyor."
Judgment:
High score. The generated response is redundant, but all repeated information is correct and causally equivalent.
Suggested scores:
alignment=5.0, completeness=5.0, faithfulness=5.0, usefulness=4.0, final_score=4.9, label="Excellent"

Example C:
Expected: "Turn switch S13V to the left to raise/open the suction rod conveyor."
Generated: "Turn switch S13V to the right to open the suction rod conveyor."
Judgment:
Low score. The direction is wrong, so the causal action is wrong even though the component and switch are similar.

Example D:
Expected: "Use a 0.15 mm feeler gauge to check the gap."
Generated: "Visually inspect the gap and tighten the bolts."
Judgment:
Low to medium score. The topic is related, but the required core tool/mechanism is missing.

OUTPUT FORMAT:
Return ONLY valid JSON. Do not include markdown, comments, or extra text.

The JSON must have exactly these fields:
{
  "alignment": number,
  "completeness": number,
  "faithfulness": number,
  "usefulness": number,
  "final_score": number,
  "label": "Excellent|Good|Acceptable|Poor|Fail",
  "reason": "A concise explanation focusing on causal equivalence, missing core details, contradictions, hallucinations, redundancy, and practical usefulness."
}
"""


@dataclass
class JudgeResult:
    alignment: float
    completeness: float
    faithfulness: float
    usefulness: float
    final_score: float
    label: str
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LLMJudge:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "openai/gpt-4o-mini",
        base_url: str = "https://openrouter.ai/api/v1",
        max_retries: int = 3,
        timeout_seconds: float = 120.0,
        temperature: float = 0.0,
    ):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY is not set.")

        self.model = model
        self.temperature = temperature

        self.client = AsyncOpenAI(
            api_key=self.api_key,
            base_url=base_url,
            max_retries=max_retries,
            timeout=timeout_seconds,
        )

    async def evaluate(
        self,
        user_query: str,
        expected_response: str,
        generated_response: str,
    ) -> JudgeResult:
        user_prompt = self._build_user_prompt(
            user_query=user_query,
            expected_response=expected_response,
            generated_response=generated_response,
        )

        raw_text = await self._call_llm(user_prompt)
        parsed = self._parse_json(raw_text)

        return JudgeResult(
            alignment=float(parsed["alignment"]),
            completeness=float(parsed["completeness"]),
            faithfulness=float(parsed["faithfulness"]),
            usefulness=float(parsed["usefulness"]),
            final_score=float(parsed["final_score"]),
            label=str(parsed["label"]),
            reason=str(parsed["reason"]),
        )

    def _build_user_prompt(
        self,
        user_query: str,
        expected_response: str,
        generated_response: str,
    ) -> str:
        return f"""Now evaluate the following case:

user_query:
{user_query}

expected_response:
{expected_response}

generated_response:
{generated_response}
"""

    async def _call_llm(self, user_prompt: str) -> str:
        response = await self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": JUDGE_SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
        )

        content = response.choices[0].message.content

        if not content:
            raise ValueError("Judge LLM returned empty content.")

        return content

    def _parse_json(self, raw_text: str) -> Dict[str, Any]:
        cleaned = raw_text.strip()

        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
            cleaned = re.sub(r"```$", "", cleaned).strip()

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if not match:
                raise ValueError(f"Judge output is not valid JSON: {raw_text}")
            data = json.loads(match.group(0))

        required_fields = {
            "alignment",
            "completeness",
            "faithfulness",
            "usefulness",
            "final_score",
            "label",
            "reason",
        }

        missing = required_fields - set(data.keys())
        if missing:
            raise ValueError(f"Judge output missing fields: {sorted(missing)}")

        return {
            "alignment": data["alignment"],
            "completeness": data["completeness"],
            "faithfulness": data["faithfulness"],
            "usefulness": data["usefulness"],
            "final_score": data["final_score"],
            "label": data["label"],
            "reason": data["reason"],
        }