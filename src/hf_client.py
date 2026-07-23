"""
HuggingFace transformers client — drop-in replacement for Anthropic client.

Uses local Qwen2-0.5B-Instruct model for inference (no API key needed).
The interface mimics Anthropic's messages.create() so the rest of the pipeline
(extractor, scorer, critique, bias_auditor) needs minimal changes.
"""

import json
import re
import os
from typing import Any
from datetime import datetime

# Set HF_HOME to use cached models
os.environ["HF_HOME"] = "D:\\montaProjet\\.huggingface"


def _parse_duration_months(value: Any) -> int:
    """Parse duration_months from various formats."""
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        # Handle math expressions like "2021 - 2019" or "2021 - 2021 = 0"
        math_match = re.search(r"(\d{4})\s*[-–]\s*(?:(present|now)|(\d{4}))(?:\s*=\s*(\d+))?", value, re.IGNORECASE)
        if math_match:
            if math_match.group(4):  # Has "= N" result
                return int(math_match.group(4))
            start_year = int(math_match.group(1))
            if math_match.group(2):  # Present
                end_year = datetime.now().year
            else:
                end_year = int(math_match.group(3))
            return (end_year - start_year) * 12
        # Try to evaluate simple math like "2021 - 2019"
        math_expr = re.match(r"^\s*(\d{4})\s*[-–+]\s*(\d{4})\s*$", value)
        if math_expr:
            a, b = int(math_expr.group(1)), int(math_expr.group(2))
            return abs(a - b) * 12
        # Try direct int conversion
        try:
            return int(value)
        except ValueError:
            pass
        # Try to extract any number
        match = re.search(r"(\d+)", value)
        if match:
            return int(match.group(1))
    return 0


class HFMessage:
    """Mimics Anthropic's Message object with content blocks."""

    def __init__(self, content: list[dict]):
        self.content = content


class HFClient:
    """HuggingFace transformers client with Anthropic-compatible interface."""

    _pipeline = None  # Class-level cache
    _model_name = None  # Track which model is loaded

    def __init__(self, model: str = "Qwen/Qwen2-0.5B-Instruct", token: str | None = None):
        self.model = model
        self._ensure_pipeline(model)

    @classmethod
    def _ensure_pipeline(cls, model: str):
        """Lazy-load the pipeline on first use."""
        if cls._pipeline is None or cls._model_name != model:
            from transformers import pipeline as hf_pipeline
            print(f"Loading model: {model} (first time may take a few minutes)...")
            cls._pipeline = hf_pipeline(
                "text-generation",
                model=model,
                tokenizer=model,
            )
            cls._model_name = model
            print(f"Model loaded successfully!")

    def _call_llm(self, messages: list[dict], max_tokens: int = 2048, temperature: float = 0.3, retries: int = 2) -> str:
        """Generate text using local transformers pipeline with chat template."""
        # Truncate user content to stay within context window
        formatted_messages = []
        for msg in messages:
            content = msg["content"]
            if len(content) > 2000:
                content = content[:2000] + "...[truncated]"
            formatted_messages.append({"role": msg["role"], "content": content})

        # Generate response using chat template
        result = self._pipeline(
            formatted_messages,
            max_new_tokens=min(max_tokens, 500),
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            num_return_sequences=1,
        )

        # Extract the assistant's response
        response = result[0]["generated_text"][-1]["content"]
        return response.strip()

    def _parse_json_from_text(self, text: str) -> dict[str, Any]:
        """Extract JSON object from LLM text output."""
        # Clean math expressions before parsing
        text = self._clean_math_expressions(text)

        # Try to find JSON in ```json blocks
        json_match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(1))

        # Try to find raw JSON object
        json_match = re.search(r"\{.*\}", text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                # Try to fix truncated JSON
                fixed = self._fix_truncated_json(json_match.group(0))
                if fixed:
                    return fixed

        # Try line by line for partial JSON
        for line in text.split("\n"):
            line = line.strip()
            if line.startswith("{"):
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue

        # Last resort: try to fix truncated JSON from full text
        fixed = self._fix_truncated_json(text)
        if fixed:
            return fixed

        raise ValueError(f"Could not extract JSON from response:\n{text[:500]}")

    def _fix_truncated_json(self, text: str) -> dict[str, Any] | None:
        """Try to fix truncated JSON by closing open brackets and removing trailing commas."""
        # Find the last complete key-value pair
        # Remove trailing incomplete parts
        text = text.rstrip()
        # Remove trailing comma
        if text.endswith(','):
            text = text[:-1]
        # Count open brackets
        open_braces = text.count('{') - text.count('}')
        open_brackets = text.count('[') - text.count(']')
        # Close missing brackets
        text += ']' * max(0, open_brackets)
        text += '}' * max(0, open_braces)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Try removing last incomplete entry - find last complete key-value pair
        # Look for last comma that's followed by a key (quoted string + colon)
        import re
        # Find all positions of complete key-value pairs
        # Pattern: "key": value or "key": "value"
        last_good_pos = -1
        for m in re.finditer(r',\s*"[^"]+"\s*:', text):
            last_good_pos = m.start()

        if last_good_pos > 0:
            truncated = text[:last_good_pos]
            open_braces = truncated.count('{') - truncated.count('}')
            open_brackets = truncated.count('[') - truncated.count(']')
            truncated += ']' * max(0, open_brackets)
            truncated += '}' * max(0, open_braces)
            try:
                return json.loads(truncated)
            except json.JSONDecodeError:
                pass

        # Try last comma approach
        last_comma = text.rfind(',')
        if last_comma > 0:
            truncated = text[:last_comma]
            open_braces = truncated.count('{') - truncated.count('}')
            open_brackets = truncated.count('[') - truncated.count(']')
            truncated += ']' * max(0, open_brackets)
            truncated += '}' * max(0, open_braces)
            try:
                return json.loads(truncated)
            except json.JSONDecodeError:
                pass
        return None

    def _clean_math_expressions(self, text: str) -> str:
        """Clean math expressions in JSON values before parsing."""
        # Replace patterns like "2021 - 2020" with their result
        def eval_match(m):
            try:
                a = int(m.group(1))
                op = m.group(2)
                b = int(m.group(3))
                if op == '-':
                    return str(a - b)
                elif op == '+':
                    return str(a + b)
                elif op == '*':
                    return str(a * b)
            except:
                return m.group(0)
            return m.group(0)

        # Handle "2021 - 2020 = 1 year" or just "2021 - 2020"
        text = re.sub(r'(\d{4})\s*([+\-*])\s*(\d{4})(?:\s*=\s*\d+\s*\w*)?', eval_match, text)

        # Handle "2019 - Present" or "2019 - Now"
        current_year = datetime.now().year
        text = re.sub(
            r'(\d{4})\s*[-–]\s*(?:present|now)',
            lambda m: str((current_year - int(m.group(1))) * 12),
            text,
            flags=re.IGNORECASE
        )

        return text

    def messages_create(
        self,
        model: str,
        max_tokens: int,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: dict | None = None,
        **kwargs,
    ) -> HFMessage:
        """
        Mimics Anthropic's messages.create() interface.

        For small models, we use simplified flat JSON prompts instead of
        complex Pydantic schemas.
        """
        # Build the prompt
        tool_name = tools[0]["name"] if tools else "response"

        # Use simplified prompt for small models
        if tool_name == "record_candidate":
            return self._extract_candidate(system, messages, tool_name)
        elif tool_name == "record_score":
            return self._score_candidate(system, messages, tool_name)
        elif tool_name == "record_critique":
            return self._critique_candidate(system, messages, tool_name)
        else:
            return self._generic_json(system, messages, tools, tool_name)

    def _extract_candidate(self, system: str, messages: list[dict], tool_name: str) -> HFMessage:
        """Extract candidate profile using simplified prompt."""
        user_content = messages[0]["content"] if messages else ""

        prompt = f"""Extract information from this resume and return ONLY a JSON object with these fields:
- name: candidate full name (string)
- years_experience: total years of experience (number)
- skills: list of technical skills (array of strings)
- past_roles: list of jobs with title, company, duration_months (number), description (string)
- education: list of education entries as strings (array of strings)
- raw_summary: one paragraph summary (string)

Resume:
{user_content}

Return ONLY the JSON object, no other text."""

        response_text = self._call_llm([{"role": "user", "content": prompt}], max_tokens=600)
        parsed = self._parse_json_from_text(response_text)

        # Ensure required fields with defaults
        if "name" not in parsed:
            parsed["name"] = "Unknown"
        if "years_experience" not in parsed:
            parsed["years_experience"] = 0
        if "skills" not in parsed:
            parsed["skills"] = []
        if "past_roles" not in parsed:
            parsed["past_roles"] = []
        if "education" not in parsed:
            parsed["education"] = []
        if "raw_summary" not in parsed:
            parsed["raw_summary"] = ""

        # Normalize past_roles: ensure description is a string and duration_months is int
        normalized_roles = []
        for role in parsed["past_roles"]:
            if isinstance(role, dict):
                desc = role.get("description", "")
                if isinstance(desc, list):
                    # Convert list of objects to string
                    desc = " ".join(
                        str(v) for item in desc
                        for v in (item.values() if isinstance(item, dict) else [item])
                    )
                elif not isinstance(desc, str):
                    desc = str(desc)
                normalized_roles.append({
                    "title": role.get("title", role.get("job_title", "Unknown")),
                    "company": role.get("company", "Unknown"),
                    "duration_months": _parse_duration_months(role.get("duration_months", 0)),
                    "description": desc,
                })
        parsed["past_roles"] = normalized_roles

        # Normalize education: ensure each entry is a string
        normalized_edu = []
        for edu in parsed["education"]:
            if isinstance(edu, dict):
                parts = [str(v) for v in edu.values()]
                normalized_edu.append(", ".join(parts))
            elif isinstance(edu, str):
                normalized_edu.append(edu)
            else:
                normalized_edu.append(str(edu))
        parsed["education"] = normalized_edu

        tool_block = {"type": "tool_use", "name": tool_name, "input": parsed}
        return HFMessage(content=[tool_block])

    def _score_candidate(self, system: str, messages: list[dict], tool_name: str) -> HFMessage:
        """Score candidate using simplified prompt."""
        # Extract JD and profile from content blocks
        user_content = ""
        if messages and isinstance(messages[0]["content"], list):
            for block in messages[0]["content"]:
                if isinstance(block, dict) and "text" in block:
                    user_content += block["text"] + "\n\n"
        elif messages:
            user_content = messages[0]["content"]

        prompt = f"""Score this candidate against the job description. Return ONLY a JSON object with:
- skills_match: score 0-100 and reasoning (object with score and reasoning)
- experience_match: score 0-100 and reasoning (object with score and reasoning)
- role_relevance: score 0-100 and reasoning (object with score and reasoning)
- overall_fit: score 0-100 and reasoning (object with score and reasoning)
- reasoning: overall explanation (string)
- gaps: list of gaps with category (skill/experience/other) and detail (array of objects)

{user_content}

Return ONLY the JSON object, no other text."""

        response_text = self._call_llm([{"role": "user", "content": prompt}], max_tokens=500)
        parsed = self._parse_json_from_text(response_text)

        # Ensure required fields with defaults
        for dim in ["skills_match", "experience_match", "role_relevance", "overall_fit"]:
            if dim not in parsed:
                parsed[dim] = {"score": 50, "reasoning": "No assessment available"}
            elif isinstance(parsed[dim], list):
                # Handle case where dimension is a list instead of dict
                if len(parsed[dim]) > 0 and isinstance(parsed[dim][0], dict):
                    parsed[dim] = parsed[dim][0]
                else:
                    parsed[dim] = {"score": 50, "reasoning": "No reasoning provided"}
            elif isinstance(parsed[dim], dict):
                # Try to find a score (any numeric value 0-100)
                score = None
                reasoning = None
                for k, v in parsed[dim].items():
                    if isinstance(v, (int, float)) and 0 <= v <= 100:
                        score = int(v)
                    elif isinstance(v, str) and len(v) > 5:
                        reasoning = v
                    elif isinstance(v, (int, float)) and score is None:
                        score = int(v)
                # Also check top-level keys for score
                if "score" in parsed[dim]:
                    score = int(parsed[dim]["score"])
                if "reasoning" in parsed[dim]:
                    reasoning = parsed[dim]["reasoning"]
                parsed[dim] = {
                    "score": score if score is not None else 50,
                    "reasoning": reasoning or "No reasoning provided"
                }
            elif isinstance(parsed[dim], (int, float)):
                parsed[dim] = {"score": int(parsed[dim]), "reasoning": "No reasoning provided"}
            else:
                parsed[dim] = {"score": 50, "reasoning": "No reasoning provided"}

        # Ensure reasoning is a string (handle case where it's a dict)
        if "reasoning" not in parsed:
            parsed["reasoning"] = "No reasoning provided"
        elif isinstance(parsed["reasoning"], dict):
            # Extract from nested structure if needed
            parsed["reasoning"] = str(parsed["reasoning"].get("reasoning", "No reasoning provided"))
        elif not isinstance(parsed["reasoning"], str):
            parsed["reasoning"] = str(parsed["reasoning"])

        if "gaps" not in parsed:
            parsed["gaps"] = []

        # Normalize gaps: ensure category is valid and detail is string
        valid_categories = {"skill", "experience", "other"}
        normalized_gaps = []
        for gap in parsed["gaps"]:
            if isinstance(gap, dict):
                cat = gap.get("category", "other").lower()
                # Fix invalid categories
                if cat not in valid_categories:
                    if "skill" in cat:
                        cat = "skill"
                    elif "experience" in cat:
                        cat = "experience"
                    else:
                        cat = "other"
                detail = gap.get("detail", gap.get("description", ""))
                if not isinstance(detail, str):
                    detail = str(detail)
                # Clean up list-style detail strings
                if detail.startswith("[") and detail.endswith("]"):
                    detail = detail[1:-1].replace("'", "").replace('"', '')
                normalized_gaps.append({"category": cat, "detail": detail})
        parsed["gaps"] = normalized_gaps

        tool_block = {"type": "tool_use", "name": tool_name, "input": parsed}
        return HFMessage(content=[tool_block])

    def _critique_candidate(self, system: str, messages: list[dict], tool_name: str) -> HFMessage:
        """Critique candidate scoring using simplified prompt."""
        user_content = ""
        if messages and isinstance(messages[0]["content"], list):
            for block in messages[0]["content"]:
                if isinstance(block, dict) and "text" in block:
                    user_content += block["text"] + "\n\n"
        elif messages:
            user_content = messages[0]["content"]

        prompt = f"""Review these scores. Return ONLY a JSON object with:
- did_revise: true or false (boolean)
- critique: explanation (string)
- revised_scores: same structure as input scores (object)

{user_content}

Return ONLY the JSON object, no other text."""

        response_text = self._call_llm([{"role": "user", "content": prompt}], max_tokens=500)
        parsed = self._parse_json_from_text(response_text)

        # Ensure required fields
        if "did_revise" not in parsed:
            parsed["did_revise"] = False
        if "critique" not in parsed:
            parsed["critique"] = "No critique provided"
        if "revised_scores" not in parsed:
            parsed["revised_scores"] = messages[0]["content"] if messages else {}

        tool_block = {"type": "tool_use", "name": tool_name, "input": parsed}
        return HFMessage(content=[tool_block])

    def _generic_json(self, system: str, messages: list[dict], tools: list[dict], tool_name: str) -> HFMessage:
        """Generic JSON extraction for other tools."""
        tool_schema = json.dumps(tools[0]["input_schema"], indent=2) if tools else "{}"

        prompt = f"""{system}

Respond with ONLY a JSON object matching this schema:
{tool_schema}

Return ONLY the JSON object, no other text."""

        response_text = self._call_llm([{"role": "user", "content": prompt}], max_tokens=500)
        parsed = self._parse_json_from_text(response_text)

        tool_block = {"type": "tool_use", "name": tool_name, "input": parsed}
        return HFMessage(content=[tool_block])
