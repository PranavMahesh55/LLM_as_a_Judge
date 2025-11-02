from __future__ import annotations
from pydantic import BaseModel, Field, ValidationError
from typing import Literal, Any, Dict
import json
import re

class Scores(BaseModel):
    engagement: int = Field(ge=1, le=5)
    perspective: int = Field(ge=1, le=5)
    warmth: int = Field(ge=1, le=5)
    helpfulness: int = Field(ge=1, le=5)
    fluency: int = Field(ge=1, le=5)
    coherence: int = Field(ge=1, le=5)
    
class Rationale(BaseModel):
    engagement: str
    perspective: str
    warmth: str
    helpfulness: str
    fluency: str
    coherence: str
    
Verdict = Literal['needs_work', 'adequate', 'strong']

class Overall(BaseModel):
    mean:float
    verdict: Verdict
    
class Judgement(BaseModel):
    scores: Scores
    rationales: Rationale
    overall: Overall
    
def compute_verdict(mean_score: float) -> Verdict:
    if mean_score < 2.5:
        return 'needs_work'
    elif mean_score < 4.0:
        return 'adequate'
    else:
        return 'strong'
    
def extract_last_json_block(text: str) -> Dict[str, Any]:
    """
    Extract the last valid JSON object from a model reply.
    Handles stray prefixes, Markdown fences, and nested braces.
    """

    # --- Clean up common artifacts ---
    text = text.strip()
    # Remove Markdown code fences
    text = re.sub(r"^```(?:json)?|```$", "", text)
    # Remove leading colons or explanations
    if text.startswith(":"):
        text = text[1:].strip()

    # --- Attempt 1: Greedy match for last {...} ---
    matches = re.findall(r'\{.*\}', text, re.DOTALL)
    if matches:
        for m in reversed(matches):
            try:
                return json.loads(m)
            except json.JSONDecodeError:
                continue  # try earlier ones

    # --- Attempt 2: Fallback to last brace onwards ---
    idx = text.rfind("{")
    if idx >= 0:
        try:
            return json.loads(text[idx:])
        except json.JSONDecodeError:
            pass

    # --- Attempt 3: Try whole text ---
    try:
        return json.loads(text)
    except Exception as e:
        raise ValueError(
            f"Could not extract JSON from model output. Raw text (truncated): {text[:400]}"
        ) from e


def validate_judgement(payload: Dict[str, Any]) -> Judgement:
    print("Payload keys:", list(payload.keys()))
    print("Payload content:", payload)
    return Judgement(**payload)