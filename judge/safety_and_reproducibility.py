from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple
import random
import textwrap
import hashlib
import time


@dataclass
class PromptAudit:
    scenario_id: str
    model_name: str
    prompt_chars: int
    candidate_chars: int
    fewshot_count: int
    fewshot_order_hash: str
    max_chars: int
    timestamp: float


def clip_text(s: str, max_chars: int = 4000) -> str:
    """
    Clip candidate text to a char budget to reduce verbosity bias.
    Keep it generous to preserve coherence.
    """
    if max_chars is None or max_chars <= 0:
        return s
    return s[:max_chars]


def shuffle_fewshots(fewshots: List[Dict[str, Any]], seed: int | None = None) -> List[Dict[str, Any]]:
    """
    Shuffle few-shots to reduce position bias. Deterministic if seed is provided.
    """
    fs = list(fewshots)
    if isinstance(seed, tuple) and len(seed) == 1:
        seed = seed[0]
        
    print("SEED TYPE:", type(seed), "VALUE:", seed)
    rng = random.Random(seed)
    rng.shuffle(fs)
    return fs


def audit_prompt(
    scenario_id: str,
    model_name: str,
    rendered_prompt: str,
    candidate_text: str,
    fewshots_used: List[Dict[str, Any]],
    max_chars: int,
) -> PromptAudit:
    """
    Produce a compact audit record for this evaluation call.
    """
    order_string = "|".join(str(hashlib.md5(str(fs).encode()).hexdigest()) for fs in fewshots_used)
    return PromptAudit(
        scenario_id=scenario_id,
        model_name=model_name,
        prompt_chars=len(rendered_prompt),
        candidate_chars=len(candidate_text),
        fewshot_count=len(fewshots_used),
        fewshot_order_hash=hashlib.md5(order_string.encode()).hexdigest(),
        max_chars=max_chars,
        timestamp=time.time(),
    )


def render_fewshot_block(fewshots: List[Dict[str, Any]], limit: int | None = None) -> str:
    """
    Render few-shots into the absolute-eval template.
    Expected item keys: user, assistant, targetjson (stringified JSON).
    """
    block = []
    items = fewshots if limit is None else fewshots[:limit]
    for i, ex in enumerate(items, start=1):
        user = ex["user"].strip()
        assistant = ex["assistant"].strip()
        targetjson = ex["targetjson"].strip()
        block.append(textwrap.dedent(f"""\
            Example {i}
            User: "{user}"
            Assistant: "{assistant}"
            TargetJSON:
            {targetjson}
        """).strip())
    return "\n\n".join(block)