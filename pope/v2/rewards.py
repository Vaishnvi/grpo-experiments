"""Reward functions for GRPO on GSM8K.

TRL calls each reward function as  f(prompts, completions, **kwargs) -> list[float].
Every extra dataset column (here: `answer`) arrives in kwargs as a list aligned with completions.
In conversational mode a completion is a list of messages; we take the assistant text.
"""
import re

_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def completion_text(c):
    if isinstance(c, list):                       # conversational: [{"role": "assistant", "content": "..."}]
        return c[-1]["content"] if c else ""
    return c                                      # plain string


def extract_final_number(text: str):
    """Last number in the text, preferring the one after '####' or 'answer is'."""
    if text is None:
        return None
    m = re.search(r"####\s*(-?\d[\d,]*\.?\d*)", text)
    if m:
        return _norm(m.group(1))
    m = re.search(r"answer is\s*:?\s*\$?(-?\d[\d,]*\.?\d*)", text, flags=re.I)
    if m:
        return _norm(m.group(1))
    nums = _NUM.findall(text)
    return _norm(nums[-1]) if nums else None


def _norm(s: str):
    s = s.replace(",", "").rstrip(".")
    try:
        v = float(s)
    except ValueError:
        return None
    return int(v) if v.is_integer() else v


def gsm8k_gold(answer_field: str):
    """GSM8K 'answer' column ends with '#### <number>'."""
    return extract_final_number(answer_field)


# ---------------- reward 1: correctness (the verifier) ----------------
def correctness_reward(prompts, completions, answer, **kwargs):
    out = []
    for c, a in zip(completions, answer):
        pred = extract_final_number(completion_text(c))
        gold = gsm8k_gold(a)
        out.append(1.0 if (pred is not None and gold is not None and pred == gold) else 0.0)
    return out


# ---------------- reward 2: efficiency penalty (token + truncation) ----------------
def make_length_penalty(lam: float, max_tokens: int, trunc_penalty: float, tokenizer):
    """Reward = -lam * (completion_tokens / max_tokens)  - trunc_penalty * 1[truncated].

    Normalising by max_tokens keeps lam on a [0,1]-ish scale: lam=0.5 means a completion that uses the
    whole budget loses 0.5, i.e. half a correct answer.
    """
    def length_penalty(prompts, completions, completion_ids=None, **kwargs):
        out = []
        for i, c in enumerate(completions):
            if completion_ids is not None:
                n = len(completion_ids[i])
            else:
                n = len(tokenizer(completion_text(c), add_special_tokens=False)["input_ids"])
            truncated = n >= max_tokens
            out.append(-lam * (n / max_tokens) - (trunc_penalty if truncated else 0.0))
        return out
    length_penalty.__name__ = "length_penalty"
    return length_penalty
