"""GSM8K -> conversational prompts for GRPO, plus the POPE hard-set / guided-prompt builders.

build(split, n, seed)                         : the plain prompts used by every run so far
build_pope(hard_file, threshold, frac,
           guided, prefix_file)               : hard problems (n_correct <= threshold in hard_file) as unguided rows,
                                                plus one guided row per problem (prefix of the human solution + the
                                                POPE system instruction). Prefix length comes from prefix_file
                                                (output of find_prefix.py) when given, else a fixed fraction of lines.
"""
import json, re
from datasets import load_dataset, Dataset

SYSTEM = ("You are a careful math assistant. Solve the problem step by step, then give the final answer "
          "on the last line in the form '#### <number>'.")


def build(split: str, n: int | None, seed: int = 0):
    ds = load_dataset("openai/gsm8k", "main", split=split)
    if n is not None:
        ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))

    def to_prompt(row):
        return {"prompt": [{"role": "system", "content": SYSTEM},
                           {"role": "user", "content": row["question"]}],
                "answer": row["answer"]}

    return ds.map(to_prompt, remove_columns=ds.column_names)


# ----------------------------------------------------------------------------- POPE (v1)
_CALC = re.compile(r"<<[^>]*>>")        # GSM8K calculator annotations like <<48/2=24>>

GUIDED = ("{question}\n\n"
          "Here is the beginning of a correct solution:\n{prefix}\n\n"
          "Continue solving the problem from where this partial solution ends. Do not start over. "
          "Give the final answer on the last line in the form '#### <number>'.")

def make_prefix(answer: str, frac: float = 0.5) -> str:
    """First `frac` of the solution's lines, with the #### line and <<calc>> annotations removed."""
    lines = [l for l in answer.split("\n") if l.strip() and not l.strip().startswith("####")]
    lines = [_CALC.sub("", l).strip() for l in lines]
    k = int(len(lines) * frac)           # floor: 2 lines -> 1, 3 -> 1, 4 -> 2, 1 -> 0
    return "\n".join(lines[:k]) if k >= 1 else ""

def build_pope(hard_file: str, threshold: int = 0, frac: float = 0.5, guided: bool = True):
    """Hard problems (n_correct <= threshold) as unguided rows, plus guided rows if asked."""
    rows = [r for r in json.load(open(hard_file)) if r["n_correct"] <= threshold]
    out = []
    for r in rows:
        out.append({"prompt": [{"role": "system", "content": SYSTEM},
                               {"role": "user", "content": r["question"]}],
                    "answer": r["answer"], "guided": 0})
        if guided:
            pre = make_prefix(r["answer"], frac)
            if pre:
                out.append({"prompt": [{"role": "system", "content": SYSTEM},
                                       {"role": "user", "content": GUIDED.format(question=r["question"], prefix=pre)}],
                            "answer": r["answer"], "guided": 1})
    return Dataset.from_list(out)
