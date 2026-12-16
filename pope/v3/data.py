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


# ----------------------------------------------------------------------------- POPE
_CALC = re.compile(r"<<[^>]*>>")        # GSM8K calculator annotations like <<48/2=24>>

# The POPE system instruction (paper Section 4), with \boxed{} replaced by this project's '#### <number>' line.
GUIDED = ("You are given a problem and a partial solution. Your task is to carefully study the partial response, "
          "identify what reasoning or steps are already provided, and then complete the solution from where it left off. "
          "Ensure your response is logically consistent and leads to a complete and correct final answer.\n"
          "Important: Show your reasoning step-by-step, and give the final answer on the last line in the form "
          "'#### <number>'.\n\n"
          "Problem: {question}\n\n"
          "Partial Response: {prefix}\n\n"
          "Continue solving the problem, starting from where the partial response ends. "
          "Make sure your final answer is written on the last line as '#### <number>'.")


def solution_lines(answer: str):
    """The human solution as a list of step lines: '####' line dropped, <<calc>> annotations removed."""
    lines = [l for l in answer.split("\n") if l.strip() and not l.strip().startswith("####")]
    return [_CALC.sub("", l).strip() for l in lines]


def make_prefix(answer: str, frac: float = 0.5, k: int | None = None) -> str:
    """First k lines of the solution; if k is None, the first floor(frac * n_lines) lines. '' if that is 0 lines."""
    lines = solution_lines(answer)
    if k is None:
        k = int(len(lines) * frac)
    return "\n".join(lines[:k]) if k >= 1 else ""


def build_pope(hard_file: str, threshold: int = 0, frac: float = 0.5, guided: bool = True,
               prefix_file: str | None = None):
    rows = [r for r in json.load(open(hard_file)) if r["n_correct"] <= threshold]
    pmap = json.load(open(prefix_file)) if prefix_file else None      # {"<idx>": {"k": lines, ...}}
    out = []
    for r in rows:
        out.append({"prompt": [{"role": "system", "content": SYSTEM},
                               {"role": "user", "content": r["question"]}],
                    "answer": r["answer"], "guided": 0})
        if guided:
            k = pmap[str(r["idx"])]["k"] if pmap is not None else None
            pre = make_prefix(r["answer"], frac, k)
            if pre:
                out.append({"prompt": [{"role": "system", "content": SYSTEM},
                                       {"role": "user", "content": GUIDED.format(question=r["question"], prefix=pre)}],
                            "answer": r["answer"], "guided": 1})
    return Dataset.from_list(out)


if __name__ == "__main__":
    ds = build("train", 8)
    for r in ds.select(range(3)):
        print(r["prompt"][1]["content"][:80], "->", r["answer"].split("####")[-1].strip())
