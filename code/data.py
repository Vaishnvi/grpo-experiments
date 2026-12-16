"""GSM8K -> conversational prompts for GRPO."""
from datasets import load_dataset

SYSTEM = (
    "You are a careful math assistant. Solve the problem step by step, then give the final answer "
    "on the last line in the form '#### <number>'."
)


def build(split: str, n: int | None, seed: int = 0):
    ds = load_dataset("openai/gsm8k", "main", split=split)
    if n is not None:
        ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))

    def to_prompt(row):
        return {
            "prompt": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": row["question"]},
            ],
            "answer": row["answer"],          # passed through to reward funcs as kwarg `answer`
        }

    return ds.map(to_prompt, remove_columns=ds.column_names)
