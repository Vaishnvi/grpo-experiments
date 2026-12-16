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


# ---------------- reward 3: format aspect verifier (programmatic) ----------------
# 1.0 iff the completion commits to exactly one final answer in the required place:
#   exactly one '####' marker, on the last non-empty line, followed by one number and nothing else.
_FINAL_LINE = re.compile(r"^####\s*(-?\d[\d,]*\.?\d*)\s*$")


def format_ok(text: str) -> bool:
    t = (text or "").strip()
    lines = [l for l in t.split("\n") if l.strip()]
    return (t.count("####") == 1
            and len(lines) > 0
            and _FINAL_LINE.match(lines[-1].strip()) is not None)


def format_reward(prompts, completions, **kwargs):
    return [1.0 if format_ok(completion_text(c)) else 0.0 for c in completions]


# ---------------- reward 4: faithfulness aspect verifier (LLM judge, no gold) ----------------
JUDGE_SYSTEM = "You are a strict, careful math grader. You answer with exactly one word."
JUDGE_USER = ("Problem (it may include a partial solution the student was asked to continue):\n{problem}\n\n"
              "Student solution:\n{solution}\n\n"
              "Question: Do the steps written in the student solution correctly derive the final answer the student "
              "gives on its last line? Judge only the solution's own logic and arithmetic; do not solve the problem "
              "independently. If the solution has no clear final answer, or the steps do not support it, answer NO.\n"
              "Answer with exactly one word: YES or NO.")


def build_judge_messages(problem: str, solution: str):
    return [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": JUDGE_USER.format(problem=problem, solution=solution)}]


def parse_yes_no(text: str) -> float:
    t = (text or "").strip().upper()
    if t.startswith("YES"):
        return 1.0
    if t.startswith("NO"):
        return 0.0
    return 1.0 if "YES" in t[:10] and "NO" not in t[:10] else 0.0


class JudgeReward:
    """Callable reward: 1.0 if the judge model says the solution's steps support its final answer, else 0.0.

    Loads the judge lazily on first call (so the training process owns one copy on its own GPU).
    `prompts` arrive from TRL as lists of chat messages; the user turn is the problem (plus the POPE
    instruction and partial solution on guided rows).
    """
    __name__ = "judge_reward"

    def __init__(self, model_name="Qwen/Qwen2.5-7B-Instruct", max_new_tokens=3, bs=16):
        self.model_name, self.max_new_tokens, self.bs = model_name, max_new_tokens, bs
        self.tok = self.model = None

    def _load(self):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.tok = AutoTokenizer.from_pretrained(self.model_name)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=torch.bfloat16).cuda().eval()

    def judge(self, problems, solutions):
        import torch
        if self.model is None:
            self._load()
        verdicts = []
        for s in range(0, len(problems), self.bs):
            msgs = [build_judge_messages(p, c) for p, c in zip(problems[s:s + self.bs], solutions[s:s + self.bs])]
            texts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
            enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=3072).to("cuda")
            with torch.no_grad():
                out = self.model.generate(**enc, do_sample=False, max_new_tokens=self.max_new_tokens,
                                          pad_token_id=self.tok.pad_token_id)
            gen = self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            verdicts.extend(parse_yes_no(g) for g in gen)
        return verdicts

    def __call__(self, prompts, completions, **kwargs):
        problems = [p[-1]["content"] if isinstance(p, list) else str(p) for p in prompts]
        solutions = [completion_text(c) for c in completions]
        return self.judge(problems, solutions)


# ---------------- reward 5: second-opinion verifier (stronger solver's answer as a pseudo-label, no gold) ----------------
_Q_IN_GUIDED = re.compile(r"Problem:\s*(.*?)\n\s*\nPartial Response:", re.S)


def extract_question(user_content: str) -> str:
    """Raw question from a user turn: unguided rows are the question itself; guided rows wrap it in the POPE template."""
    m = _Q_IN_GUIDED.search(user_content or "")
    return m.group(1).strip() if m else (user_content or "").strip()


class SolverAgreeReward:
    """1.0 iff the student's final number equals a stronger model's own answer to the same question.

    The solver's answers are precomputed once per question (solver_labels.py) and stored in a json
    {question_text: answer_number}; training-time cost is a dict lookup. Questions the solver could not
    answer (None) give 0.0 for every student.
    """
    __name__ = "solver_agree_reward"

    def __init__(self, labels_file: str):
        import json
        self.labels = json.load(open(labels_file))

    def __call__(self, prompts, completions, **kwargs):
        out = []
        for p, c in zip(prompts, completions):
            q = extract_question(p[-1]["content"] if isinstance(p, list) else str(p))
            ref = self.labels.get(q)
            pred = extract_final_number(completion_text(c))
            out.append(1.0 if (ref is not None and pred is not None and pred == ref) else 0.0)
        return out
