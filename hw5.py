#!/usr/bin/env python3
"""FTEC5660 HW5 starter: a self-improving analyst for an equity research desk.

How this file works
-------------------
Step 1. You run:  python3 hw5.py --desk public_desk
Step 2. The provided code loads the desk's three files:
          learn.json  last quarter's questions WITH the desk's answers
          check.json  more answered questions, to test a new version
          test.json   new questions (used only at the end, to score you)
Step 3. improve() (YOUR CODE) starts from INITIAL_INSTRUCTIONS, finds the
        analyst's mistakes on learn.json, asks an LLM to rewrite the
        instructions, keeps a new version only if it is better, and repeats.
Step 4. The provided code answers test.json with your best instructions,
        writes best_instructions.txt, history.csv and results.csv, and
        prints your score.

You write the part marked ### YOUR CODE HERE. You may also change
INITIAL_INSTRUCTIONS and answer(). Everything below the line
"Everything below is provided" is ready to use: read it to see what the
helpers do.

Grading: we run YOUR improve() on a DIFFERENT desk whose house style is not
the same as this desk's. Rules you copy from this desk's answers will not
help there: only a loop that really learns will.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import operator
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

MODEL_NAME = "deepseek-v4-flash"
MAX_ROUNDS = 5      # improve() may rewrite the instructions at most this often
MAX_CALLS = 1500    # model calls improve() may make (about US$0.40)
WORKERS = 16        # questions answered at the same time

# The analyst's first instructions. You may change them, but remember: we
# grade on another desk, so do not write this desk's house style here.
INITIAL_INSTRUCTIONS = (
    "You are an analyst at an equity research desk. You answer questions "
    "about a company's annual report. Use the table and the text."
)

# The reply format is added after the instructions on every call.
ANSWER_FORMAT = """
Reply with JSON only: {"answer": <a number>}
Give amounts in the units of the table (no $ or commas) and percentages as a
number (12.5 means 12.5%). Do not round to fewer than 4 decimals."""


def answer(llm: Any, instructions: str, item: dict) -> float | None:
    """Answer ONE question with the given instructions; return a number.

    ``item`` has "id", "report" (the table and the text) and "question".
    This version includes robust fallbacks and optional formula calculation.
    """
    reply = ask(llm, instructions + "\n" + ANSWER_FORMAT,
                item["report"] + "\n\nQUESTION: " + item["question"])
    data = parse_json(reply)
    if "answer" in data:
        val = to_float(data["answer"])
        if val is not None:
            return val
    # Fallback: check if the model provided a formula
    if "formula" in data:
        c = calc(str(data["formula"]))
        if c is not None:
            return c
    # Ultimate fallback: attempt direct float parsing from reply text
    return to_float(reply)


# ---------------- Helpers for improve() ---------------- #

def classify_question(q: str) -> str:
    """Classify the question into one of the 6 core financial question kinds."""
    ql = q.lower()
    if "share" in ql:
        return "share"
    if "by how much" in ql:
        return "by how much"
    if "growth" in ql:
        return "growth"
    if "change" in ql:
        return "change"
    if "average" in ql:
        return "average"
    if "ratio" in ql:
        return "ratio"
    return "other"


def select_diverse_mistakes(wrong_rows: list[dict], max_per_type: int = 2) -> list[dict]:
    """Select a diverse subset of mistakes covering different question kinds."""
    from collections import defaultdict
    by_cat = defaultdict(list)
    for r in wrong_rows:
        cat = classify_question(r["question"])
        by_cat[cat].append(r)

    selected = []
    for cat in sorted(by_cat.keys()):
        selected.extend(by_cat[cat][:max_per_type])
    return selected


def clean_instructions(text: str) -> str:
    """Strip code blocks or markdown wrappers if the optimizer outputted them."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


OPTIMIZER_SYSTEM_PROMPT = (
    "You are an expert prompt engineer and quantitative financial supervisor. "
    "Your goal is to optimize system instructions for an LLM financial analyst answering questions from corporate annual reports.\n"
    "Each research desk follows an unwritten 'house style' (specific conventions for formulas, percentage vs amount, sign conventions, ratio order, etc.).\n"
    "You deduce this house style by comparing the analyst's mistakes with the desk's correct answers, then rewrite the analyst's instructions."
)

OPTIMIZER_USER_PROMPT_TEMPLATE = """The analyst currently operates under these instructions:
\"\"\"
{current_instructions}
\"\"\"

Here are representative mistakes the analyst made on questions from this desk:
{mistakes_text}

Task:
1. For each mistake, deduce the desk's exact calculation rule by comparing the table data, the question, ANALYST ANSWERED, and CORRECT ANSWER.
   - For 'change': does this desk expect absolute difference (Y2 - Y1) or percentage change ((Y2 - Y1) / Y1 * 100)?
   - For 'growth': is it total percentage change ((Y2 - Y1) / Y1 * 100), CAGR, or annual average?
   - For 'by how much ... increase/decrease': is it absolute dollar amount or percentage?
   - For 'share': is it change in share in percentage points (Share2 - Share1) or percentage change?
   - For 'ratio of A to B': is it A / B or B / A?
   - Pay attention to signs (positive vs negative) and chronological order (from Year1 to Year2).
2. Formulate clear, universal, step-by-step instructions for the analyst on how to compute each kind of question according to this desk's conventions.

STRICT CONSTRAINTS:
- Generalize rules for question types across ANY company. NEVER mention specific company names, numbers, or one-off facts.
- DO NOT instruct the analyst to round numbers (NEVER say 'round to 1 or 2 decimals'). The evaluation requires precision within 0.5% or 0.01; premature rounding causes test failures.
- Specify whether answers should be percentages (e.g. 12.5 means 12.5%) or absolute amounts.
- Return ONLY the revised system instructions for the analyst. Do not include markdown fences, preamble, or conversational filler.
"""


def improve(llm: Any, llm_creative: Any, learn: list[dict], check: list[dict],
            max_rounds: int = MAX_ROUNDS) -> tuple[str, list[dict]]:
    """Your self-improving loop. Return (best instructions, history)."""
    best_instructions = INITIAL_INSTRUCTIONS
    print("Scoring initial instructions on check.json...")
    best_check, _ = score(llm, best_instructions, check)
    print(f"Initial check score: {best_check:.1f}%")

    history: list[dict] = [{
        "round": 0,
        "check_score": round(best_check, 2),
        "kept": True,
        "instructions": best_instructions
    }]

    for r in range(1, max_rounds + 1):
        print(f"\n--- Round {r}/{max_rounds} ---")

        # 1. Find mistakes on learn set using current best instructions
        _, learn_rows = score(llm, best_instructions, learn)
        wrong_rows = [row for row in learn_rows if row["correct"] == 0]
        learn_acc = 100 * (len(learn_rows) - len(wrong_rows)) / len(learn_rows)
        print(f"Current best on learn: {learn_acc:.1f}% ({len(wrong_rows)} mistakes)")

        if not wrong_rows:
            print("Zero mistakes on learn! Stopping early.")
            break

        # 2. Select diverse mistakes across question categories
        selected = select_diverse_mistakes(wrong_rows, max_per_type=2)
        mistakes_text = "\n\n".join(mistake_text(m) for m in selected)

        # 3. Ask optimizer LLM (llm_creative) to rewrite instructions
        print("Optimizer (llm_creative) is analyzing mistakes and rewriting instructions...")
        optimizer_prompt = OPTIMIZER_USER_PROMPT_TEMPLATE.format(
            current_instructions=best_instructions,
            mistakes_text=mistakes_text
        )
        new_instructions_raw = ask(llm_creative, OPTIMIZER_SYSTEM_PROMPT, optimizer_prompt)
        new_instructions = clean_instructions(new_instructions_raw)

        if not new_instructions:
            print("Optimizer failed to generate new instructions; skipping round.")
            continue

        # 4. Score new instructions on check set
        print("Scoring candidate instructions on check.json...")
        new_check, _ = score(llm, new_instructions, check)
        print(f"Candidate check score: {new_check:.1f}% (Current best: {best_check:.1f}%)")

        # 5. Keep-if-better (Hill Climbing)
        kept = new_check > best_check
        if kept:
            print(f"-> Improved! Keeping new instructions (+{new_check - best_check:.1f}%).")
            best_instructions = new_instructions
            best_check = new_check
        else:
            print(f"-> Did not improve. Discarding candidate.")

        history.append({
            "round": r,
            "check_score": round(new_check, 2),
            "kept": kept,
            "instructions": new_instructions
        })

        # Early stopping if accuracy is high
        if best_check >= 98.0:
            print("Reached near-perfect check score! Stopping early.")
            break

    return best_instructions, history
# Everything below is provided. No edits are needed.


def load_env_file(path: Path = Path(".env")) -> None:
    """Load the simple KEY=VALUE entries used by this homework."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class LimitedLLM:
    """A DeepSeek model that counts its calls and tokens.

    After ``limit`` calls it stops calling DeepSeek and returns an empty
    reply, so a loop that runs too long cannot cost a lot of money.
    Use it like the usual model: llm.invoke(messages) or
    llm.with_structured_output(MyClass).invoke(messages).
    """

    def __init__(self, model: Any, limit: int, counter: dict | None = None,
                 structured: bool = False):
        from langchain_core.callbacks import UsageMetadataCallbackHandler

        self._model = model
        self._structured = structured
        self.limit = limit
        self.counter = counter if counter is not None else {
            "calls": 0, "lock": threading.Lock(),
            "usage": UsageMetadataCallbackHandler()}

    def invoke(self, messages: Any, config: dict | None = None, **kwargs: Any):
        from langchain_core.messages import AIMessage

        with self.counter["lock"]:
            self.counter["calls"] += 1
            over = self.counter["calls"] > self.limit
        if over:
            return None if self._structured else AIMessage(content="")
        config = dict(config or {})
        config["callbacks"] = list(config.get("callbacks") or []) + [
            self.counter["usage"]]
        return self._model.invoke(messages, config=config, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "LimitedLLM":
        inner = self._model.with_structured_output(schema, **kwargs)
        return LimitedLLM(inner, self.limit, self.counter, structured=True)

    def calls(self) -> int:
        return min(self.counter["calls"], self.limit)

    def tokens(self) -> tuple[int, int]:
        meta = self.counter["usage"].usage_metadata.values()
        return (sum(m.get("input_tokens", 0) for m in meta),
                sum(m.get("output_tokens", 0) for m in meta))


def make_llms(limit: int) -> tuple[LimitedLLM, LimitedLLM]:
    """llm (temperature 0) does the work; llm_creative (0.8) rewrites.

    Both share one call counter and one limit.
    """
    from langchain_deepseek import ChatDeepSeek

    kw: dict[str, Any] = dict(model=os.environ.get("HW5_MODEL", MODEL_NAME),
                              timeout=60, max_retries=2)
    if os.environ.get("DEEPSEEK_API_BASE"):
        kw["api_base"] = os.environ["DEEPSEEK_API_BASE"]
    llm = LimitedLLM(ChatDeepSeek(temperature=0, **kw), limit)
    creative = LimitedLLM(ChatDeepSeek(temperature=0.8, **kw), limit, llm.counter)
    return llm, creative


def ask(llm: Any, system: str, user: str) -> str:
    """One call: a system message and a user message; returns the reply text."""
    try:
        reply = llm.invoke([("system", system), ("user", user)])
    except Exception as exc:  # a failed call counts as an empty reply
        print(f"  (model call failed: {str(exc)[:80]})")
        return ""
    return str(getattr(reply, "content", reply) or "")


def parse_json(text: str) -> dict:
    """The first {...} in the text as a dictionary ({} if there is none)."""
    match = re.search(r"\{.*\}", str(text), re.S)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def to_float(value: Any) -> float | None:
    """12.5, '12.5', '12.5%', '$1,452.4', '(135)' -> a float; else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("$", "").replace("%", "")
    negative = text.startswith("(") and text.endswith(")")
    try:
        number = float(text.strip("()"))
    except ValueError:
        return None
    return -number if negative else number


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calc(formula: str) -> float | None:
    """A safe calculator: + - * / ** ( ), round() and abs() on numbers.

    calc("(1496.5 - 1202.9) / 1202.9 * 100") -> 24.408...
    Returns None if the formula is not valid.
    """

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            right = ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("power too large")
            return _OPS[type(node.op)](ev(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("round", "abs") and not node.keywords):
            return {"round": round, "abs": abs}[node.func.id](*map(ev, node.args))
        raise ValueError("not allowed")

    try:
        text = re.sub(r"(?<=\d),(?=\d{3})", "", str(formula))  # 1,452.4 -> 1452.4
        return float(ev(ast.parse(text, mode="eval")))
    except Exception:
        return None


def is_correct(model_answer: float | None, correct_answer: float) -> int:
    """1 if within 0.5% of the correct number (or within 0.01), else 0."""
    if model_answer is None:
        return 0
    tolerance = max(0.005 * abs(correct_answer), 0.01)
    return int(abs(model_answer - correct_answer) <= tolerance)


def question_only(item: dict) -> dict:
    """The item without its answer: what answer() is allowed to see."""
    return {"id": item["id"], "report": item["report"], "question": item["question"]}


def score(llm: Any, instructions: str, items: list[dict],
          answer_fn: Any = None) -> tuple[float, list[dict]]:
    """Answer every item (WORKERS at a time); return (accuracy %, rows)."""
    answer_fn = answer_fn or answer

    def one(item: dict) -> float | None:
        try:
            return answer_fn(llm, instructions, question_only(item))
        except Exception as exc:
            print(f"  (answer() failed on {item['id']}: {str(exc)[:80]})")
            return None

    with ThreadPoolExecutor(WORKERS) as pool:
        answers = list(pool.map(one, items))
    rows = []
    for item, model_answer in zip(items, answers):
        rows.append({"id": item["id"], "question": item["question"],
                     "report": item["report"], "model_answer": model_answer,
                     "correct_answer": item["answer"],
                     "correct": is_correct(model_answer, item["answer"])})
    accuracy = 100 * sum(r["correct"] for r in rows) / max(len(rows), 1)
    return accuracy, rows


def mistake_text(row: dict) -> str:
    """One wrong answer as text, ready to paste into an optimizer prompt."""
    return (f"--- {row['id']}\n{row['report']}\n\nQUESTION: {row['question']}\n"
            f"ANALYST ANSWERED: {row['model_answer']}\n"
            f"CORRECT ANSWER: {row['correct_answer']}")


def load_desk(folder: Path) -> dict[str, Any]:
    """The desk's name and its learn, check and test questions."""
    desk = json.loads((folder / "desk.json").read_text(encoding="utf-8"))
    for name in ("learn", "check", "test"):
        desk[name] = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    return desk


def write_history(history: Any, path: Path) -> None:
    rows = [h for h in (history or []) if isinstance(h, dict)]
    keys = sorted({k for h in rows for k in h}, key=lambda k: (k == "instructions", k))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["round"])
        writer.writeheader()
        writer.writerows(rows)


def write_results(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "model_answer", "correct_answer", "correct"])
        for r in rows:
            writer.writerow([r["id"], r["question"], r["model_answer"],
                             r["correct_answer"], r["correct"]])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FTEC5660 HW5 on one desk")
    parser.add_argument("--desk", required=True, type=Path,
                        help="folder with desk.json, learn.json, check.json, test.json")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS,
                        help=f"rounds for improve() (at most {MAX_ROUNDS})")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_env_file()                                        # read the API key
    desk = load_desk(args.desk)                            # Step 2
    print(f"Desk: {desk['desk']}  learn {len(desk['learn'])}, "
          f"check {len(desk['check'])}, test {len(desk['test'])}")
    start = time.time()

    llm, creative = make_llms(MAX_CALLS)                   # Step 3: your loop
    instructions, history = improve(llm, creative, desk["learn"], desk["check"],
                                    min(args.rounds, MAX_ROUNDS))
    if not isinstance(instructions, str) or not instructions.strip():
        raise SystemExit("improve() must return the instructions as text")
    t_in, t_out = llm.tokens()
    print(f"improve(): {llm.calls()} model calls, {t_in:,} / {t_out:,} tokens"
          + ("  (call limit reached!)" if llm.calls() >= MAX_CALLS else ""))
    Path("best_instructions.txt").write_text(instructions, encoding="utf-8")
    write_history(history, Path("history.csv"))

    test_llm, _ = make_llms(5 * len(desk["test"]))         # Step 4: the test
    accuracy, rows = score(test_llm, instructions, desk["test"])
    write_results(rows, Path("results.csv"))
    minutes = (time.time() - start) / 60
    print(f"Wrote best_instructions.txt, history.csv, results.csv ({minutes:.1f} min).")
    print(f"Test score: {sum(r['correct'] for r in rows)}/{len(rows)} "
          f"({accuracy:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
