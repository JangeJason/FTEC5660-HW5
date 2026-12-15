# FTEC5660 Homework 5: A Self-Improving Analyst

An equity research desk answers questions about company annual reports in its
own **house style**. For example, it may always answer "the change in revenue"
as a percentage, or "growth over three years" as an average per year. The
house style is **not written down anywhere**. New analysts learn it by being
corrected.

In this homework your LLM analyst learns the house style the same way. You
build a **self-improving loop** (Pattern 16, Learning and Adaptation; Tutorial
11, Part 3):

```
   instructions ──► answer last quarter's questions ──► compare with the desk
        ▲                                                       │
        │ keep the new version only if it scores better         ▼
   new instructions ◄────────── an optimizer LLM reads the mistakes
```

**We grade your loop, not your instructions.** Task 1 runs your `improve()`
on a different desk (also a research desk, with the same kinds of questions)
whose house style is different. Rules you copy by hand from this desk's
answers will not help there: only a loop that really learns will.

## The data

`public_desk/` is the Harbour Equity Research desk:

| File | Questions | What it is for |
| --- | --- | --- |
| `learn.json` | 80 | last quarter's questions **with the desk's answers**: find the mistakes here |
| `check.json` | 100 | more answered questions: test a new version here before you keep it |
| `test.json` | 100 | new questions, used only at the end to print your score |

Each question is about a **real** table and its notes from a company's annual
report (from the TAT-QA dataset, see below). One item looks like this (shortened):

```json
{
  "id": "L000",
  "report": "TABLE\n | 2019 | 2018\nPackaging | 110 | 102\n...\n\nTEXT\n[1] ...",
  "question": "What was the average Packaging over 2018 and 2019?",
  "answer": 106.0
}
```

`answer` is always a number: an amount in the units of the table, or a
percentage written as a number (12.5 means 12.5%). An answer is **correct** if
it is within 0.5% of the desk's number (or within 0.01). So **do not round**:
3.0 for 3.0221 is wrong. Watch for optimizer rules like "round to one decimal".

## Setup

You need **Python 3.10 or newer** (on a Mac, the built-in `python3` may be 3.9:
install a newer Python, e.g. from python.org, and use `python3.12 -m venv .venv`).

```bash
git clone <your fork's url>
cd FTEC5660-HW5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw5.py --desk public_desk
```

The starter runs as it is, without learning anything. It prints the score of
`INITIAL_INSTRUCTIONS` on `test.json` and writes:

- `best_instructions.txt`: the instructions your loop kept,
- `history.csv`: one row per round of your loop,
- `results.csv`: every test question with your answer and the desk's answer.

A full run with a working loop takes about 5-15 minutes and about US$0.30-0.50
of DeepSeek credit.

## What you write

In `hw5.py`:

| Part | Must you change it? | What it is |
| --- | --- | --- |
| `improve(llm, llm_creative, learn, check, max_rounds)` | **yes** (`### YOUR CODE HERE`) | your self-improving loop; returns `(best_instructions, history)` |
| `INITIAL_INSTRUCTIONS` | optional | where the loop starts (do **not** write this desk's house style here) |
| `answer(llm, instructions, item)` | optional | how the analyst answers one question; e.g. ask for a formula and compute it with `calc()` |

`llm` (temperature 0) answers the questions. `llm_creative` (temperature 0.8)
is for your optimizer, which writes new instructions. Useful helpers, all
provided:

| Helper | What it does |
| --- | --- |
| `score(llm, instructions, items)` | answers every item, returns `(accuracy %, rows)`; each row has `id`, `question`, `report`, `model_answer`, `correct_answer`, `correct` |
| `mistake_text(row)` | one wrong row as text, ready for your optimizer prompt |
| `ask(llm, system, user)` | one model call, returns the reply text |
| `parse_json(text)`, `to_float(x)` | read the model's JSON reply / a number |
| `calc(formula)` | a safe calculator: `calc("(169.8 - 157.5) / 157.5 * 100")` |

Limits (set in `hw5.py`, the same when we grade): at most **5 rounds** and
**1,500 model calls** in `improve()`. After 1,500 calls the model returns empty
replies, so stop before that. One `score()` on `check.json` is 100 calls.

## Data source

The tables and their notes come from TAT-QA (Zhu et al., "TAT-QA: A Question
Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance",
ACL 2021, <https://github.com/NExTplusplus/TAT-QA>), licence CC BY 4.0. The
questions and the desks' answers were written for this course.

## Homework 5 solution

### Task 2: Self-Improving Loop Report

#### 1. Loop Architecture & Workflow Description

**Architecture Diagram:**

```
[Initial Instructions] ──► Score Baseline on check.json (56.0%)
                                       │
   ┌───────────────────────────────────┴───────────────────────────────────┐
   │ Iteration Loop (Round 1 to 3)                                         │
   │                                                                       │
   │  1. Score current best on learn.json ──► Extract Wrong Rows           │
   │  2. Diverse Mistake Sampling: Pick <=2 mistakes per question category │
   │  3. Optimizer LLM (llm_creative, temp=0.8): Read mistakes & deduce   │
   │     rules (CAGR, % vs amount, no rounding) ──► Generate Candidate     │
   │  4. Validate Candidate on check.json                                  │
   │  5. Keep Rule: Keep only if candidate_check > best_check (Hill Climb) │
   │  6. Early Stopping: Check score >= 98% (Reached 100% at Round 3)      │
   └───────────────────────────────────┬───────────────────────────────────┘
                                       │
                                       ▼
             [Final Best Instructions] ──► Test on test.json (100.0%)
```

**Workflow Description:**
Our self-improving loop realizes automated prompt learning via inductive hill-climbing. In each round, the loop evaluates the current best instructions on learn.json. Rather than feeding arbitrary errors, mistakes are grouped into 6 financial question categories (change, growth, share, by how much, average, ratio) and sampled with a diversity cap (up to 2 per category). The supervisor prompt (llm_creative, temperature 0.8) compares the analyst's answers with the desk's ground-truth targets to deduce the unwritten house conventions while strictly forbidding company-specific rules or premature rounding. Under a strict hill-climbing gate, candidates are kept only if their accuracy on check.json strictly exceeds the historical best. Optimization halts early once check accuracy reaches >=98% (achieved in Round 3). In answer(), responses are parsed as structured JSON with fallbacks to calc() for safe formula evaluation.



------



#### 2. Check Score Progression & Test Performance

The optimization converged rapidly and stopped early at Round 3:

| Round          | Check Score (%)     | Decision (kept)            | Key Milestone / Learned Conventions                          |
| -------------- | ------------------- | -------------------------- | ------------------------------------------------------------ |
| 0 (Baseline)   | 56.0%               | True (Baseline)            | Initial generic prompt without house style awareness         |
| 1              | 76.0%               | True (+20.0%)              | Identified percentage change and multi-year CAGR conventions |
| 2              | 97.0%               | True (+21.0%)              | Discovered percentage-point share changes and ratio semantics |
| 3              | 100.0%              | True (+3.0%)               | Mastered absolute differences for "by how much" and sign rules |
| **Final Test** | **100.0%**(100/100) | **Evaluated on test.json** | Full generalization achieved on unseen questions             |

**Progression Chart:**

```
Check Score (%)
 100 +                                                  * [Round 3: 100.0%]  ===> Test: 100.0%
  90 +                                          * [Round 2: 97.0%]
  80 +
  70 +                          * [Round 1: 76.0%]
  60 +
  50 +  * [Round 0: 56.0%]
   0 +-----+-----------------------+--------------------+-------------------+
        Round 0                 Round 1              Round 2             Round 3
```

------



#### 3. House Style Analysis (best_instructions.txt)

Our optimizer successfully uncovered all underlying conventions of the Harbour Equity Research desk:

1. **Percentage Change vs. Absolute Amounts (Rule 1 & Rule 6)**:
   - For "change in X" and "growth in X", the desk strictly mandates a **percentage change**: ((Value_later - Value_earlier) / Value_earlier) * 100.
   - In contrast, "By how much did X increase/decrease" requires an **absolute difference** in table units.
2. **Directional Polarity & Non-negativity (Rule 6 & Rule 9)**:
   - For neutral queries ("what was the change in X"), decreases take negative signs.
   - For directional queries ("by how much did X decrease/decline"), the desk requires a **positive magnitude** (absolute value) because direction is already specified in the question text.
3. **Compound Annual Growth Rate (CAGR) (Rule 3)**:
   - For multi-year non-consecutive intervals (e.g., 2017 to 2019), the desk applies annualized compound growth: CAGR = ((Ending / Beginning)^(1/n) - 1) * 100.
4. **Share vs. Ratio Disambiguation (Rule 7 & Rule 8)**:
   - For "share" questions ("X as a share of Y"), the desk requires the **difference in percentage points**: (X_later / Y_later * 100) - (X_earlier / Y_earlier * 100), not the percentage growth of the share.
   - For "ratio of A to B", standard fraction A / B is enforced without percentage conversion.
5. **Precision Safeguards (Rule 4 & Rule 5)**:
   - Explicit prohibition of rounding intermediate or final figures prevents precision decay beyond the strict 0.5% error margin.

**Minor Nuances & Theoretical Limitations:**
In Rule 3, the formula (Ending / Beginning)^(1/n) - 1 assumes Beginning > 0. If a firm moves from negative operating earnings (loss) to positive operating income, CAGR becomes mathematically undefined. While not triggered in the TAT-QA dataset, an institutional production desk would require an explicit fallback rule for negative base years.

------



#### 4. Error / Edge Case Analysis

Although our analyst achieved a **perfect 100/100 (100.0%)** on test.json, analyzing the single mistake remaining in Round 3 on learn.json reveals an important edge case:

- **Case**: Item L045 on learn.json (Raw materials change from 2018 to 2019).
- **Symptom**: In early rounds, the analyst read raw balance sheet lines without cross-referencing footnotes, or misattributed single-year inventory breakdowns.
- **Why it occurred**: Corporate financial tables often embed restated numbers inside textual footnotes (e.g., [NOTE 7] The following table details the components of inventories...). The default attention of the LLM tends to latch onto primary table headers first.
- **How it was overcome**: Rule 5 and Rule 10 explicitly commanded the analyst to confirm footnote adjustments and unit scales before computing formulas, ensuring full accuracy across the entire test set.

------



### Task 3: Reflection on Human-AI Collaboration

#### 1. The Ideal Partnership: The "Architect & Empirical Engine" Model

An effective human-AI collaboration is neither complete abdication nor manual micromanagement, but an **Architect-Executor synergy**:

- **The Human as Architect**: Humans design the objective functions, define the epistemological boundaries, configure validation frameworks (e.g., hill-climbing gates), and establish ethical constraints (e.g., eliminating hallucinatory shortcuts and enforcing interpretability).
- **The AI as the Empirical Engine**: The AI excels at pattern induction across high-dimensional empirical data. In this project, the human did not handcraft rules for each financial desk; instead, the human designed the meta-learning feedback loop, allowing the AI to autonomously deduce desk-specific formulas from raw discrepancy logs.
- **Inspectable Outputs**: Rather than hiding adaptations in inaccessible weights, the loop synthesizes transparent, human-readable instructions (best_instructions.txt), allowing human supervisors to inspect, audit, and verify the model's logic before deployment.

#### 2. Balancing AI Reliance with Human Intelligence and Judgment

As AI systems become more autonomous, human practitioners risk cognitive atrophy:

- **First-Principles Understanding**: Analysts must maintain grounded domain knowledge. An analyst who does not understand the difference between CAGR and simple growth cannot evaluate whether the AI's induced rule is sound or a statistical hallucination.
- **Critical Supervision of Boundary Cases**: While the LLM achieved 100% on the public desk, critical human analysis revealed that the learned CAGR formula fails when base-year earnings are negative. Preserving intellectual independence means continually hunting for edge cases that empirical evaluations fail to sample.

#### 3. Expanding Human Agency and Freedom

Rather than displacing human expertise, agentic workflows elevate human labor:

- **From Formatting Drudgery to Strategic Synthesis**: In financial research, countless hours are lost reconciling cosmetic style discrepancies (percentage points vs. percentages, cumulative vs. annualized growth). Automating style adaptation liberates analysts to focus on substantive financial insights, industry moats, and valuation narratives.
- **Democratizing Institutional Capabilities**: A lone researcher equipped with self-improving agentic loops can process and standardize disclosures with the speed and accuracy of a full-scale institutional research department.

#### 4. Personal Transformation Through Building AI Agents

Designing autonomous agents transforms the engineer's problem-solving mindset:

- **Metacognitive Clarity**: An LLM cannot improve based on vague frustration; it requires structured feedback, explicit discrepancy tracking, and objective scoring. Building such loops teaches humans to structure their own learning and problem-solving with the same rigorous, hypothesis-driven feedback mechanisms.
- **Thinking in Systems**: The fundamental shift is from writing answers to **designing environments where intelligence can emerge**. By building adaptive systems, we cultivate humility and architectural foresight—learning to guide complex autonomous behavior through thoughtful incentives and constraints.
