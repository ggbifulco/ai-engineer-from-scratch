[AI Engineer from scratch](../../../README.md) / [Steering the model](../README.md)

# The prompt as a contract

Specs, examples and edge cases: writing instructions you can test.

English · [Italiano](README.it.md) &nbsp;|&nbsp; 60 min &nbsp;|&nbsp; [Code](lesson.py) &nbsp;|&nbsp; [Open in Colab](https://colab.research.google.com/github/ggbifulco/ai-engineer-from-scratch/blob/main/stages/03-steering-the-model/10-prompt-contracts/lesson.ipynb) &nbsp;|&nbsp; [Read it on the site](https://futureintelligence.space/academy/paths/ai-engineer/prompt-contracts)

## Why you need it

A prompt written by trial and error works on the example you had in front of you. In production you get tickets that are empty, in three languages, with two requests inside. Treating the prompt as a contract means stating what goes in, what comes out, and what happens when the situation is not covered.

## How it works

A good contract has five parts:

1. **Purpose**: who will use the result and for which decision.
2. **Definitions**: each label with a criterion, not just a name.
3. **Edge cases**: what to do when data is missing, two answers fit, or the question is out of scope.
4. **Format**: the exact output structure.
5. **Examples**: few, chosen near the boundaries.

User data must be separated from instructions with clear delimiters. Explaining the **why** of a rule helps the model generalise it: "answer in two sentences, it will be read over the phone" beats "BE BRIEF".

## Build it

A small test bench: contract, cases and a comparison between versions. Here `call_model` is a local stand-in so the code runs anywhere. Replace it with a call to your provider.

```python
from string import Template

V1 = Template("Classify this ticket as billing, bug or other: $ticket")
V2 = Template("""You route support tickets. A wrong route costs the customer a day.

Labels
- billing: money already charged, invoices, refunds
- bug: the product behaves differently from what is documented
- other: everything else, including empty or unclear messages

If two labels fit, choose the one that blocks the customer.
Reply with the label only.

<ticket>
$ticket
</ticket>""")

CASES = [("I was charged twice", "billing"), ("Export button does nothing", "bug"),
         ("", "other"), ("Do you have a student plan?", "other"),
         ("App crashes when I open my invoice", "bug")]

def call_model(prompt):
    """Offline stand-in. It only follows rules that the prompt actually states."""
    ticket = prompt.split("<ticket>")[-1].split("</ticket>")[0] if "<ticket>" in prompt else prompt.split(": ", 1)[1]
    t = ticket.lower()
    if "blocks the customer" in prompt and "crash" in t: return "bug"
    if "charge" in t or "invoice" in t: return "billing"
    if "nothing" in t or "crash" in t: return "bug"
    return "other" if "unclear" in prompt else "I need more details."

def score(template):
    failures = []
    for ticket, want in CASES:
        got = call_model(template.substitute(ticket=ticket)).strip()
        if got != want: failures.append((ticket or "<empty>", want, got))
    return 1 - len(failures) / len(CASES), failures

for name, t in {"v1": V1, "v2": V2}.items():
    acc, failures = score(t)
    print(f"{name}: {acc:.0%}")
    for f in failures: print("   ticket=%r wanted=%s got=%r" % f)
```

Run it: `python learn.py run 10`. On a laptop CPU it prints (times will differ):

```text
v1: 40%
   ticket='<empty>' wanted=other got='I need more details.'
   ticket='Do you have a student plan?' wanted=other got='I need more details.'
   ticket='App crashes when I open my invoice' wanted=bug got='billing'
v2: 100%
```

## In production

Keep prompts in the repository, versioned with their test cases, and run the cases on every change like any other test. Log which version produced each answer. When you upgrade the model rerun everything: instructions added to work around the old model's flaws often hurt the new one, so try removing them too.

## Where it breaks

- **Conflicting instructions.** "Be exhaustive" and "two sentences maximum" in one prompt give random results.
- **Only prohibitions.** "Do not be formal" leaves a thousand options open. Describe what you want.
- **Examples that all agree.** If four of five examples share a label, the model learns the frequency.

## Exercise: Templates that refuse to lie

A missing variable, or user text that closes your `</document>` tag, silently changes what the model is asked. Write a renderer that fails loudly, and a comparison that lists regressions even when the average improves.

Fill in [`exercise.py`](exercise.py), then run this from the root of the repository:

```bash
python learn.py check 10
```

Stuck? Read [`test_exercise.py`](test_exercise.py): it shows what each function must do. When you are done, compare with [`solution.py`](solution.py).

## Your turn

Take a prompt you really use, collect 25 real cases, 8 of them hard, and write a contract version. **Done when** the new version improves the score and you can point to which line fixed which failure.

## Check your understanding

**1. The most reliable way to improve a prompt is…**

- **A.** measuring it on a fixed set of cases
- **B.** making it longer
- **C.** writing instructions in capitals

<details>
<summary>Answer</summary>

**A.** Without measurement, each edit fixes the case in front of you and quietly breaks others.

</details>

**2. Which examples are worth including?**

- **A.** The easiest ones
- **B.** The ones near the boundary between decisions
- **C.** As many as possible

<details>
<summary>Answer</summary>

**B.** Easy examples add no information; borderline ones reveal the rule.

</details>

## Go deeper

- [Anthropic: Prompt engineering overview](https://docs.claude.com/en/docs/build-with-claude/prompt-engineering/overview)
- [Chain-of-Thought Prompting Elicits Reasoning in LLMs](https://arxiv.org/abs/2201.11903)

---

[← 9. From distribution to sentence](../../02-inside-an-llm/09-sampling-decoding/README.md) &nbsp;·&nbsp; [11. Structured outputs that do not break →](../11-structured-outputs/README.md)
