"""The prompt as a contract

Specs, examples and edge cases: writing instructions you can test.
https://futureintelligence.space/academy/paths/ai-engineer/prompt-contracts
"""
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
