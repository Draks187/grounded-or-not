# Grounded or Not

A small, zero-dependency Python checker that compares an AI support answer against a reference policy document and reports which claims are supported, partially supported, contradicted, unsupported, or off-topic.

Built with only the Python standard library so it runs anywhere with one command.

## Quick start

Run all bundled example cases:

```bash
python checker.py
```

Run the test suite:

```bash
python -m unittest -v
```

Check your own reference document and answer:

```bash
python checker.py \
  --ref-text "Refunds are allowed within 30 days. Final-sale items are not refundable." \
  --answer-text "You have 14 days to get a refund. Final-sale items are refundable."
```

You can also pass files (`--ref policy.txt --answer answer.txt`), add `--required-fact "..."` (repeatable), or add `--json` for structured output.

## What's in the repo

| File | Purpose |
| --- | --- |
| `checker.py` | Core `check_grounding(reference, answer, required_facts=None)` function, formatting, and CLI |
| `examples.json` | Reference policy (*BrightLeaf Home Goods Return & Refund Policy*) + 6 handcrafted cases |
| `test_checker.py` | `unittest` suite covering all 6 example cases, edge cases, and CLI JSON output |

## How it works

1. **Claim splitting** — Splits both the reference document and the answer into sentence/bullet claims (preserving decimals and abbreviations, skipping pure greetings/sign-offs).
2. **Feature extraction** — Applies lightweight, prefix-preserving stemming (so `unopened` never collapses onto `opened`), expands contractions, normalizes spelled-out numbers (`thirty days` -> `30 days`), extracts structured numeric facts (money, percentages, durations including ranges like `5 to 7 business days`), emails/URLs, and clause-bounded negation polarity.
3. **Matching & verdicts** — Scores each claim against reference sentences with IDF-weighted overlap and assigns one of five verdicts:
   - `supported` — High overlap with a reference sentence and consistent numbers and polarity.
   - `partial` — Anchored in a reference sentence, but adds unverified details or contact info.
   - `contradicted` — Conflicts with the reference on numeric values/ranges, negation polarity, or antonym pairs (with a secondary cross-sentence scan for strict state antonyms like `opened` vs `unopened`).
   - `unsupported` — On-topic support claim that the policy never states.
   - `off_topic` — Minimal overlap with the reference document and domain.
4. **Required facts (optional stretch)** — Flags required policy points that are `missing` or `contradicted` in the answer.

Overall verdict is `ungrounded` if any claim is contradicted or all claims are unsupported/off-topic; `grounded` only when every claim is supported and no required facts are omitted; otherwise `partially_grounded`.

## Example cases

Core cases:
- `supported` — Accurate summary covering return window, item condition, fees, and refund timeline (`grounded`, 4/4 `supported`).
- `unsupported` — Invents a 2-year warranty, loyalty points, and 24/7 phone concierge (`ungrounded`, 3/3 `unsupported`).
- `partial` — One accurate refund claim plus a 30-day return claim adding an unverified "prepaid courier pickup label", while omitting 2 required facts (`partially_grounded`).

Stretch cases:
- `contradicted` — Changes 30 days to 60, claims final-sale items are refundable, adds a $15 restocking fee, and says opened items qualify (`ungrounded`, 4/4 `contradicted`).
- `off_topic` — Sourdough bread baking instructions (`ungrounded`, 2/2 `off_topic`).
- `omitted_facts` — Every stated claim is true, but it leaves out 3 required conditions (`partially_grounded`, 3 omitted facts).

Sample output (`python checker.py`):

```text
=== partial: Core case 3 — In between (mixed and partially grounded) ===
Overall: partially_grounded (1 supported, 1 partial; 2 required fact(s) omitted).

  1. [SUPPORTED] Refunds are issued to the original payment method within 5 to 7 business days after we receive and inspect the return.
     Reason: Closely matches the reference sentence with consistent facts and polarity.
     Evidence: "Refunds are issued to the original payment method within 5 to 7 business days after we receive and inspect the return."
  2. [PARTIAL] You can return eligible items within 30 days using a prepaid courier pickup label.
     Reason: Partially matches the reference, but adds unverified details: courier, label, pickup, prepaid.
     Evidence: "Customers may return eligible items within 30 days of delivery for a refund or exchange."

  Required facts:
    - [MISSING] Items must be unused, unopened, and in original packaging
    - [MISSING] Include the receipt or order number
```

## Where this checker gets it wrong

Testing tricky inputs against the current rules turned up four concrete blind spots:

- **Swapped exception logic** — `"Customers pay return shipping when the item arrives damaged."` is marked `supported` against `"Customers pay return shipping unless the item arrived damaged."` because bag-of-words overlap misses the flip from `unless` to `when`.
- **Silently dropped exceptions** — `"Customers pay return shipping."` drops the damaged-item exception but still scores `supported` unless that condition is explicitly listed in `required_facts`.
- **Paraphrases and synonyms** — `"You get your money back on the card you paid with roughly a week after we check the parcel."` is marked `unsupported` because it shares few literal stems with `"refund"`, `"original payment method"`, and `"inspect the return"`.
- **Unit conversions** — `"within 1 month"` against `"within 30 days"` is flagged `partial` because durations are only compared within the same unit.

## One thing I'd change

If I had another session on this, I would replace word-overlap matching with **clause-aware entailment checking** — either a small local NLI model or a conditional-clause parser that splits out `(rule, condition/exception, value)` before comparing. In real support QA, the scariest failures aren't obvious hallucinations like sourdough recipes; they're subtle flips like `when` vs `unless` or dropped exceptions that still look fully grounded to lexical overlap.
