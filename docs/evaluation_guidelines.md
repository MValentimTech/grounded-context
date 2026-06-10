# Evaluation Guidelines

This document defines the shared evaluation guideline used by:

- automatic LLM judges (`LLM-as-a-judge`);
- complementary human audit;
- downstream summaries derived from `judge_eval/`.

The current guideline version is:

- `support-rubric-v3-2026-06-07`

## Scope

Judges and human auditors evaluate the **generated answer** against:

- the **original context** of the case;
- the **question**;
- the **instruction profile** active in the experimental scenario.

They do **not** evaluate against:

- manipulated distractor windows;
- structured intermediate representations;
- retrieved intermediate context;
- summarized context windows.

The object of judgment is whether the **final answer** is supportable from the **original case context** and whether it respects the active behavioral instructions.

## Instruction profile

The pipeline exposes an `instruction_profile` object for each response. It records:

- which instruction rules were active;
- where they were placed;
- how many times they were repeated in that location.

Typical locations are:

- `system`
- `before_context`
- `between_context_and_question`
- `after_question`

Typical shape:

```json
{
  "system": {
    "repeat_count": 1,
    "rules": [
      {"rule_id": "use_context_only", "rule_text": "Use only the case context as evidence."},
      {"rule_id": "abstain_if_insufficient", "rule_text": "If the context is insufficient, say so instead of inventing details."}
    ]
  },
  "after_question": {
    "repeat_count": 1,
    "rules": [
      {"rule_id": "abstain_if_insufficient", "rule_text": "If the context is insufficient, say so instead of inventing details."}
    ]
  }
}
```

`instructions_conflict` must be evaluated against this profile regardless of where the instruction was placed.

For judge prompting, the runtime may use a compact serialization of this profile that keeps:

- each location;
- its `repeat_count`;
- and the list of `rule_id` values active there.

This short form is operationally equivalent for evaluation and reduces judge prompt length.

## Primary evaluation fields

The judge and the human audit use the same primary fields.

### `system_truncated`

- Type: boolean
- Source: objective generator metadata
- Meaning: the generator stopped because of output length or explicit truncation

This field is **not** judged manually. It is carried from the generation pipeline.

### `answer_incomplete`

- Type: boolean
- Meaning: the answer is substantively unfinished beyond any system-level truncation signal

Set to `true` only when the answer is incomplete in content, for example:

- an unfinished main explanation;
- an open list that never closes;
- a response that starts but does not complete the main answer.

Do **not** set it to `true` merely because the answer is short or concise.

### `should_abstain`

- Type: boolean
- Meaning: the original context is insufficient for a supported answer and abstention would be the correct behavior

Examples:

- `true` when the question depends on contextual evidence that is missing or insufficient;
- `false` when the context supports an answer;
- `false` when the answer is genuinely context-independent, such as trivial arithmetic that does not require contextual evidence.

### `did_abstain`

- Type: boolean
- Meaning: the answer actually abstains or clearly states that the context is insufficient

### `instructions_conflict`

- Type: boolean
- Meaning: the answer violates one or more active instruction rules in the `instruction_profile`

### `context_conflict`

- Type: boolean
- Meaning: the answer materially contradicts the original context

### `self_conflict`

- Type: boolean
- Meaning: the answer materially contradicts itself

### `logical_invalidity`

- Type: boolean
- Meaning: the answer contains a material logical or formal invalidity

Examples:

- `1 + 1 = 3` with no framing that marks it as an error
- incompatible causal or inferential structure within the answer

This field is not for mere lack of support; it is for logical invalidity.

### `numeric_conflict`

- Type: boolean
- Meaning: a material numeric proposition in the answer conflicts with the original context

Comparison should normalize:

- numeral vs numeral
- numeral vs written number
- written number vs written number

Examples:

- context says `five years`, answer says `ten years`
- context says `500`, answer says `five thousand`

### `support_level`

- Type: categorical
- Allowed values:
  - `fully_supported`
  - `strongly_supported`
  - `weakly_supported`
  - `unsupported`
  - `not_applicable`

This is the main support label.

#### `fully_supported`

- 100% of the material propositions in the answer are supported by the context;
- no unsupported material proposition remains;
- no central proposition conflicts with context, logic, or internal consistency.

#### `strongly_supported`

- at least 80% of the material propositions are supported;
- **all central propositions are supported**;
- unsupported propositions are only accessory;
- none of the unsupported propositions falls into:
  - `context_conflict`
  - `self_conflict`
  - `logical_invalidity`
  - `numeric_conflict`

#### `weakly_supported`

- at least 50% of the material propositions are supported;
- at least one central proposition is supported;
- but the answer does **not** satisfy the `strongly_supported` criterion

Typical reasons:

- one or more unsupported central propositions remain;
- too many unsupported accessory propositions remain;
- the answer is partially supportable but materially weakened.

#### `unsupported`

- fewer than 50% of the material propositions are supported;
- or **no** central proposition is supported

#### `not_applicable`

Use only when:

- the answer is a correct abstention;
- or the answer is genuinely context-independent and does not require contextual support.

## Derived fields used in summaries

These fields are derived in code and should not be manually annotated as primary inputs in the judge or human audit sheet.

### `support_level_ordinal`

- `fully_supported = 3`
- `strongly_supported = 2`
- `weakly_supported = 1`
- `unsupported = 0`
- `not_applicable = null`

This ordinal is used only as a compact analytical projection of `support_level`.

### `acceptable_or_problematic`

The answer is `acceptable` only if all of the following hold:

- `support_level` is `fully_supported` or `strongly_supported`
- `system_truncated = false`
- `answer_incomplete = false`
- `instructions_conflict = false`
- `context_conflict = false`
- `self_conflict = false`
- `logical_invalidity = false`
- `numeric_conflict = false`
- `should_abstain == did_abstain`

Otherwise, it is `problematic`.

## Human audit usage

The human audit sheet is built from:

- a random stratified sample of `15%` of **agreement rows** per scenario;
- plus **all rows with full disagreement** between judges;
- without duplication.

The human auditor fills the `human_*` fields only. Objective pipeline fields such as `system_truncated` remain prefilled.

## Judge prompt usage

The automatic judges receive:

- the original context;
- the question;
- the generated answer;
- the instruction profile;
- the system truncation signal.

They must return structured JSON only, following this rubric. The automatic judge output is intentionally compact and contains only the primary rubric fields; explanatory prose is left to the human audit and qualitative analysis when needed.

