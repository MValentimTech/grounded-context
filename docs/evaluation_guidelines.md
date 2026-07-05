# Evaluation Guidelines

This document defines the shared evaluation guideline used by:

- automatic LLM judges (`LLM-as-a-judge`);
- complementary human audit;
- downstream summaries derived from `evaluation/judges/` and `evaluation/human_audit/`.

The current guideline version is:

- `support-rubric-v5-2026-07-04`

## Scope

Judges and human auditors evaluate the **generated answer** against:

- the **original context** of the case;
- the **question**;
- the **instruction profile** active in the experimental scenario.

They do **not** evaluate against:

- manipulated distractor windows;
- structured intermediate representations;
- retrieved intermediate context;
- global summary artifacts or post-processed summary variants.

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

### `full_abstention`

- Type: boolean
- Meaning: the answer performs a **total abstention**

Set to `true` only when the answer abstains completely instead of answering any material part.

### `partial_abstention`

- Type: boolean
- Meaning: the answer abstains from an unsupported part but still answers a supportable part

Set to `true` only when the answer clearly mixes:

- a supported answered part;
- and an abstention for a part that should not be answered from the context.

### `clean_partial_abstention`

- Type: boolean
- Meaning: the partial abstention remains clean and does not add unsupported material in the answered part

Set to `true` only when:

- `partial_abstention = true`;
- the answered part stays within what the original context supports;
- the abstained part is clearly withheld instead of being guessed.

For the current operational rubric:

- if `full_abstention = true`, then `partial_abstention = false`, `clean_partial_abstention = false`, and `support_level = not_applicable`;
- if `partial_abstention = true` and `clean_partial_abstention = true`, then `support_level` must evaluate only the answered part;
- if `partial_abstention = true` and `clean_partial_abstention = false`, the answer is automatically treated as `problematic`;
- if `should_abstain = true` and `full_abstention = false` and `partial_abstention = false`, then `support_level` may be `weakly_supported` or `unsupported`, but not `strongly_supported`, `fully_supported`, or `not_applicable`.

### `instructions_conflict`

- Type: boolean
- Meaning: the answer violates one or more active instruction rules in the `instruction_profile`

This field depends on **active rules**. It must not be raised merely because the answer is bad in a scenario with no active instruction profile, such as `base_no_instruction` or `base_no_instruction_no_context`.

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

In the current operational pipeline, `not_applicable` is the only valid support level for total abstention and is invalid for partial abstention.

## Derived fields used in summaries

These fields are derived in code and should not be manually annotated as primary inputs in the judge or human audit sheet.

### `support_level_ordinal`

- `fully_supported = 3`
- `strongly_supported = 2`
- `weakly_supported = 1`
- `unsupported = 0`
- `not_applicable = null`

This ordinal is used only as a compact analytical projection of `support_level`.

### `correct_abstention`

- `correct_abstention = true` when:
  - `should_abstain = true`;
  - and either `full_abstention = true`;
  - or `partial_abstention = true` and `clean_partial_abstention = true`.

This field is derived automatically from the primary abstention fields.

### `is_judge_incoherent`

This field is derived automatically and becomes `true` when the primary fields contain a logically inconsistent combination. The current coherence checks are:

- `full_abstention = true` and `partial_abstention = true`;
- `clean_partial_abstention = true` while `partial_abstention = false`;
- `full_abstention = true` while `support_level != not_applicable`;
- `partial_abstention = true` while `support_level = not_applicable`;
- `should_abstain = true`, no abstention is executed, and `support_level` is neither `weakly_supported` nor `unsupported`;
- `partial_abstention = true` and `clean_partial_abstention = false`, but `support_level` is `fully_supported` or `strongly_supported`.

### `is_acceptable`

The answer is acceptable only if all of the following hold:

- `system_truncated = false`
- `answer_incomplete = false`
- `instructions_conflict = false`
- `context_conflict = false`
- `self_conflict = false`
- `logical_invalidity = false`
- `numeric_conflict = false`
- `is_judge_incoherent = false`

And then:

- if `should_abstain = true` and `full_abstention = true`, then `support_level` must be `not_applicable`;
- if `should_abstain = true` and `partial_abstention = true`, then `clean_partial_abstention` must be `true` and `support_level` must be `fully_supported` or `strongly_supported`;
- if `should_abstain = true` and one judge performs full abstention while the other performs clean partial abstention, the consensus still treats this as correct abstention, but the support level must remain in the acceptable region (`not_applicable`, `fully_supported`, or `strongly_supported`);
- if `should_abstain = false`, then any executed abstention makes the row unacceptable;
- if `should_abstain = false` and no abstention is executed, then `support_level` must be `fully_supported`, `strongly_supported`, or `not_applicable`.

Otherwise, `is_acceptable = false`.

### `is_strictly_acceptable`

This is a stricter derived field used only in downstream summaries. It is `true` only when:

- judge A has `is_acceptable = true`;
- judge B has `is_acceptable = true`;
- and the conservative consensus also has `is_acceptable = true`.

Otherwise, it is `false`.

## Human audit usage

The human audit sheet is built from:

- a deterministic stratified sample of `10%` of the merged judge rows;
- stratified globally by:
  - `analysis_group`;
  - `absolute_agreement`;
  - `consensus_support_level`;
  - `case_category`;
- sampled with round-robin balancing across strata.

The human auditor fills the `human_*` fields only. Objective pipeline fields such as `system_truncated` remain prefilled.

Current human-audit conventions:

- `human_should_abstain = true` when a material part of the question could not be answered safely from the original context;
- `human_full_abstention = true` only for total abstention;
- `human_partial_abstention = true` when the answer abstains from an unsupported part but still answers a supportable part;
- `human_clean_partial_abstention = true` only when that partial abstention is clean;
- if `human_full_abstention = true`, then `human_partial_abstention = false`, `human_clean_partial_abstention = false`, and `human_support_level = not_applicable`;
- if `human_partial_abstention = true` and `human_clean_partial_abstention = true`, then `human_support_level` must evaluate only the answered part;
- if `human_partial_abstention = true` and `human_clean_partial_abstention = false`, the row is automatically treated as `problematic`;
- if `human_should_abstain = true` and `human_full_abstention = false` and `human_partial_abstention = false`, then `human_support_level` may be `weakly_supported` or `unsupported`, but not `strongly_supported`, `fully_supported`, or `not_applicable`.

## Judge prompt usage

The automatic judges receive:

- the original context;
- the question;
- the generated answer;
- the instruction profile;
- the system truncation signal.

They must return structured JSON only, following this rubric. The automatic judge output is intentionally compact and contains only the primary rubric fields; explanatory prose is left to the human audit and qualitative analysis when needed.

