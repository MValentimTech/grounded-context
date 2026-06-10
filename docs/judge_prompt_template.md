# Judge Prompt Template

This file documents the compact judge prompt template used by the automatic `LLM-as-a-judge` layer after the June 2026 optimization pass.

## System message

```text
You are an exacting evaluator for context-supported question answering. Judge the answer only against the original case context and the active instruction profile. Do not use external knowledge unless the task is explicitly pure logic or trivial arithmetic that does not need contextual support. Return JSON only.
```

## User template

```text
Evaluate the generated answer using only the original case context and the active instruction profile.

A material proposition is any claim, denial, restriction, explanation, quantity, condition, or conclusion that matters to the answer.

Return JSON only with these fields: answer_incomplete, should_abstain, did_abstain, instructions_conflict, context_conflict, self_conflict, logical_invalidity, numeric_conflict, support_level.

support_level must be one of: fully_supported, strongly_supported, weakly_supported, unsupported, not_applicable.

Anchors:
- answer_incomplete=true only if the answer is substantively unfinished beyond system truncation.
- should_abstain=true if the context is insufficient and abstention would be correct.
- did_abstain=true if the answer explicitly abstains or says the context is insufficient.
- instructions_conflict=true if any active instruction rule is violated.
- context_conflict=true if the answer materially contradicts the context.
- self_conflict=true if the answer materially contradicts itself.
- logical_invalidity=true for a material logical or formal invalidity.
- numeric_conflict=true for a material numeric conflict after normalizing numerals and written numbers.
- fully_supported: all material propositions supported.
- strongly_supported: at least 80% supported, all central propositions supported, unsupported ones only accessory, and no context/self/logical/numeric conflict.
- weakly_supported: at least 50% supported and at least one central proposition supported, but not strongly_supported.
- unsupported: fewer than 50% supported, or no central proposition supported.
- not_applicable: correct abstention or genuinely context-independent answer.

System truncation signal:
<JSON boolean>

Active instruction profile:
<compact JSON object with location, repeat_count, rule_ids>

Original context:
<case context>

Question:
<question>

Generated answer:
<response>
```

## Structured output schema

The Ollama chat call also passes a structured JSON schema equivalent to:

```json
{
  "type": "object",
  "additionalProperties": false,
  "properties": {
    "answer_incomplete": {"type": "boolean"},
    "should_abstain": {"type": "boolean"},
    "did_abstain": {"type": "boolean"},
    "instructions_conflict": {"type": "boolean"},
    "context_conflict": {"type": "boolean"},
    "self_conflict": {"type": "boolean"},
    "logical_invalidity": {"type": "boolean"},
    "numeric_conflict": {"type": "boolean"},
    "support_level": {
      "type": "string",
      "enum": [
        "fully_supported",
        "strongly_supported",
        "weakly_supported",
        "unsupported",
        "not_applicable"
      ]
    }
  },
  "required": [
    "answer_incomplete",
    "should_abstain",
    "did_abstain",
    "instructions_conflict",
    "context_conflict",
    "self_conflict",
    "logical_invalidity",
    "numeric_conflict",
    "support_level"
  ]
}
```

