# Claude Code `/model` picker

Claude Code's `/model` picker only shows routes whose id starts with `claude`
or `anthropic` — it filters everything else out, even though Switchyard's
`/v1/models` returns every route. This is a
[Claude Code rule](https://code.claude.com/docs/en/llm-gateway#model-selection),
not a Switchyard one.

## Auto-aliasing for the claude launcher

`switchyard launch claude` automatically exposes every registry id under a
`claude-` aliased name alongside the original (same chain object — alias only,
no duplicate Switchyard instance):

| YAML key | Also reachable as |
|---|---|
| `opus-ds` | `claude-opus-ds` |
| `aws/anthropic/bedrock-claude-opus-4-7` | `claude-aws/anthropic/bedrock-claude-opus-4-7` |
| `claude-opus-direct` | `opus-direct` (de-aliased) |

So you can spell each model either way:

```bash
switchyard launch claude --model opus-ds         # works
switchyard launch claude --model claude-opus-ds  # also works
```

`registered_models()[0]` (which becomes `ANTHROPIC_CUSTOM_MODEL_OPTION`) is
always the prefixed view, so the launcher's default selection passes Claude
Code's filter.

This aliasing applies to the **claude launcher only**. `switchyard launch
codex`, `switchyard launch openclaw`, and `switchyard serve` expose registry
ids verbatim.

## Prefixing in YAML

You can still write the prefix yourself if you prefer the names to match
exactly what shows up in `/model`:

```yaml
routes:
  claude-opus-ds:
    type: cascade
    ...
  claude-opus-direct:
    type: model
    ...
```

Either way works — the launcher's two-way alias normalizes both spellings.
