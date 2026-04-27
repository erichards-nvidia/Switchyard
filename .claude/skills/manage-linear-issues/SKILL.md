---
name: manage-linear-issues
description: Write, update, and close Linear issues so the tracker stays the source of truth. Use this skill when asked to file a Linear ticket, update an issue, comment with code-change context, mark issues complete, or summarize recent activity (daily/weekly digests, project status).
---

# Manage Linear Issues

Linear is the source of truth for AIRE Switchyard work. This skill is a checklist for keeping it that way: rich descriptions on creation, evidence-bearing comments on every meaningful code change, prompt status transitions, and clean summaries.

The manager's standing guidance:

> PLEASE fill in the content of the issues. It's never been easier than it is today with coding agents. Use Claude Code, Codex, or any other tool to help you. Otherwise it's garbage in <> garbage out. There will be a lot fewer questions if Linear can be our source of truth and we can easily summarize what has changed in the last day or week. With coding agents, there is no excuse for not doing this. Code changes -> Issue updates -> Project summaries can all be automated.

If a ticket is empty, terse, or its status doesn't match the code, fix it as part of the current task — don't leave it for "later."

## Tools used

The Linear MCP server is the only required surface. Pull schemas via `ToolSearch` if not already loaded:

```
mcp__linear-server__list_issues
mcp__linear-server__get_issue
mcp__linear-server__save_issue
mcp__linear-server__save_comment
mcp__linear-server__list_comments
mcp__linear-server__list_issue_statuses
mcp__linear-server__list_projects
mcp__linear-server__get_project
mcp__linear-server__save_initiative
mcp__linear-server__list_initiatives
mcp__linear-server__list_users
mcp__linear-server__get_user
```

For evidence, also use `git log`, `git show`, `git diff`, and `gh pr view` via Bash. Never invent commit SHAs — always verify with `git log` first.

## Workflows

### A. File a new issue

Empty descriptions are the failure mode the manager called out. Always write a description, even for "small" tickets. Prefer over-explaining the *why* over over-explaining the *what*.

**Required fields**

- `title` — short, imperative, no leading "Add" / "Fix" if the project already implies it. Under 80 chars.
- `team` — usually `"AIRE Switchyard"` for this repo.
- `description` — Markdown, with the headings below. **Pass real newlines, not `\n` escape sequences** (the Linear MCP server rejects escaped strings).
- `assignee` — `"me"` or a teammate's name/email. Never leave unassigned for active work.
- `project` — the engineering project this rolls up to (e.g. `"V2 Refactor"`).
- `priority` — `1` (Urgent) … `4` (Low). Default to `3` (Normal) for routine work.

**Optional but encouraged**

- `milestone` — when the project has them (e.g. `"V2 Parity"`).
- `parentId` — for sub-issues of an epic.
- `labels` — when team conventions exist.
- `estimate` — story points, if your team uses them.
- `links` — design docs, related PRs, dashboards.

**Description template**

Not every ticket needs every section, but use the structure as a checklist — silently dropping a section is fine; silently leaving the description empty is not.

```markdown
## Overview

One paragraph: what is being built/changed/fixed and why this matters now. Name the user-visible behaviour or business outcome, not the implementation.

## Scope

- Bullet the concrete work items.
- Reference exact paths (`nemo_switchyard/foundation/...`) when the change is localized.
- Call out what's explicitly **out of scope** if there's a risk of scope creep.

## Acceptance criteria

- Verifiable bullets — "tests pass," "endpoint returns 200 with X header," "CI green on Y."
- If a behavior change is observable, name the way to observe it (a `curl`, a benchmark, a log line).

## Testing

How will you (or a reviewer) prove it works? Unit tests under `tests/...`, integration tests, manual repro steps, benchmark deltas.

## Dependencies / blocked by

Other tickets, external services, decisions still pending. Skip if none.

## References

- Design doc paths in this repo (`docs/V2_REFACTOR.md`, `docs/STRONG_TYPES.md`).
- Related Linear issues, PRs, Slack threads.
```

For bug tickets, swap the first three sections for:

```markdown
## Symptom

What does the user see? Include a stack trace, error message, or screenshot if you have one.

## Reproduction

Minimum steps to reproduce. Branch, command, expected vs. actual.

## Hypothesis / root cause

Best current guess. Update with `## Root cause` once known.

## Fix plan

What you intend to change.
```

### B. Comment on an issue when code lands

Every commit, MR, or significant push that relates to a Linear issue should produce a comment on that issue. The comment is the **bridge from git to Linear** — without it, summarizing weekly progress requires reading the diff.

**Comment template (code change)**

```markdown
{One-sentence headline of what shipped.}

**Changes**

- `path/to/file.py` — what changed and why.
- `tests/test_thing.py` — what's covered.

**Commits**

- `<sha>` — `<commit subject>`
- `<sha>` — `<commit subject>`

**Status**

What's left, if anything. If this closes the ticket, say "Closing." and transition the status (workflow C below).
```

Always verify SHAs with `git log --oneline -- <path>` before pasting them. Use the short SHA (7 chars) — Linear renders them, and they're stable enough for cross-reference.

For PRs, link the MR/PR URL on its own line above the changes block:

```markdown
MR: https://gitlab-master.nvidia.com/aire/agents/nemo-switchyard/-/merge_requests/<n>
```

### C. Transition status — match Linear to reality

When you finish a task, **change the status in the same turn you post the closing comment.** A merged PR with the ticket still in `Todo` is the exact "garbage in" the manager flagged.

The team statuses (look up IDs once with `list_issue_statuses` and reuse):

| State | Use when |
|-------|----------|
| `Triage` | Brand-new, no one has decided priority/assignee yet. |
| `Backlog` | Accepted but not scheduled. |
| `Todo` | Scheduled, not started. |
| `In Progress` | Actively being worked on by the assignee. Move here as soon as you push a feature branch or open a draft MR. |
| `In Review` | Code is up for review (MR open + non-draft). |
| `Done` | Merged AND verified. Don't move to Done just because the MR merged — verify the code actually does the thing. |
| `Canceled` | Won't be done. Leave a comment explaining why. |
| `Duplicate` | Use the `duplicateOf` field on `save_issue` so Linear renders the link. |

Pass the status name or ID to `save_issue.state`. The MCP accepts the name verbatim (`"Done"`).

### D. Mark a ticket complete with evidence

When closing as Done, the comment should make a reviewer's life easy. Cite **files, commits, and tests** so they can spot-check without grepping.

**Closing-comment template**

```markdown
Done — landed on `main` (or `<branch>` if not yet merged).

**Implementation**

- `<file path>` — `<class/function>` does <what>.
- ... (one bullet per non-trivial file)

**Tests**

- `tests/<file>::<test>` — covers <case>.
- ... or "no test added because <reason>" — be explicit.

**Commits**

- `<sha>` `<subject>`
- ...

**Verification**

How you confirmed it works (CI run link, manual repro, benchmark output).
```

Then `save_issue(id=..., state="Done")` in the same turn. If you can't verify yet (e.g. waiting on CI), move to `In Review` instead and come back.

### E. Audit a project / list of tickets

When asked things like *"look at all my tickets and mark complete the ones that are done"*:

1. `list_issues(assignee="me", project="<name>", limit=100)` — get the slice.
2. For each, decide: implementation present? tests present? CI green?
3. **Verify in the repo before claiming Done.** Search for the strategy/class name. Check the file exists. Run the test if quick.
4. Post the closing-comment template above, then transition state.
5. For tickets that are *not* done, leave them alone — don't pad them with empty progress comments.

Never mark a ticket Done just because related work happened. The manager wants Linear to mirror reality; partial migrations stay open.

### F. Summarize recent activity

For "what's changed in the last day/week" asks:

1. `list_issues(updatedAt="-P1D"|"-P7D", team="AIRE Switchyard", limit=100, orderBy="updatedAt")` — Linear-side activity.
2. `git log --since="1 week ago" --oneline` — repo-side activity.
3. Cross-reference: every meaningful commit should map to an issue (use commit subject keywords or branch names like `linj/switch-57-...`).
4. Surface mismatches: **commits with no linked issue** and **issues that moved to Done with no closing comment**. These are the gaps the manager wants closed.

Output format:

```markdown
# AIRE Switchyard activity — <date range>

## Done
- **SWITCH-57** Phase 4g: Migrate stats tracking to V2 — closed 2026-04-27. Commits: ec29e9b, 08604cb, c035837.

## In progress
- **SWITCH-48** Migrate foundation/ to public repo — assignee: Lin Jia. Last update: 2026-04-24.

## Newly filed
- **SWITCH-NN** ... (one line each)

## Gaps
- 3 commits on `main` reference no Linear issue: <sha> <subject>, ...
- SWITCH-XX moved to Done with no closing comment.
```

## Quality bar

When you finish using this skill, the issue(s) you touched should pass this checklist:

- [ ] Title is imperative and under 80 chars.
- [ ] Description has at least Overview + Scope + Acceptance criteria. (Bug tickets: Symptom + Reproduction + Fix plan.)
- [ ] Assignee is set.
- [ ] Status matches reality (no "Todo" tickets with merged MRs).
- [ ] Every recent code change is reflected in a comment that names files + commits.
- [ ] If closed: closing comment has Implementation + Tests + Commits + Verification sections.

If any box is unchecked, fix it before reporting the task done.

## MCP-specific gotchas

- **No escape sequences in body/description.** Pass real `\n` newlines, not the literal `\n` characters. The server forwards strings verbatim and `\n` will render as `\n` in the UI.
- **`save_issue` is upsert.** Pass `id` to update an existing issue; omit to create. Don't accidentally create a duplicate by forgetting the id.
- **`assignee` is the field name** — not `assigneeId`. Accepts a user ID, name, email, or `"me"`.
- **Relations are append-only.** `blockedBy`, `blocks`, `relatedTo`, `links` add to the existing set; use the matching `removeBlockedBy` / `removeBlocks` / `removeRelatedTo` to drop. There's no `setBlockedBy` — read first if you need full control.
- **Linear search is title/description only.** When looking for a ticket by topic, also try `list_issues(project=..., limit=100)` and filter client-side.
- **Status name is enough.** You don't need the GUID; `state="Done"` works. Looking up the status list once per session is still useful for the canonical name spellings.

## When NOT to use this skill

- One-off questions like "what's SWITCH-57's status?" — just call `get_issue` directly.
- Editing comments unrelated to a code change (e.g. asking a clarifying question on someone else's ticket).
- Anything in a different team's tracker (Jira, GitHub Issues) — this skill is Linear-specific.
