# CLAUDE.md — experiments/AIOutputFormat

This file is guidance for Claude only. It does not overlap with README.md (consumer-facing docs) or TODO.txt (the user's own task list) — do not duplicate content from either here.

## CodeScene

This folder's code is CodeScene project **AI_Experiments**; select it without asking.

Every code change passes the Code Health gate, in order:

1. After editing, run `code_health_review` on each changed source file.
2. Where Code Health dropped, refactor until the review shows no new findings, then confirm with `code_health_score` that each score is at or above its pre-change value (target 10.0).
3. Before each commit that includes code, stage exactly the files being committed and run `pre_commit_code_health_safeguard` on the repository root (`AI_Experiments`).

The gate is passed when the safeguard's `quality_gates` reads `passed` for those staged files; commit only then.

## Agent skills

### Issue tracker

Issues and specs live as GitHub issues in `satisfice/AI_Experiments`, managed via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Domain docs

Single-context layout: `CONTEXT.md` + `docs/adr/` at this folder's root. See `docs/agents/domain.md`.
