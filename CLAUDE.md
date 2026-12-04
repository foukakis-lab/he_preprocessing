# he_preprocessing (branch `rewrite-v2`)

This branch is a step-by-step rebuild of the library, done by agents in small
steps that the owner reviews one at a time. Old code is `master` (`c0eda73`).

The orchestrating session, before doing anything:
1. Read `docs/rewrite/README.md` (rules, procedure, paths).
2. Read `docs/rewrite/progress.md` (what is done, what awaits review).
   Never read `progress-archive.md` whole; grep it.

Subagents skip this: they read only what their brief lists.

Rules in short:
- Never read, diff or show anything from branch `rewrite-v1`.
- Never touch real patient data (`.ndpi`, `.geojson`, derived tiles/outputs).
- Never push. Work on `rewrite-v2` only.
- Stop after each step and wait for the owner's review.

Subagents: launch `step-implementer` and `step-checker` (both Sonnet, defined
in `.claude/agents/`); `general-purpose` (also Sonnet) for anything else.
Use `opus` only after a Sonnet attempt has failed on the same task.
