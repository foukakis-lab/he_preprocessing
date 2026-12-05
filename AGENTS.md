# he_preprocessing rewrite

Before any rewrite work, locate the main checkout with `git worktree list`
and read its `docs/rewrite/README.md`, `docs/rewrite/progress.md`, and the
relevant entry in `docs/rewrite/steps.md`. The notebook is a separate local Git
repository and is only present in the main checkout. Use its owner decisions and
live Git state to identify the active step. The short workflow is in
`docs/rewrite/HANDOFF.md`.

That startup reading is for the controlling session only. Delegated agents and
separate checker sessions skip it and read only what their brief lists; a
checker never opens `progress.md`, `progress-archive.md`, `HANDOFF.md`, or
implementer reports and earlier reviews.

- Work locally on `rewrite-v2` and its assigned step worktree. Never inspect
  `rewrite-v1`, push, access real patient data or `HE_REAL_REFERENCE_DIR`, or
  inspect paths outside the repo without the owner's permission. The notebook
  lists the approved public-sample exception.
- When Codex is assigned a rewrite step, explicitly delegate implementation to
  `step-implementer` in `.worktrees/<step>`. Use a fresh, read-only Codex CLI
  session for the independent `step-checker` review, as described in the
  handoff. Use GPT-6.2 Sol for routine roles and GPT-6.2 Astra where the model
  policy in `progress.md` calls for the stronger role.
- Resume an active handoff using the same worktree and current diff. After a
  checker pass, transfer only the reviewed patch to the main checkout, set the
  step to `awaiting review`, and stop. Commit only after the owner approves.
  Leave the choice to start a new step with the owner.
