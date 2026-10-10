---
name: session-hygiene
description: Keep OpenCode sessions small and well-scoped to avoid context limits — inventory sessions, prune only redundant bulk (no information lost), split multi-topic sessions, and enforce the session-title convention.
license: MIT
compatibility: opencode
metadata:
  audience: maintainers
  scope: session store
---

# Session hygiene (avoid context limits)

Use when sessions grow long, when the context window bites, or when asked to prune, tidy, rename,
or split sessions in the current project.

## Hard rule

Never edit the session store by hand. `~/.local/share/opencode/opencode.db`, tables `session_v2`
and `session_message`, must be managed through OpenCode itself. A one-off "prune" script that
rewrote `session_message.data` dropped the required `model` field and made every session open empty;
recovering it required re-adding `model` from `session_v2.model` and `VACUUM`.

## Inventory

- List: `opencode session list` (top-level sessions, current project, newest first).
- Size/tokens per session, read-only:

  ```bash
  sqlite3 "file:$HOME/.local/share/opencode/opencode.db?mode=ro" \
    "select count(*) msgs, session_id from session_message group by session_id order by msgs desc;"
  ```

  Or copy the DB to a temp dir and query the copy (never write the live DB while the service runs).

## Decide per session

- **Multi-topic -> split.** A title listing several unrelated things, or a session that drifted
  between subjects, marks a "meaning gap": the natural place to start a new session so each stays
  under the context window.
- **Long -> spill.** High message count or token total: carry the next topic in a new session
  rather than growing one huge session.
- **Rubbish -> prune.** Only redundant bulk (repeated large tool output); never content, never by
  hand.

## Session titles

Convention: `type(things): short sentence covering all items (several words)` with `type` one of
`feat`, `fix`, `tune`, `refactor`, `docs`, `chore`. Real examples from this repository:

- `chore(pltools): legends, labels, grids, and paper figures`
- `refactor(io): moments filenames, save_time writer, fsutils, and config`
- `feat(sf): surface hopping (FSSH/MASH) and sh.py rename`
- `docs(repo): README, AGENTS, commits, and open items`

Rename with the OpenCode session-rename tool (or the TUI); keep the session id stable.

## Pruning

- Rely on `compaction` in the project `opencode.json` (`keep.tokens`, `buffer`). V2 is
  checkpoint-based and ignores the V1 `prune` / `tail_turns` fields.
- "No information lost" means dropping only duplicated tool-output bulk, never decisions or
  findings.

## Splitting

- `opencode session export <id>` then `opencode session import` to carry a topically-scoped subset
  into a new session; title each part by the convention above.
- Prefer starting a fresh session for a new topic over extending a large one, so no single session
  drifts toward the context limit.
