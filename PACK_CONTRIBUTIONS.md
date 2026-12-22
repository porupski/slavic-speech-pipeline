# PACK_CONTRIBUTIONS · slavic-speech-pipeline

Entries that should strengthen `writing_code_reference_pack`. Append in real time when a correction lands, a decision earns a rule, or a pattern surfaces that generalizes. Ivan audits at session wrap-up. The fold-back ritual promotes approved entries into the pack.

Newest on top. Never rewrite old entries. A revision is a new entry that names the one it corrects.

## Format

```
## YYYY-MM-DD HH:MM · <one-line rule>
- **origin:** <file:line | log entry | commit SHA | bench observation>
- **rule:** <what the agent should do next time, one sentence>
- **scope:** `invariant` | `family-hardware` | `family-code` | `family-creative` | `this-project-only`
- **would-have-saved:** <one line — hours, a crash, a wrong number, a lost dataset>
- **folded:** `pending`   (becomes `pack@<sha>` after fold-back approves and Ivan commits)
```

## Scope tags

| Tag | Where it lands in the pack |
|---|---|
| `invariant` | `WORKFLOW_GUIDELINES.md` |
| `family-hardware` | `profiles/project-hardware/SKILL.md` or `references/*.md` |
| `family-code` | `profiles/project-code/SKILL.md` or `references/*.md` |
| `family-creative` | `profiles/project-creative/SKILL.md` or `references/*.md` |
| `this-project-only` | Stays here, does not fold back |

A friction-pattern entry also feeds `profiles/<family>/FRICTION.md`.

---

## 2026-12-22 13:42 · Handoff claims about chunk scope must be cross-checked against the authoritative plan
- **origin:** `LOG.md` 2026-12-22 13:42; handoff for Chunk 6 said "pack-fold-back work" but V2 of `ref_files/2026-12-17_ssp_cli_plan.md` locks Chunk 6 as `sspx download`.
- **rule:** When a handoff prompt names a chunk ("Chunk N is X"), open the authoritative plan file and confirm scope before writing or proposing any code. If the handoff and the plan disagree, trust the plan and flag the drift.
- **scope:** `invariant`
- **would-have-saved:** one agent cycle of off-plan work (seeding `PACK_CONTRIBUTIONS.md` as "Chunk 6" when the real Chunk 6 is a code wrapper around chapter-1 downloaders).
- **folded:** `pending`

## 2026-12-22 13:42 · Every chunked actionable plan gets saved to a dated ref file before execution
- **origin:** today's lose-the-plan incident; the 13-chunk ssp-cli plan was almost lost until Ivan dug it out of chat history and saved it to `ref_files/2026-12-17_ssp_cli_plan.md`.
- **rule:** Any plan with numbered, independently-executable chunks is saved to `ref_files/<YYYY-MM-DD>_<short_slug>.md` before any chunk starts. Later handoffs cite the ref file by path, not by paraphrase.
- **scope:** `invariant`
- **would-have-saved:** several hours of plan-recovery work; prevents silent drift between what the agent remembers of a plan and what the plan actually said.
- **folded:** `pending`

---
