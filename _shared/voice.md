# Voice (factory)

All shipped prose follows ASD-STE100 Simplified Technical English. This covers READMEs, docstrings, notebook markdown, CLI help text, tool stdout, and log messages. Do not announce the rule in the output.

## Canonical sources

Pointers resolve against `${PACK_PATH}` set in `.local/paths.md` (gitignored). See `.local/paths.md.example`.

- ASD-STE100 reference: `${PACK_PATH}/references/ASD-STE100_reference.md`.
- Voice overlay: `${PACK_PATH}/references/PROSE_STYLE_reference.md`.

## Shortlist

- Sentence length: procedural under 20 words, descriptive under 25 words.
- Active voice, simple present or simple past. No perfect, no progressive.
- Imperative for instructions.
- No "we", "us", "our", "let's", "you", "your" in descriptive prose. Use "the user" or the imperative. Refer to software by name.
- No contractions.
- No "e.g.", "i.e.", "etc." Use "for example", "that is".
- One instruction per sentence in a procedure.
- No em-dashes, no semicolons. Parentheses are allowed for short asides.

## Register map

| Register | Where | Rules |
|---|---|---|
| Shipped technical | README, docstrings, CLI help, tool output | STE100 strict. |
| Blog / explainer | Public write-ups | STE100 vocab and length, first person allowed. |
| Paper | Journal or conference drafts | Journal norms. STE100 as a tiebreaker. |
