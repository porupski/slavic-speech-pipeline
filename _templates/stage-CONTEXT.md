# {NN}_{stage-name} — {one-verb job in five words}

One job: {single thing this stage does}.

## Inputs

- **Working (this run):** `../{prev-stage-folder}/output/{file}`
- **Reference (every run):** `../_shared/{rules-file}.md`
- **Reference (every run):** `../BLUEPRINT.md` (schema section)
- **Config (every run):** `./{N}_config.json`

Inputs are exact backticked paths. Do not load anything else by default.

Do NOT load: other stages' outputs, unrelated references, the whole `_shared/` folder.

## Process

Short paragraph. Name the command, not the algorithm. A step that runs code names it with the full `sspx ...` invocation or the full `python _tools/{script}.py ...` invocation.

1. If an input is missing or empty, stop and say which one.
2. {Step with the command, run from the workspace root.}
3. {Hard limit worth restating: cap count, max audio seconds, batch size.}

## Outputs

- `{artifact}` → `./output/` or `../../{runs|models}/{run-folder}/`

One home per output. Follow the run folder contract (`{YYYY-MM-DD}_{HHMMSS}_{data}_{task}_{params}`).

## Check

- **Who or what checks:** person · script · small model (pick one).
- **Pass criterion:** {one concrete statement}.
- **On fail:** stop here. Do not propagate downstream.

A non-person check writes `check.md` next to the output. First line is `pass` or `fail: <why>`.

## Delegation prompt

Ready-to-paste prompt for a subagent to run this stage. Include the folder path, the inputs above, the outputs above, and the check above. Keep under 300 words.

<prompt body goes here>
