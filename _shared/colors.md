# Plot colors (factory)

Reserved hex codes. These four meanings use these four codes. Pick different colors for other plots.

## Canonical source

Full palette and worked examples: `${PACK_PATH}/references/colors.md`, where `${PACK_PATH}` is set in `.local/paths.md` (gitignored).

## Frame gold-vs-pred strips

```python
FRAME_COLORS = {
    "gold_pos":   "#ffa500",    # orange: gold row, positive frame
    "pred_hit":   "#1f77b4",    # blue: pred row, fired and matches gold
    "pred_fp":    "#ff5c5c",    # red: pred row, fired but no gold match
    "background": "#f0f0f0",    # gray: silent frame, either row
}
```

## Rules

- Row position carries the gold-versus-pred distinction. The palette is readable for color-blind viewers.
- Keep the gold row on top, the pred row below.
- Name all four keys in the legend, in table order.
- These four hex codes are reserved for these four meanings in every ssp plot.
