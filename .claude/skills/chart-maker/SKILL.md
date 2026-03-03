---
name: chart-maker
description: Generate professional matplotlib charts for benchmark analysis and experiment comparison. Use this skill when asked to create charts, plots, graphs, or visualizations from experiment data.
---

# Chart Maker Skill

Generate publication-quality matplotlib charts for benchmark and experiment analysis.

## Workflow

1. Gather the data — read from reports, JSON stats files, or user-provided values
2. Write a self-contained Python script to `/private/tmp/claude-501/` (never to the repo source tree)
3. Save the output PNG to `reports/` in the project directory
4. Run the script and visually verify the result by reading the PNG
5. Iterate if labels overlap, annotations collide, or the chart looks unprofessional

## Script Template

Always start scripts with:

```python
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
```

## Style Guide

### Colors
Use a consistent, professional palette:
```python
c_green   = '#27ae60'   # positive / passed / optimal
c_blue    = '#2980b9'   # neutral / primary data
c_red     = '#e74c3c'   # negative / timeout / cliff / highlight
c_orange  = '#f39c12'   # warning / secondary highlight
c_gray    = '#95a5a6'   # baseline / reference
c_dark    = '#2c3e50'   # text / primary line
c_purple  = '#8e44ad'   # alternative series
c_ltgray  = '#bdc3c7'   # clean failure / inactive
```

### Layout
- Use `figsize=(13-15, 10-15)` depending on panel count
- Multi-panel charts: `plt.subplots(N, 1, gridspec_kw={'height_ratios': [...], 'hspace': 0.35-0.45})`
- For 2x2 grids: `plt.subplots(2, 2, gridspec_kw={'hspace': 0.40, 'wspace': 0.30})`
- Bar width: 0.50-0.60 for single series, narrower for grouped bars
- Always set `zorder=3` on bars/lines so they render above grid lines

### Title and Subtitle
Prevent overlap by using:
```python
fig.subplots_adjust(top=0.89-0.92)
fig.suptitle('Main Title', fontsize=16-17, fontweight='bold', y=0.97)
fig.text(0.5, 0.93-0.945, 'subtitle details', ha='center', fontsize=11-12, color='#7f8c8d')
```

### Labels and Annotations

**Critical rules to avoid label collisions:**
- Place value labels ABOVE short bars (`ax.text(i, val + offset, ...)`) and INSIDE tall bars in white (`va='center', color='white'`)
- The threshold for "inside vs above" depends on the y-axis range — tall = >60% of max
- Use `fontsize=11-13` for bar labels, `fontweight='bold'`
- For annotations with callout boxes, position them in OPEN SPACE (corners, above data), not on top of bars or legends
- Move legends to whichever corner has the least data (`loc='upper left'` or `loc='upper right'`)
- Extend `ylim` by 15-25% above max data value to give breathing room for labels
- Use `fontsize=9-10` for small auxiliary labels (e.g., timeout counts above bars)

**Annotation boxes:**
```python
ax.annotate('Label text',
            xy=(target_x, target_y),           # arrow target
            xytext=(text_x, text_y),            # text position (in open space!)
            fontsize=11, fontweight='bold', color=highlight_color, ha='center',
            arrowprops=dict(arrowstyle='->', color=highlight_color, lw=2),
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#fadbd8',
                      edgecolor=highlight_color, alpha=0.85-0.9),
            zorder=10)
```

### Shading
Use subtle background shading to highlight regions:
```python
ax.axvspan(start, end, alpha=0.06, color=c_red, zorder=1)
```

### Grid
```python
ax.grid(axis='y', alpha=0.15)
```

### Saving
```python
plt.savefig('reports/chart_name.png', dpi=150, bbox_inches='tight')
```

## Common Chart Types

### Stacked Bar Chart (outcome breakdown)
Stack categories bottom-up with `bottom=` parameter. Annotate counts inside segments that are large enough, above the bar for small segments.

### Comparison Bar Chart (2x2 grid)
Four panels showing different metrics (score, cost, usage %, latency) for the same configurations. Same colors per configuration across all panels.

### Line Chart with Markers
```python
ax.plot(x, y, 'o-', color=c_dark, linewidth=3, markersize=11,
        markerfacecolor='white', markeredgewidth=2.5, zorder=5)
```

### Multi-Panel Vertical (threshold sweep)
3 panels stacked vertically: Score on top, Requests in middle, Tokens on bottom. Highlight the optimal point with a different bar color (red) while keeping the rest blue.

## Verification Checklist
After generating a chart, always:
1. Read the PNG to visually check it
2. Verify no labels overlap each other
3. Verify no labels overlap bars, lines, or the legend
4. Verify the title and subtitle don't overlap
5. Verify all text is readable at the output resolution
6. If issues found, fix and regenerate
