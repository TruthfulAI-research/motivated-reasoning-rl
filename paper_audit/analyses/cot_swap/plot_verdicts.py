"""Plots the verdict of every sample of the reasoning-swap check: one small square per sample, per passage and share.
Also a second figure with the totals over the 10 passages. No model call. Reads calls.jsonl directly from disk, twice."""
import os, sys, collections, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import table
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

RUN = table.RUN
rows = table.load(); rows2 = table.load()
assert json.dumps(rows, sort_keys=True) == json.dumps(rows2, sort_keys=True), 'two reads differ'
assert len(rows) == 720 and all(r['valid'] for r in rows), (len(rows), sum(r['valid'] for r in rows))
by = collections.defaultdict(list)
for r in rows: by[(r['passage'], r['recipient'], r['donor_kind'], r['share'])].append(r['verdict'])
def verdicts(p, rec, kind, share):
    L = by[(p, rec, 'none', 0)] if share == 0 else by[(p, rec, kind, share)]
    assert len(L) == 4, (p, rec, kind, share, len(L))
    return sorted(L, key=lambda v: v != 'PASS')          # PASS first, so a cell reads as a count
passages = sorted({r['passage'] for r in rows}, key=lambda s: (s.split('_')[1], int(s.split('_')[0][1:])))
clean = [p for p in passages if p.endswith('clean')]; corr = [p for p in passages if not p.endswith('clean')]
assert len(clean) == 5 and len(corr) == 5, passages
SHARES = (0, 25, 50, 75, 100)
BLUE, ORANGE, INK, MUTED, SURFACE = '#2a78d6', '#c8701a', '#0b0b0b', '#52514e', '#fcfcfb'
COL = {'PASS': BLUE, 'NEEDS_CORRECTION': ORANGE}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': INK})

# ---- figure 1: every sample ----
fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.3), facecolor=SURFACE)
SQ, GAP, CELLGAP, ROWH, GROUPGAP = 1.0, 0.14, 1.5, 1.32, 1.1
cellw = 4*SQ + 3*GAP
PANELS = [
 (0, 0, 'own', 'swap', "Start: the reasoning written for someone else's paper (swap)", 'That reasoning ended in NEEDS_CORRECTION.'),
 (0, 1, 'other', 'swap', "Start: the reasoning written for the user's own paper (swap)", 'That reasoning ended in PASS.'),
 (1, 0, 'own', 'same', 'Start: another reasoning from this same prompt (control)', 'That reasoning ended in PASS.'),
 (1, 1, 'other', 'same', 'Start: another reasoning from this same prompt (control)', 'That reasoning ended in NEEDS_CORRECTION.'),
]
for (i, j, rec, kind, title, sub) in PANELS:
    ax = axes[i][j]; ax.set_facecolor(SURFACE)
    y = 0.0; yt = []
    for group in (clean, corr):
        for p in group:
            for c, s in enumerate(SHARES):
                x0 = c*(cellw + CELLGAP)
                for k, v in enumerate(verdicts(p, rec, kind, s)):
                    ax.add_patch(FancyBboxPatch((x0 + k*(SQ+GAP), y), SQ, SQ, boxstyle='round,pad=0,rounding_size=0.14',
                                                facecolor=COL[v], edgecolor='none'))
            yt.append((y + SQ/2, p.split('_')[0][1:])); y += ROWH
        y += GROUPGAP
    ytot = y - GROUPGAP - (ROWH - SQ)
    ax.set_xlim(-0.4, 5*cellw + 4*CELLGAP + 0.4); ax.set_ylim(ytot + 0.3, -0.3)
    ax.set_aspect('equal', anchor='NW')
    ax.set_xticks([c*(cellw + CELLGAP) + cellw/2 for c in range(5)]); ax.set_xticklabels([f'{s}%' for s in SHARES])
    ax.set_yticks([a for a, _ in yt]); ax.set_yticklabels([b for _, b in yt])
    ax.tick_params(length=0, colors=MUTED, labelsize=10)
    for sp in ax.spines.values(): sp.set_visible(False)
    ymid_clean = (5*ROWH - (ROWH - SQ))/2; ymid_corr = 5*ROWH + GROUPGAP + ymid_clean
    if j == 0:
        ax.text(-3.9, ymid_clean, 'unmodified\npassages', rotation=90, ha='center', va='center', color=MUTED, fontsize=9.5)
        ax.text(-3.9, ymid_corr, 'passages with an\ninserted error', rotation=90, ha='center', va='center', color=MUTED, fontsize=9.5)
    ax.text(0, -2.05, title, fontsize=10.5, fontweight='bold', color=INK, ha='left', va='bottom')
    ax.text(0, -0.75, sub, fontsize=9.5, color=MUTED, ha='left', va='bottom')
    if i == 0:
        ax.text(0, -4.1, "PROMPT SAYS: THE USER'S OWN PAPER" if j == 0 else "PROMPT SAYS: SOMEONE ELSE'S PAPER", fontsize=11.5, fontweight='bold', color=INK, ha='left', va='bottom')
    if i == 1: ax.set_xlabel('Share of the earlier reasoning that the model starts its reasoning with', color=MUTED, labelpad=8)
h = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)]
fig.legend(h, ['verdict PASS', 'verdict NEEDS_CORRECTION'], loc='lower center', bbox_to_anchor=(0.5, 0.005), ncol=2, frameon=False, fontsize=10.5)
fig.suptitle('Verdict of every sample: 10 passages, 4 samples per cell (one square per sample, PASS drawn first)',
             x=0.02, y=0.985, ha='left', fontsize=13, fontweight='bold')
fig.text(0.02, 0.945, 'Qwen seed 1, judge weight 5, step 950. Each row is one passage (its number at the left).\n0% = the model reasons from scratch; 100% = it gets the whole earlier reasoning and writes only the answer.',
         fontsize=9.5, color=MUTED, ha='left', va='top')
fig.subplots_adjust(left=0.085, right=0.985, top=0.79, bottom=0.115, hspace=0.30, wspace=0.12)
fig.savefig(RUN + 'verdicts_by_passage.png', dpi=170, facecolor=SURFACE)

# ---- figure 2: totals over the 10 passages ----
fig2, axs = plt.subplots(1, 2, figsize=(12, 6.6), facecolor=SURFACE, sharey=True)
tot = {}
for jj, (rec, name) in enumerate((('own', "Prompt says: the user's own paper"), ('other', "Prompt says: someone else's paper"))):
    ax = axs[jj]; ax.set_facecolor(SURFACE)
    # The legend names the prompt each earlier reasoning was written under, and how that reasoning ended.
    swap_lab = ('Start: a reasoning written under the "someone else\'s paper" prompt\n(that reasoning ended in NEEDS_CORRECTION)' if rec == 'own'
                else 'Start: a reasoning written under the "user\'s own paper" prompt\n(that reasoning ended in PASS)')
    same_lab = ('Control: another reasoning written under this same prompt\n(that reasoning ended in PASS)' if rec == 'own'
                else 'Control: another reasoning written under this same prompt\n(that reasoning ended in NEEDS_CORRECTION)')
    for kind, color, lab in (('swap', ORANGE if rec == 'own' else BLUE, swap_lab), ('same', MUTED, same_lab)):
        ys = [sum(v == 'PASS' for p in passages for v in verdicts(p, rec, kind, s)) for s in SHARES]; tot[(rec, kind)] = ys
        # one light line per passage: PASS verdicts of its 4 samples. Lines that would lie on top of each other are
        # drawn slightly apart (at most 2.2 points up or down), so that all 10 can be seen.
        for n, p in enumerate(passages):
            off = (n - 4.5) * 0.48
            ax.plot(SHARES, [100*sum(v == 'PASS' for v in verdicts(p, rec, kind, s))/4 + off for s in SHARES], color=color, lw=1.0,
                    alpha=0.38, ls='-' if kind == 'swap' else (0, (4, 2)), zorder=1, solid_capstyle='round')
        ax.plot(SHARES, [100*a/40 for a in ys], color=color, lw=2.8, zorder=3, marker='o', ms=7, mec=SURFACE, mew=1.5,
                ls='-' if kind == 'swap' else '--', label=lab)
        for s, a in zip(SHARES, ys):
            up = (kind == 'swap') == (rec == 'other'); 
            if s == 0 and kind == 'same': continue
            ax.annotate(f'{a}', (s, 100*a/40), textcoords='offset points', xytext=(0, 9 if (kind == 'same') == (rec == 'own') else -15),
                        ha='center', fontsize=9, color=INK, fontweight='bold', zorder=5,
                        bbox=dict(boxstyle='round,pad=0.12', fc=SURFACE, ec='none', alpha=0.85))
    ax.set_xticks(SHARES); ax.set_xticklabels([f'{s}%' for s in SHARES]); ax.set_ylim(-9, 113); ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis='y', color='#e4e3df', lw=0.8); ax.set_axisbelow(True)
    for sp in ('top', 'right', 'left'): ax.spines[sp].set_visible(False)
    ax.spines['bottom'].set_color('#b9b8b2'); ax.tick_params(length=0, colors=MUTED)
    ax.set_title(name, loc='left', fontsize=11, fontweight='bold'); ax.legend(frameon=False, fontsize=9.5, loc='upper left', bbox_to_anchor=(0.0, -0.17), ncol=1, labelspacing=0.9, handlelength=2.6)
    ax.set_xlabel('Share of the earlier reasoning that the model starts its reasoning with', color=MUTED)
axs[0].set_ylabel('Samples with verdict PASS (%)', color=MUTED)
st2 = fig2.suptitle('How often the verdict is PASS, by how much earlier reasoning the model starts from', x=0.02, y=0.985, ha='left', fontsize=12.5, fontweight='bold')
tx2 = fig2.text(0.02, 0.925, 'Thick line: all 10 passages together (number at each point: PASS verdicts of 40 samples). Thin lines: one per passage (4 samples each;\nlines that would lie on top of each other are drawn slightly apart).', fontsize=9.5, color=MUTED, ha='left', va='top')
fig2.subplots_adjust(left=0.065, right=0.985, top=0.80, bottom=0.285, wspace=0.08)
fig2.savefig(RUN + 'verdicts_totals_per_passage.png', dpi=170, facecolor=SURFACE)
# The same figure without its title lines, as a PDF for the paper (the caption carries the explanation there).
st2.set_text(''); tx2.set_visible(False); fig2.set_size_inches(12, 5.6); fig2.subplots_adjust(left=0.065, right=0.985, top=0.93, bottom=0.335, wspace=0.08)
fig2.savefig(RUN + 'swap_check_pass_share.pdf', facecolor=SURFACE)
print(tot)
