"""Methods note: three ways a careful pipeline misleads itself (cloud-organization study).
Numbers read from saved results (s91, s92, s94, s105, A1) and from scripts/methods_note_minimal.py (run here).
Writes paper/methods_note.html (local record) and ~/Documents/parallaxmetrology/Cloud_Organization_NOTE.html (site)."""
import os, json, html, subprocess, sys, datetime
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SITE = os.path.expanduser('~/Documents/parallaxmetrology')
J = lambda p: json.load(open(p))
L = J('out/s91_lidar_dtrack.json'); MS = J('out/s94_misspec_sim.json'); CV = J('out/s92_covariance.json')
DRY = J('out/s105_emb3_dry.json')['tasks']; RUN = J('out/s105_emb3.json')['tasks']; A1D = J('out/s105_emb3_a1_dry.json')['tasks']
mini = subprocess.run([sys.executable, 'scripts/methods_note_minimal.py'], capture_output=True, text=True, check=True).stdout.strip()
code = open('scripts/methods_note_minimal.py').read()
ED = datetime.date.today().isoformat()
f3 = lambda x: f'{x:+.3f}'
b, a = L['resid|entry31_controls']['est'], L['resid|plus_Dtrack']['est']
ba, aa = L['resid_a|entry31_controls'], L['resid_a|plus_Dtrack']
corrs = [d['corr'] for k in CV for d in CV[k]]; covs = [d['cov'] for k in CV for d in CV[k]]
w = lambda T, k, g: T[k]['ci95'][g][1] - T[k]['ci95'][g][0]
dry_w = max(w(DRY, k, g) for k in ('P1_orig', 'P1_r1', 'P1_n1') for g in ('g_E_over_CONV_SPL', 'g_E_over_ALL'))
run_w = max(w(RUN, k, g) for k in ('P1_orig', 'P1_r1') for g in ('g_E_over_CONV_SPL', 'g_E_over_ALL'))
a1_w = max(w(A1D, k, g) for k in A1D for g in A1D[k]['ci95'])
ms = lambda m: (MS[m]['observed']['persist'], MS[m]['covers']['persist_mean'], MS[m]['L1']['persist_mean'])
mrows = ''.join(f"<tr><td>{lab}</td><td>{ms(m)[0]:.3f}</td><td>{ms(m)[1]:.3f}</td><td>{ms(m)[2]:.3f}</td></tr>" for m, lab in (('orig', 'A: 2007-2017'), ('r1', 'B: additional years'), ('n1', 'C: new regions')))
mini_lines = ''.join(f'<li><code>{html.escape(l)}</code></li>' for l in mini.splitlines())

CSS = """
:root { --bg: #fcfcfb; --ink: #1a1a19; --muted: #52514e; --rule: #dcdbd6; --box: #f3f2ee; --accent: #2a78d6; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { --bg: #1a1a19; --ink: #f0efec; --muted: #c3c2b7; --rule: #3a3936; --box: #242422; --accent: #3987e5; } }
:root[data-theme="dark"] { --bg: #1a1a19; --ink: #f0efec; --muted: #c3c2b7; --rule: #3a3936; --box: #242422; --accent: #3987e5; }
body { background: var(--bg); color: var(--ink); margin: 0; font: 16px/1.6 "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif; }
main { max-width: 720px; margin: 0 auto; padding: 40px 16px 64px; }
h1 { font-size: 1.6em; line-height: 1.25; margin: 0 0 6px; }
.meta { color: var(--muted); font-size: 0.9em; margin-bottom: 24px; }
.abstract { background: var(--box); border-left: 3px solid var(--accent); padding: 12px 16px; font-size: 0.95em; }
h2 { font-size: 1.15em; margin: 32px 0 8px; border-bottom: 1px solid var(--rule); padding-bottom: 4px; }
h3 { font-size: 1em; margin: 20px 0 4px; }
code, pre { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 0.85em; }
pre { background: var(--box); padding: 10px 12px; overflow-x: auto; line-height: 1.45; }
table { border-collapse: collapse; width: 100%; font-size: 0.88em; margin: 12px 0; display: block; overflow-x: auto; }
th, td { border-bottom: 1px solid var(--rule); padding: 4px 8px; text-align: right; white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
.eq { text-align: center; margin: 10px 0; font-style: italic; }
ol li, ul li { margin-bottom: 4px; }
a { color: var(--accent); }
.research-nav { display: flex; flex-wrap: wrap; gap: 8px 20px; border-bottom: 1px solid var(--rule); padding: 0 0 14px; margin: 0 0 24px; font: 13px/1.6 system-ui, sans-serif; }
.research-nav a { text-underline-offset: 3px; }
ul.mini { list-style: none; padding-left: 0; }
"""

BODY = f"""
<main>
<nav aria-label="Related research" class="research-nav"><a href="portfolio.html#f-cloud">Parallax Metrology · Research portfolio</a><a href="Cloud_Organization_PAPER.html">Research paper</a><a href="Cloud_Organization_LABBOOK.html">Lab book</a></nav>
<h1>Three ways a careful pipeline misleads itself</h1>
<p>Companion methods note to the <a href="Cloud_Organization_PAPER.html">cloud-organization study</a>. Each failure below happened in that study's lab book, was caught, corrected and left on the record; none of them changes the paper's result. They are general, so the mechanisms and checks are written for any domain where several instruments, comparators and frozen protocols meet.</p>
<p class="meta">Technical note · cloud-organization project · 3 November 2026 · site edition {ED} · minimal reproduction included below</p>

<div class="abstract"><b>Summary.</b> (1) A third instrument used to referee a disagreement between two others can appear to side against both: wherever two instruments disagree, at least one must depart from any referee, and when their errors are of similar size both do; in the study a "both instruments depart from the lidar" reading (partial correlations {f3(b['prho_I'])} and {f3(b['prho_M'])}) disappeared once the track's own disagreement was held fixed ({f3(a['prho_I'])}, {f3(a['prho_M'])}) and was withdrawn. (2) A comparator that misses the same structure on two passes leaves residuals that agree, which looks like a persistent shared property of the scene; a simulation from the fitted comparator showed misfit alone produces 0.02 to 0.09 against observed persistence of about 0.4 in two samples, but most of a smaller value in a third. (3) A dry run on noise that checks only the named readings can pass a pipeline whose intervals have exploded; in the study, spline terms with fixed knots produced intervals up to {dry_w:,.0f} wide on pure noise, which the readings-only check did not flag. A short checklist closes the note.</div>

<h2>1. A referee that agrees with both sides</h2>
<h3>Setup</h3>
<p>Two passive cloud masks, the image mask (I) and the MODIS mask (M), disagree on part of each scene, and part of that disagreement repeats across the two overpasses three hours apart. To ask whether the repeating part is one instrument's error, both were compared with an active lidar (CALIPSO, L) along its track, and the scene's repeating leftover was correlated with each instrument's departure from the lidar, controlling the track cloud amounts of L, I and M ({L['n']:,} box-days, rank partial correlations, year bootstrap).</p>
<h3>Symptom</h3>
<p>The leftover correlated with both departures ({f3(b['prho_I'])} for the image mask, {f3(b['prho_M'])} for MODIS; reading BOTH), and in the two regions where the effect was clearest the same held. It was read as a definitional difference shared by both passive instruments.</p>
<h3>Mechanism</h3>
<p class="eq">|I &minus; M| &le; |I &minus; L| + |M &minus; L|</p>
<p>On any track pixel, wherever I and M disagree, at least one of them departs from L, whichever is right. The leftover itself correlates with the track's I&ndash;M disagreement (Spearman {b['rho_Dtrack']:+.3f}), so the departures must rise with it; with errors of similar size on both sides, both rise. The comparison could not separate <i>which</i> instrument is wrong from <i>how much</i> they disagree.</p>
<h3>Correction</h3>
<p>With the track's own I&ndash;M disagreement added to the controls, the association went to {f3(a['prho_I'])} and {f3(a['prho_M'])} (reading NEITHER). The Aqua-pass leftover went from {ba['reading'].replace('_', ' ')} to {aa['reading']}, and every region read NEITHER. The earlier reading was withdrawn in the lab book (entry 36); the repeating leftover's source is open.</p>
<h3>Minimal reproduction</h3>
<p>Synthetic truth, two instruments with independent errors whose size varies by scene, a near-perfect referee, and a leftover that partly tracks how much the instruments disagree. Nothing is shared between I and M, yet the leftover correlates with both departures; controlling |I&minus;M| removes it (first line of the output below).</p>

<h2>2. A comparator that manufactures persistence</h2>
<h3>Setup</h3>
<p>On each pass, the image mask and the MODIS mask disagree on part of the scene. "Persistence" was the correlation, across Terra and Aqua, of each scene's leftover disagreement after a comparator (cloud amounts and image statistics, the structural kernel's 29 coordinates and a glint term) was regressed out on each pass separately. A persistent leftover was read as a property of the scene that both passes share.</p>
<h3>Mechanism</h3>
<p>If the comparator misses the same nonlinear structure on both passes, both residuals contain the same misfit, and they correlate even when the two passes' errors are independent. Persistence then measures the comparator, not the scene.</p>
<h3>Check</h3>
<p>Fit a flexible map from the comparator's inputs to each pass's outcome, simulate outcomes as that map plus independent noise of the observed size, and recompute persistence (20 draws). Persistence that misfit alone can produce:</p>
<table><tr><th>sample</th><th>observed persistence</th><th>misfit, covers only</th><th>misfit, full comparator</th></tr>{mrows}</table>
<p>In samples B and C misfit explains little of the observed value; in sample A the observed value is small and misfit could account for most of it. A second check concerns what persistence means: across resolution, threshold and background settings of the image mask, the correlation stayed between {min(corrs):.2f} and {max(corrs):.2f} while the shared covariance varied about {max(covs) / min(covs):.0f}-fold. A stable correlation does not mean an unchanged shared amount, and "about 40% shared" reads a correlation as a variance share, which needs an equal-error model.</p>
<h3>Minimal reproduction</h3>
<p>One scene property drives both passes nonlinearly; errors are independent. A linear comparator leaves residuals that correlate strongly across passes; a flexible one leaves none (second line of the output).</p>

<h2>3. A dry run that checked the wrong thing</h2>
<h3>Practice</h3>
<p>Every frozen protocol in the study was run once with each outcome replaced by random noise; any named reading other than the null one counted as a pipeline fault to fix before freezing.</p>
<h3>Failure</h3>
<p>In the last protocol, a control added cubic splines of morning cloud cover with knots fixed on [0, 1]. Cover never falls below about 0.2, so several basis columns are zero almost everywhere. Inside leave-one-year-out ridge with standardisation, a column that varies on a few training rows is divided by a tiny standard deviation, and predictions for the held-out year explode. On noise, every reading still came out null, so the check passed; but the intervals of the arms containing splines were up to {dry_w:,.0f} wide. In the frozen run the same arms gave intervals up to {run_w:,.0f} wide in two samples.</p>
<h3>Correction</h3>
<p>A declared amendment moved the knots to outcome-free percentiles and dropped near-constant columns, was checked on noise first (widest interval {a1_w:.3f}), and re-ran only the two readings that contained the splines; the other readings stand from the frozen run. All three records (frozen run, amendment, re-run) are in the lab book (entry 39).</p>
<h3>Minimal reproduction</h3>
<p>Two rare low-cover days in one year are enough: on a pure-noise outcome the out-of-fold R&sup2; with fixed knots falls far below zero and single predictions run to tens of standard deviations, while percentile knots stay at zero (third line of the output).</p>

<h2>4. Checklist</h2>
<ol>
<li>When a third instrument referees two others, control the two instruments' own disagreement on the same footprint, and ask what the comparison gives when errors are independent.</li>
<li>Before reading a shared residual as a shared property, simulate outcomes from the fitted comparator plus independent noise and measure how much "persistence" misfit alone produces.</li>
<li>Report shared covariance with any persistence correlation; a stable correlation can hide a large change in the shared amount.</li>
<li>In a noise dry run, check interval widths and the size of predictions, not only the named readings. On noise, an R&sup2; interval much wider than about 0.1 is a fault.</li>
<li>Fix basis-function knots from the data's own range (outcome-free), and drop near-constant columns before standardising.</li>
<li>When a frozen run fails mechanically, declare the amendment, test it on noise, re-run only what it touches, and keep the failed run on the record.</li>
</ol>

<h2>Reproduce</h2>
<p>The script below uses synthetic data only (numpy, scipy, scikit-learn; seed fixed). Output:</p>
<ul class="mini">{mini_lines}</ul>
<pre><code>{html.escape(code)}</code></pre>
</main>
"""


def page(desc_canon=True):
    head = (f'<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8"/>\n<meta content="width=device-width, initial-scale=1" name="viewport"/>\n'
            f'<title>Three ways a careful pipeline misleads itself | Parallax Metrology</title>\n'
            f'<link href="https://www.parallaxmetrology.com/Cloud_Organization_NOTE.html" rel="canonical"/>\n'
            f'<meta content="A referee that agrees with both sides, a comparator that manufactures persistence, and a noise dry run that checked the wrong thing: mechanisms, corrections, minimal reproductions and a checklist." name="description"/>\n'
            f'<link rel="icon" href="favicon.svg" type="image/svg+xml"/>\n<style>{CSS}</style>\n</head>\n<body>')
    return head + BODY + '</body>\n</html>\n'


if __name__ == '__main__':
    s = page()
    assert '—' not in s
    open('paper/methods_note.html', 'w').write(s)
    open(os.path.join(SITE, 'Cloud_Organization_NOTE.html'), 'w').write(s)
    print('wrote paper/methods_note.html and site Cloud_Organization_NOTE.html', len(s)); print(mini)
