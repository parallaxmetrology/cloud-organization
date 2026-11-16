"""Writes paper/numbers.tex: every number quoted in paper/main.tex, read from saved results (s82, s98, s101, s91,
counts from the result files). Missing results are written as \\textbf{??} so they cannot pass unnoticed."""
import json, os
import numpy as np

H = json.load(open('out/s82_h2h.json'))['tasks']
E37 = json.load(open('out/s98_emb.json'))
E38 = json.load(open('out/s101_emb2.json')) if os.path.exists('out/s101_emb2.json') else None
L91 = json.load(open('out/s91_lidar_dtrack.json'))
M = {'orig': 'A', 'r1': 'B', 'n1': 'C'}
out = []


def put(name, val, fmt='{:.3f}'):
    s = r'\textbf{??}' if val is None or (isinstance(val, float) and not np.isfinite(val)) else (fmt.format(val) if not isinstance(val, str) else val)
    if isinstance(val, (float, np.floating)) and s.startswith('-'): s = '$-$' + s[1:]
    out.append(f'\\newcommand{{\\{name}}}{{{s}}}')


def tri(d, g):
    if 'ridge' in d: r = d['ridge']; return r[g], r['ci95'][g][0], r['ci95'][g][1], r['bounded'][g]
    return d['point'][g], d['ci95'][g][0], d['ci95'][g][1], d['bounded'][g]


def cell(d, g):
    p, lo, hi, b = tri(d, g)
    s = f'{p:+.3f}' + (r'$^{*}$' if b else '')
    return s + f' \\scriptsize[{lo:+.3f}, {hi:+.3f}]'


for m, S in M.items():
    h = H[f'P1_{m}']; put(f'n{S}', h['n'], '{:,}'); put(f'yrs{S}', len(h['years']) if isinstance(h['years'], list) else h['years'], '{}')
    for g, nm in (('g_CONV', 'Conv'), ('g_E', 'E'), ('g_E_over_CONV', 'EoC'), ('g_K', 'K'), ('g_K_over_CONV_E', 'KoCE'), ('g_E_over_CONV_K', 'EoCK')):
        p, lo, hi, b = tri(h, g); put(f'{nm}{S}', p); put(f'{nm}{S}cell', cell(h, g), '{}')
    t = E37['tasks'][f'P1_{m}']
    for g, nm in (('g_MP_over_CONV', 'MPoC'), ('g_E_over_CONV_MP', 'EoCMP'), ('g_EW_over_CONV_E', 'EWoCE'), ('g_E_over_CONV', 'EoCthirtyseven')):
        p, lo, hi, b = tri(t, g); put(f'{nm}{S}', p); put(f'{nm}{S}cell', cell(t, g), '{}')
    put(f'nmp{S}', t['n'], '{:,}')
    put(f'ret{S}', t['point']['g_E_over_CONV_MP'] / t['point']['g_E_over_CONV'], '{:.2f}')
    D = E37['describe_P1'][m]['top15_spearman']; put(f'rhoCTH{S}', D.get('cth_mean'), '{:+.2f}')
    if E38:
        u = E38['tasks'][f'P1_{m}']; put(f'nl{S}', u['n'], '{:,}')
        for g, nm in (('g_E2_over_CONV', 'EtwooC'), ('g_MP3_over_CONV', 'MPthreeoC'), ('g_E_over_CONV_MP3', 'EoCMPthree'), ('g_E2_over_CONV_MP3', 'EtwooCMPthree'),
                      ('g_E_over_CONV_MP_MP3', 'EoCMPboth'), ('g_E2_over_CONV_E', 'EtwooCE'), ('g_E_over_CONV_E2', 'EoCEtwo'), ('g_E_over_CONV', 'EoCthirtyeight')):
            p, lo, hi, b = tri(u, g); put(f'{nm}{S}', p); put(f'{nm}{S}cell', cell(u, g), '{}')
        put(f'retl{S}', u['point']['g_E_over_CONV_MP3'] / u['point']['g_E_over_CONV'], '{:.2f}')
        A = E38['agreement_gibs_vs_l3'][f'P1_{m}']; put(f'agrCOT{S}', A['cot_mean'], '{:.2f}'); put(f'agrCWP{S}', A['cwp_mean'], '{:.2f}'); put(f'agrCTH{S}', A['cth_mean'], '{:.2f}')
    else:
        for nm in ('EtwooC', 'MPthreeoC', 'EoCMPthree', 'EtwooCMPthree', 'EoCMPboth', 'EtwooCE', 'EoCEtwo', 'EoCthirtyeight'):
            put(f'{nm}{S}', None); put(f'{nm}{S}cell', None)
        for nm in ('nl', 'retl', 'agrCOT', 'agrCWP', 'agrCTH'): put(f'{nm}{S}', None)
for k, nm in (('ALB_orig', 'AlbA'), ('ALB_r1', 'AlbB'), ('P2_orig', 'Ptwo')):
    t = E37['tasks'][k]; put(f'{nm}E', t['point']['g_E']); put(f'{nm}K', t['point']['g_K'])
put('LABoC', E37['tasks']['P1_orig']['point']['g_LAB_over_CONV']); put('LABoCE', E37['tasks']['P1_orig']['point']['g_LAB_over_CONV_E'])
SC = lambda x: '\\textsc{' + x.replace('E2_', 'CLIP_').replace('E_BEYOND', 'EMBEDDING_BEYOND').replace('E_ABSORBED', 'EMBEDDING_ABSORBED').replace('L3', 'LEVEL-3').lower().replace('_', ' ') + '}'
R = E37['readings']; put('ReadOne', SC(R['R1_MICROPHYSICS']), '{}')
if E38:
    r = E38['readings']
    for k, nm in (('R7_SECOND_MODEL', 'ReadSeven'), ('R8_L3_CONTROL', 'ReadEight'), ('R9_SECOND_MODEL_L3', 'ReadNine')): put(nm, SC(r[k]), '{}')
else:
    for nm in ('ReadSeven', 'ReadEight', 'ReadNine'): put(nm, None)
# referee trap (entry 36, s91)
for lv, nm in (('resid', 'Terra'),):
    for tag, t in (('entry31_controls', 'Before'), ('plus_Dtrack', 'After')):
        e = L91[f'{lv}|{tag}']; put(f'ref{nm}{t}I', e['est']['prho_I'], '{:+.3f}'); put(f'ref{nm}{t}M', e['est']['prho_M'], '{:+.3f}')
        put(f'ref{nm}{t}Read', SC(e['reading']), '{}')
put('refN', L91['n'], '{:,}')

# post hoc robustness (s102)
SS = json.load(open('out/s102_sensitivity.json'))
for m, S in M.items():
    d = SS[m]
    put(f'sdY{S}', d['outcome_sd']); put(f'meanY{S}', d['outcome_mean'], '{:+.3f}')
    for k, nm in (('C0', 'RcZero'), ('C0_CONV', 'RcConv'), ('C0_CONV_E', 'RcE'), ('C0_CONV_E2', 'RcEtwo')): put(f'{nm}{S}', d['R2'][k], '{:.2f}')
    for k, nm in (('med_pca5', 'Pfive'), ('med_pca10', 'Pten'), ('med_pca29', 'Ptwentynine'), ('med_pca64', 'Psixtyfour'), ('med_pca128', 'Ponetwentyeight'), ('med_all384', 'Pall'), ('mean_pca29', 'Pmean')):
        put(f'{nm}{S}', d['pca'][k])
    put(f'yrsPos{S}', d['years_positive'], '{}'); put(f'yrsN{S}', d['years'], '{}')
    for r, v in d['by_region'].items(): put(f"reg{r.replace('Region', '').replace('1','One').replace('2','Two').replace('3','Three').replace('4','Four').replace('5','Five').replace('6','Six')}{S}", v['gain'])
    put(f'yrMin{S}', min(d['by_year'].values())); put(f'yrMax{S}', max(d['by_year'].values()))

# EMB3 (entry 39): frozen run, and amendment A1 for the arms containing splines
E39 = json.load(open('out/s105_emb3.json')); A1 = json.load(open('out/s105_emb3_a1.json'))
for m, S in M.items():
    t = E39['tasks'][f'P1_{m}']; a = A1['tasks'][f'P1_{m}']
    for g, nm in (('g_GEOM_over_CONV', 'GEOMoC'), ('g_E_over_CONV_GEOM', 'EoCGEOM'), ('g_CONVM_over_C0', 'CONVMoZ'), ('g_E_over_CONVM', 'EoCONVM'),
                  ('g_CONVM_over_CONV', 'CONVMoC'), ('g_E_over_CONV_CONVM', 'EoCCONVM')):
        p, lo, hi, b = tri(t, g); put(f'{nm}{S}', p); put(f'{nm}{S}cell', cell(t, g), '{}')
    for g, nm in (('g_E_over_CONV_SPL', 'EoCSPL'), ('g_ALL_over_CONV', 'ALLoC'), ('g_E_over_ALL', 'EoALL'), ('g_E2_over_ALL', 'EtwooALL')):
        p, lo, hi, b = tri(a, g); put(f'{nm}{S}', p); put(f'{nm}{S}cell', cell(a, g), '{}')
    put(f'RallE{S}', a['point']['R2_ALL_E'], '{:.2f}'); put(f'RallN{S}', a['point']['R2_ALL'], '{:.2f}')
    put(f'mseAll{S}', 100 * a['point']['g_E_over_ALL'] / (1 - a['point']['R2_ALL']), '{:.1f}')
    b0 = t['point']; put(f'mseConv{S}', 100 * b0['g_E_over_CONV'] / (1 - b0['R2_B']), '{:.0f}')
    for k, nm in (('NADIR', 'Nadir'), ('SHALLOW', 'Shallow'), ('DEEP', 'Deep')):
        u = E39['tasks'][f'{k}_{m}']; p, lo, hi, b = tri(u, 'g_E_over_CONV'); put(f'{nm}{S}', p); put(f'{nm}{S}cell', cell(u, 'g_E_over_CONV'), '{}'); put(f'n{nm}{S}', u['n'], '{:,}')
    h = E39['secondary_hgb'][m]; put(f'hgb{S}', h['g_E_over_CONV_MP3_hgb']); put(f'hgbNoise{S}', h['noise_max'])
for m, S in (('orig', 'A'), ('r1', 'B')):
    t = E39['tasks'][f'ALB_{m}']; put(f'AlbGeom{S}', t['point']['g_GEOM']); p, lo, hi, b = tri(t, 'g_E_over_GEOM'); put(f'AlbEoGeom{S}', p); put(f'AlbEoGeom{S}cell', cell(t, 'g_E_over_GEOM'), '{}')
put('pcaInFold', E39['secondary_pca_in_fold']['g_E_infold_over_CONV'])
SC2 = lambda x: '\\textsc{' + x.lower().replace('_', ' ') + '}'
for k, nm in (('R10_GEOMETRY', 'ReadTen'), ('R10b_NEAR_NADIR', 'ReadTenb'), ('R11_FAIR_METRICS', 'ReadEleven'), ('R12_SHALLOW', 'ReadTwelve'), ('R15_ALBEDO_GEOMETRY', 'ReadFifteen')):
    put(nm, SC2(E39['readings'][k]), '{}')
for k, nm in (('R13_COVER_SPLINES', 'ReadThirteen'), ('R14_ALL (primary)', 'ReadFourteen')): put(nm, SC2(A1['readings'][k]), '{}')
put('highMax', 100 * E39['thresholds']['high3_max'], '{:.0f}'); put('iceMax', 100 * E39['thresholds']['ice_max'], '{:.0f}')

# NAME (entry 40)
NM = json.load(open('out/s106_name.json'))
for m, S in M.items():
    a, n, z = NM['stage1'][m], NM['null'][m], NM['stage2'][m]
    put(f'nmAll{S}', a['ALLNAMED'], '{:.2f}'); put(f'nmE{S}', a['E'], '{:.2f}'); put(f'nmCP{S}', a['CP'], '{:.2f}'); put(f'nmHigh{S}', a['HIGH'], '{:.2f}')
    put(f'nmK{S}', a['K'], '{:.3f}'); put(f'nmKnull{S}', n['blocks_mean']['K'], '{:.3f}'); put(f'nmNullQ{S}', n['ALLNAMED_q95'], '{:.2f}')
    put(f'nmAbs{S}', 100 * z['share_absorbed'], '{:.0f}'); put(f'nmShK{S}', z['shapley']['K'], '{:.3f}')
    put(f'nmShCPH{S}', z['shapley']['CP'] + z['shapley']['HIGH'], '{:.3f}')
put('ReadNameOne', SC2(NM['readings']['N1_REPRODUCTION']), '{}'); put('ReadNameTwo', SC2(NM['readings']['N2_KERNEL_VS_METRICS']), '{}')
os.makedirs('paper', exist_ok=True)
open('paper/numbers.tex', 'w').write('% generated by scripts/paper_numbers.py; do not edit\n' + '\n'.join(out) + '\n')
print(len(out), 'macros;', sum('??' in o for o in out), 'missing')

rows = []
for f, ent, role in (('PROTOCOL_REPLICATION', '4', 'sample B: untouched years, declared before their data'),
                     ('PROTOCOL_NEWREGIONS', '9', 'sample C: new regions, declared before their data'),
                     ('PROTOCOL_H2H', '33', 'metrics, structural reader and DINOv2 on all task-samples'),
                     ('PROTOCOL_EMB', '37', 'decoded microphysics control; whole-scene, labels, albedo, labeller agreement'),
                     ('PROTOCOL_EMB2', '38', 'CLIP; Level-3 cloud-property control'),
                     ('PROTOCOL_EMB3', '39', 'viewing geometry, MODIS-field metrics, cover splines, high cloud, all controls; albedo with geometry'),
                     ('PROTOCOL_EMB3_A1', '39', 'amendment: corrected cover splines (two readings)'),
                     ('PROTOCOL_NAME', '40', "how much of the embedding's extra prediction named measures reproduce")):
    h = open(f + '.sha256').readline().split()[0]
    rows.append(f"\\texttt{{{f.replace('_', chr(92) + '_')}}} & {ent} & {role} & \\texttt{{{h[:12]}}} \\\\")
open('paper/protocols.tex', 'w').write('\\begin{center}\\small\n\\begin{tabularx}{\\linewidth}{@{}llXl@{}}\n\\toprule\nProtocol & Entry & Role in this paper & SHA-256 (first 12) \\\\\n\\midrule\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabularx}\n\\end{center}\n')
