"""Builds paper/paper.html from paper/main.tex with pandoc: same text and numbers (numbers.tex macros), web figures
(PNG/SVG), MathML, citations from refs.bib (numeric CSL in paper/numeric.csl), one self-contained file. Local only."""
import os, re, subprocess
os.chdir('paper')
t = open('main.tex').read()
for n in ('fig1_regions',): t = t.replace(f'fig/{n}.pdf', f'fig/{n}.png')
for n in ('fig2_main', 'fig3_microphysics', 'fig4_describe'): t = t.replace(f'fig/{n}.pdf', f'fig/{n}.svg')
t = re.sub(r'\\multicolumn\{4\}\{@\{\}l\}\{([^}]*\}[^}]*)\}', r'\1 & & &', t)   # pandoc cannot parse this multicolumn
t = t.replace('\\resizebox{\\linewidth}{!}{%\n', '').replace('\\end{tabular}}', '\\end{tabular}')
t = t.replace('\\input{numbers.tex}', open('numbers.tex').read()).replace('\\input{protocols.tex}', open('protocols.tex').read())
t = re.sub(r'\\paragraph\{([^}]*)\}', r'\\textbf{\1}', t)   # run-in headings, not numbered sections
t = t.replace('\\appendix', '\\section*{Appendices}')
for k, L in zip(re.findall(r'\\section\{([^}]*)\}\\label\{(app:[a-z]+)\}', t), 'ABCDEF'):
    t = t.replace(f'\\section{{{k[0]}}}\\label{{{k[1]}}}', f'\\subsection*{{Appendix {L}. {k[0]}}}\\label{{{k[1]}}}')
    t = t.replace(f'Appendix~\\ref{{{k[1]}}}', f'Appendix~{L}')
t = t.replace('\\bibliographystyle{unsrtnat}\n\\bibliography{refs}', '\\section*{References}')
open('_html_src.tex', 'w').write(t)
css = open('paper.css').read()
open('_head.html', 'w').write(f'<style>{css}</style>\n<meta name="viewport" content="width=device-width, initial-scale=1">')
cmd = ['pandoc', '_html_src.tex', '-f', 'latex', '-t', 'html5', '--standalone', '--embed-resources', '--mathml', '--citeproc',
       '--bibliography', 'refs.bib', '--csl', 'numeric.csl', '--number-sections', '-H', '_head.html', '--metadata', 'link-citations=true',
       '--metadata', 'lang=en', '-o', 'paper.html']
subprocess.run(cmd, check=True)
h = open('paper.html').read()
import html as H
def alt(m):
    cap = re.sub(r'<annotation[^>]*>.*?</annotation>', '', m.group(2), flags=re.S); cap = re.sub('<[^>]+>', '', cap); cap = H.unescape(re.sub(r'\s+', ' ', cap)).strip()
    return m.group(1).replace('<img ', f'<img alt="{H.escape(cap[:300])}" ', 1) + m.group(2)
h = re.sub(r'(<img [^>]*>)(\s*<figcaption[^>]*>.*?</figcaption>)', alt, h, flags=re.S)
# appendix headings are unnumbered subsections; references heading unnumbered
open('paper.html', 'w').write(h)
for f in ('_html_src.tex', '_head.html'): os.remove(f)
print('wrote paper/paper.html', os.path.getsize('paper.html'))
