import json,base64,re,sys
raw=open(sys.argv[1]).read(); d=json.loads(raw)
t=json.loads([x['text'] for x in d if x['text'].lstrip().startswith('{')][0]) if isinstance(d,list) else d
s=base64.b64decode(t['data']['bytes_b64']).decode()
open('spec.md','w').write(s)
lines=s.split('\n'); title=lines[0][2:].strip(); body='\n'.join(lines[3:])
body=re.sub(r'```latex\n(.*?)\n```', lambda m: '$$\n'+m.group(1).strip()+'\n$$', body, flags=re.S)
def _quote(m):
    out=[]; prev=''
    for ln in m.group(1).split('\n'):
        if ln.startswith('- ') and not prev.startswith('- ') and prev.strip():
            out.append('>')
        out.append('> '+ln if ln.strip() else '>'); prev=ln
    return '\n'.join(out)
body=re.sub(r'```text\n(.*?)\n```', _quote, body, flags=re.S)
body=re.sub(r"&#91;embedded content:[^\]]*\\\]", "![One agent's round in Model A: everything learned enters the belief; disagreement enters the choice.](fig_round.png){width=100%}", body)
st=r"\log p_i^t(x) \;=\; \log \pi_{0,i}(x) + \alpha_g G(x)"
i0=body.index(st); i1=body.index(r"- \log Z_i^t ,", i0)+len(r"- \log Z_i^t ,")
seg=body[i0:i1]
seg2=seg.replace(r"\log p_i^t(x) \;=\;", r"\log p_i^t(x) \;=\;&",1).replace(r"+ \beta_g^{T}", r"\\ &+ \beta_g^{T}",1).replace(r"+ \beta_g^{M}", r"\\ &+ \beta_g^{M}",1).replace(r"+ \beta_g^{C}", r"\\ &+ \beta_g^{C}",1)
body=body.replace(seg, r"\begin{aligned}"+seg2+r"\end{aligned}")
b=r"J(\pi) \;=\; \mathbb{E}_{\text{problem} \sim \mathcal{P}}\; \Pr_{\pi}\big(\text{a strict majority states } x^\star \text{ at round } T\big), \qquad \pi^\star \in \arg\max_{\pi \in \Pi} J(\pi) \;\; \text{subject to} \;\; N(T+1) \le B ."
assert b in body
body=body.replace(b,r"\begin{gathered} J(\pi) \;=\; \mathbb{E}_{\text{problem} \sim \mathcal{P}}\; \Pr_{\pi}\big(\text{a strict majority states } x^\star \text{ at round } T\big), \\ \pi^\star \in \arg\max_{\pi \in \Pi} J(\pi) \;\; \text{subject to} \;\; N(T+1) \le B . \end{gathered}")
u=r"\;-\; k^D_g\, |C \cap \mathcal{D}_i^t| ."
uu=r"u_i^t(a, C) \;=\; p_i^t(a)"
i0=body.index(uu); i1=body.index(u, i0)+len(u)
seg=body[i0:i1]
body=body[:i0]+r"\begin{aligned}"+seg.replace(r"u_i^t(a, C) \;=\;", r"u_i^t(a, C) \;=\;&").replace(r"\;-\; k^O_g", r"\\ &\;-\; k^O_g").replace(r"\;+\; h_g", r"\\ &\;+\; h_g").replace(r"\;-\; k^C_g", r"\\ &\;-\; k^C_g")+r"\end{aligned}"+body[i1:]
pa=r"\log \frac{\Pr(a, C)}{\Pr(a', C')} \;=\;"
j0=body.index(pa); j1=body.index(r"\mathcal{D}_i^t|\big],", j0)+len(r"\mathcal{D}_i^t|\big],")
seg=body[j0:j1]
seg=seg.replace(pa, pa[:-6]+r"\;=\;&").replace(r"\;-\; \eta_g k^O_g", r"\\ &\;-\; \eta_g k^O_g").replace(r"\;+\; \eta_g h_g", r"\\ &\;+\; \eta_g h_g").replace(r"\;+\; \eta_g \lambda^c_g", r"\\ &\;+\; \eta_g \lambda^c_g").replace(r"\;-\; \eta_g k^C_g", r"\\ &\;-\; \eta_g k^C_g")
body=body[:j0]+r"\begin{aligned}"+seg+r"\end{aligned}"+body[j1:]
la=r"\log \frac{p_i^t(x)}{p_i^t(y)} \;=\;"
k0=body.index(la); k1=body.index(r"\Delta \varepsilon_i ,", k0)+len(r"\Delta \varepsilon_i ,")
seg=body[k0:k1].replace(la, la[:-6]+r"\;=\;&").replace(r"\;+\; \beta_g^{T}", r"\\ &\;+\; \beta_g^{T}").replace(r"\;+\; \beta_g^{M}", r"\\ &\;+\; \beta_g^{M}").replace(r"\;+\; \beta_g^{C}", r"\\ &\;+\; \beta_g^{C}").replace(r"\;+\; \lambda_g", r"\\ &\;+\; \lambda_g")
body=body[:k0]+r"\begin{aligned}"+seg+r"\end{aligned}"+body[k1:]
mp={'𝒳':r'\mathcal{X}','𝒞':r'\mathcal{C}','𝒢':r'\mathcal{G}','ℰ':r'\mathcal{E}','ℛ':r'\mathcal{R}','𝒩':r'\mathcal{N}','𝒜':r'\mathcal{A}','𝒫':r'\mathcal{P}','ℝ':r'\mathbb{R}','ℓ':r'\ell','∅':r'\emptyset','∎':r'\square','𝒟':r'\mathcal{D}'}
def fix(c):
    for k,v in mp.items(): c=c.replace(k,'$'+v+'$')
    return c
parts=re.split(r'(\$\$.*?\$\$)',body,flags=re.S)
body=''.join(p if p.startswith('$$') else fix(p) for p in parts)
open('spec_clean.md','w').write(f'---\ntitle: "{title}"\nauthor: "Serge Marquie"\ndate: "28 November 2026"\n---\n\n'+body)
