"""Etapa 5: inferência principal, restrita aos métodos da disciplina (aulas 1 a 10 e ementa).

  F1  qui-quadrado de independência 4x2 (faixa do IP x sinistro fatal): teste de Pearson da ementa.
  F2  cada faixa comparada com a faixa Bom: diferença de proporções (média de uma variável 0/1) entre duas
      populações independentes, teste Z com estimativa comum da variância (Bussab e Morettin, eq. 13.36), com
      IC de 95% de variâncias separadas (eq. 13.35). Três comparações; o artigo as lê também com Bonferroni.
  F3  hipótese secundária: a diferença Bom - Péssimo dentro de cada nível do tipo de pista, do traçado e do uso
      do solo, com o mesmo teste e IC. As diferenças de dois níveis são comparadas par a par pelo teste Z de
      aproximação normal (diferença das diferenças), em f3_dif_de_dif.csv.
  F2b Ruim contra Péssimo, mesmo teste Z (f2b_ruim_pessimo.csv).

Convenções: bilateral, alfa = 0,05, IC de 95%. Diferença = proporção da faixa Bom menos a da outra faixa, em
pontos percentuais. Cada resultado é conferido por uma segunda via de cálculo (o script para se houver divergência).

Uso:   python scripts/08_inferencia.py
Saída: output/inferencia/*.csv  e  output/inferencia/fig4_diferenca_bom_pessimo (.pdf e .png)
"""
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F_BASE = os.path.join(ROOT, "data", "processed", "base_pareada.csv.gz")
OUT = os.path.join(ROOT, "output", "inferencia")
os.makedirs(OUT, exist_ok=True)

FAIXAS = ["Bom", "Regular", "Ruim", "Péssimo"]
PARES = [("Bom", "Regular"), ("Bom", "Ruim"), ("Bom", "Péssimo")]
MODIFICADORES = {"Tipo de pista": ("tipo_pista", ["Simples", "Dupla", "Múltipla"]),
                 "Traçado": ("tracado", ["Reta", "Curva", "Interseção/retorno", "Outros"]),
                 "Uso do solo": ("urbano", ["Rural", "Urbano"])}


def trac_grupo(s):
    """Regra hierárquica da especificação (seção 1)."""
    if pd.isna(s):
        return "Ausente"
    if "Curva" in s:
        return "Curva"
    if "Reta" in s:
        return "Reta"
    if any(k in s for k in ("Interse", "Rotat", "Retorno", "Cruzamento")):
        return "Interseção/retorno"
    return "Outros"


def confere(nome, a, b, rtol=1e-6):
    """Para o script se duas vias de cálculo divergem."""
    if not np.allclose(a, b, rtol=rtol, atol=1e-300):
        sys.exit(f"DIVERGÊNCIA em {nome}: {a} x {b}")


def z_prop(x1, n1, x2, n2):
    """Diferença entre duas proporções de populações independentes (Bussab e Morettin, 6. ed., seção 13.5).

    Teste: Z = (p1 - p2) / raiz(pc(1 - pc)(1/n1 + 1/n2)), pc = (x1 + x2)/(n1 + n2), eq. 13.36 (estimativa comum
    da variância sob H0); valor-p pela normal padrão.
    IC de 95%: (p1 - p2) +- 1,96 raiz(p1(1 - p1)/n1 + p2(1 - p2)/n2), eq. 13.35 (variâncias separadas).
    """
    m1, m2 = x1 / n1, x2 / n2
    d = m1 - m2
    ep = np.sqrt(m1 * (1 - m1) / n1 + m2 * (1 - m2) / n2)  # EP do IC (eq. 13.35)
    pc = (x1 + x2) / (n1 + n2)
    ep0 = np.sqrt(pc * (1 - pc) * (1 / n1 + 1 / n2))  # EP sob H0 (eq. 13.36)
    z = d / ep0
    p = 2 * stats.norm.sf(abs(z))
    zc = stats.norm.ppf(0.975)
    # segunda via: statsmodels (teste com variância combinada; IC de Wald com variâncias separadas)
    zs, ps = proportions_ztest([x1, x2], [n1, n2])
    lo, hi = confint_proportions_2indep(x1, n1, x2, n2, method="wald", compare="diff")
    confere("Z combinado (statsmodels)", z, zs)
    confere("p do Z (statsmodels)", p, ps)
    confere("IC (statsmodels)", [d - zc * ep, d + zc * ep], [lo, hi])
    return dict(p1=100 * m1, p2=100 * m2, diff_pp=100 * d, ep_pp=100 * ep, ep0_pp=100 * ep0,
                ic_inf=100 * (d - zc * ep), ic_sup=100 * (d + zc * ep), z=z, p=p)


b = pd.read_csv(F_BASE, parse_dates=["data"], low_memory=False)
b["tracado"] = b["tracado_via"].map(trac_grupo)
b["urbano"] = b["uso_solo"].map({"Sim": "Urbano", "Não": "Rural"})
pa = b[b["pareado"]].copy()
assert len(pa) == 185512, "base pareada diferente da auditada"
pa["faixa_ip"] = pd.Categorical(pa["faixa_ip"].astype(str), categories=FAIXAS, ordered=True)

# ------------------------------------------------------------------ F1
tab = pd.crosstab(pa.faixa_ip, pa.fatal).loc[FAIXAS]
chi2, p_f1, gl, esp = stats.chi2_contingency(tab.values, correction=False)
# segunda via: qui-quadrado montado à mão
obs = tab.values.astype(float)
esp_m = obs.sum(1, keepdims=True) * obs.sum(0, keepdims=True) / obs.sum()
chi2_m = ((obs - esp_m) ** 2 / esp_m).sum()
confere("F1 qui-quadrado (à mão)", chi2, chi2_m)
confere("F1 p (à mão)", p_f1, stats.chi2.sf(chi2_m, 3))
n = int(obs.sum())
f1 = pd.DataFrame([dict(familia="F1", teste="qui-quadrado 4x2 faixa x fatal", n=n, qui2=chi2, gl=gl, p=p_f1,
                        esperado_minimo=esp.min())])
f1.to_csv(os.path.join(OUT, "f1_qui_quadrado.csv"), index=False, encoding="utf-8-sig")
# tabela de frequências observadas e esperadas, para o texto
fe = pd.DataFrame({"faixa": FAIXAS, "obs_fatais": obs[:, 1], "esp_fatais": esp[:, 1],
                   "obs_nao_fatais": obs[:, 0], "esp_nao_fatais": esp[:, 0]})
fe.to_csv(os.path.join(OUT, "f1_observado_esperado.csv"), index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ F2
cont = {f: (int(tab.loc[f, 1]), int(tab.loc[f].sum())) for f in FAIXAS}
linhas = []
for a, c in PARES:
    r = z_prop(cont[a][0], cont[a][1], cont[c][0], cont[c][1])
    linhas.append(dict(par=f"{a} - {c}", n1=cont[a][1], n2=cont[c][1], **r))
f2 = pd.DataFrame(linhas)
f2["rejeita_5pct"] = f2.p < 0.05
f2.to_csv(os.path.join(OUT, "f2_pares.csv"), index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ F3
por_nivel = []
for nome, (col, niveis) in MODIFICADORES.items():
    for nv in niveis:
        sub = pa[pa[col] == nv]
        t = pd.crosstab(sub.faixa_ip, sub.fatal).reindex(FAIXAS).fillna(0)
        xb, nb = int(t.loc["Bom", 1]), int(t.loc["Bom"].sum())
        xp, npp = int(t.loc["Péssimo", 1]), int(t.loc["Péssimo"].sum())
        r = z_prop(xb, nb, xp, npp)
        por_nivel.append(dict(modificador=nome, nivel=nv, n_nivel=len(sub), n_bom=nb, n_pessimo=npp,
                              fatais_pessimo=xp, **r))
f3_nivel = pd.DataFrame(por_nivel)
f3_nivel.to_csv(os.path.join(OUT, "f3_por_nivel.csv"), index=False, encoding="utf-8-sig")

# F3, comparação entre níveis: a diferença Bom - Péssimo de um nível menos a de outro nível, com o teste Z de
# aproximação normal. Os níveis são subamostras disjuntas, então as duas diferenças são independentes e
# EP = raiz(ep_a² + ep_b²), com os EPs de variâncias separadas de cada nível (eq. 13.35). Z = (d_a - d_b) / EP, p bilateral da normal. Sem correção de multiplicidade.
dd_linhas = []
for nome in MODIFICADORES:
    f3m = f3_nivel[f3_nivel.modificador == nome].reset_index(drop=True)
    for i in range(len(f3m)):
        for j in range(i + 1, len(f3m)):
            ra, rb = f3m.iloc[i], f3m.iloc[j]
            dif = ra.diff_pp - rb.diff_pp
            ep = np.sqrt(ra.ep_pp**2 + rb.ep_pp**2)
            z = dif / ep
            p = 2 * stats.norm.sf(abs(z))
            # segunda via: EP refeito a partir das contagens (p(1 - p)/n, eq. 13.35) e p pela erfc
            def var_dif(r):
                fb = round(r.p1 / 100 * r.n_bom)
                mb, mp = fb / r.n_bom, r.fatais_pessimo / r.n_pessimo
                return mb * (1 - mb) / r.n_bom + mp * (1 - mp) / r.n_pessimo
            ep2 = 100 * np.sqrt(var_dif(ra) + var_dif(rb))
            z2 = dif / ep2
            confere("dif-de-dif EP (contagens)", ep, ep2)
            confere("dif-de-dif p (erfc)", p, math.erfc(abs(z2) / math.sqrt(2)))
            dd_linhas.append(dict(modificador=nome, nivel_a=ra.nivel, nivel_b=rb.nivel, dif_a=ra.diff_pp,
                                  dif_b=rb.diff_pp, dif_de_dif=dif, ep=ep, z=z, p=p))
f3_dd = pd.DataFrame(dd_linhas)
assert len(f3_dd) == 10, "esperadas 10 comparações entre níveis"
f3_dd.to_csv(os.path.join(OUT, "f3_dif_de_dif.csv"), index=False, encoding="utf-8-sig")

# F2b: Ruim (50 <= IP < 70) contra Péssimo, mesmo teste Z. Diferença = Ruim menos Péssimo.
r = z_prop(cont["Ruim"][0], cont["Ruim"][1], cont["Péssimo"][0], cont["Péssimo"][1])
f2b = pd.DataFrame([dict(par="Ruim - Péssimo", n1=cont["Ruim"][1], n2=cont["Péssimo"][1], **r)])
f2b["rejeita_5pct"] = f2b.p < 0.05
f2b.to_csv(os.path.join(OUT, "f2b_ruim_pessimo.csv"), index=False, encoding="utf-8-sig")

# Guardas de regressão: valores do teste Z (eq. 13.36) e dos ICs (eq. 13.35) conferidos contra o cálculo
# independente da revisão (Bom - Ruim: p = 0,018; interseção/retorno: p = 0,098); o script para se mudarem.
assert [(round(x.z, 2), round(x.p, 3)) for x in f2.itertuples()] == [(1.25, 0.213), (2.37, 0.018), (5.51, 0.0)]
assert [round(v, 3) for v in f3_nivel.p] == [0.0, 0.045, 0.198, 0.0, 0.018, 0.098, 0.021, 0.0, 0.0]
assert [round(v, 2) for v in f3_dd.z] == [2.68, 0.92, -0.54, -0.40, 0.76, -1.18, 0.90, -0.79, -1.52, 1.05]
assert round(f3_dd.iloc[0].dif_de_dif, 2) == 1.30 and round(f3_dd.iloc[0].p, 3) == 0.007
assert (round(r["diff_pp"], 2), round(r["ic_inf"], 2), round(r["ic_sup"], 2), round(r["z"], 2)) == (0.90, 0.27, 1.53, 2.79)
assert round(r["p"], 3) == 0.005

# saídas de versões anteriores que usavam métodos fora da disciplina
for velho in ("f3_homogeneidade.csv",):
    if os.path.exists(os.path.join(OUT, velho)):
        os.remove(os.path.join(OUT, velho))

# ------------------------------------------------------------------ figura 4: diferença Bom - Péssimo por nível
# Estilo comum às figuras 1 a 5 (o mesmo de 07 e 09): Arial (modelo UFRN do artigo), vírgula decimal, PDF vetorial + PNG 300 dpi.
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 10,
                     "axes.labelsize": 10, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
                     "pdf.fonttype": 42, "axes.unicode_minus": True})
CM = 1 / 2.54
COR = "#1f4e79"


def br(v, casas):
    """Número com vírgula decimal e sinal de menos tipográfico (independe do locale do sistema)."""
    return f"{v:.{casas}f}".replace(".", ",").replace("-", "−")


geral = f2[f2.par == "Bom - Péssimo"].iloc[0]
# linhas da floresta: (rótulo, tipo, d, ic_inf, ic_sup); tipo "cab" é cabeçalho de grupo, sem ponto
linhas_fig = [("Amostra completa", "geral", geral.diff_pp, geral.ic_inf, geral.ic_sup)]
for nome in MODIFICADORES:
    linhas_fig.append((nome, "cab", None, None, None))
    for r in f3_nivel[f3_nivel.modificador == nome].itertuples():
        linhas_fig.append((r.nivel, "nivel", r.diff_pp, r.ic_inf, r.ic_sup))
ys, y = [], 0.0
for rot_, tipo, *_ in linhas_fig:
    y -= 1.5 if tipo == "cab" else (0.0 if tipo == "geral" else 1.0)
    ys.append(y)
fig, ax = plt.subplots(figsize=(13.6 * CM, 9.5 * CM), layout="constrained")
pos = {}
for yy, (rot_, tipo, d, lo, hi) in zip(ys, linhas_fig):
    if tipo == "cab":
        continue
    pos[rot_] = yy
    ax.errorbar(d, yy, xerr=[[d - lo], [hi - d]], fmt="s" if tipo == "geral" else "o", ms=5 if tipo == "geral" else 4.5,
                color=COR, capsize=3)
ax.axvline(0, color="gray", lw=1, ls=":")
ax.set_yticks(ys, [("    " if t == "nivel" else "") + r for r, t, *_ in linhas_fig])
for tl, (_, tipo, *_) in zip(ax.get_yticklabels(), linhas_fig):
    if tipo != "nivel":
        tl.set_fontweight("bold")
ax.tick_params(axis="y", length=0)
ax.set_ylim(ys[-1] - 0.7, ys[0] + 0.7)
# par simples - dupla: teste Z da diferença das diferenças, lido de f3_dif_de_dif.csv
zsd = f3_dd[(f3_dd.nivel_a == "Simples") & (f3_dd.nivel_b == "Dupla")].iloc[0]
lado = f3_nivel[f3_nivel.nivel.isin(["Simples", "Dupla"])].ic_sup.max() + 0.35
ya, yb = pos["Simples"], pos["Dupla"]
ax.plot([lado - 0.15, lado, lado, lado - 0.15], [ya, ya, yb, yb], color="black", lw=0.8)
ax.text(lado + 0.15, (ya + yb) / 2, f"Z = {br(zsd.z, 2)}\np = {br(zsd.p, 3)}", va="center", ha="left", fontsize=9)
ax.set_xlim(right=max(ax.get_xlim()[1], lado + 1.9))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−")))
ax.set_xlabel("Diferença Bom − Péssimo (p.p.)")
fig.savefig(os.path.join(OUT, "fig4_diferenca_bom_pessimo.pdf"), bbox_inches="tight", pad_inches=0.03,
            metadata={"CreationDate": None})
fig.savefig(os.path.join(OUT, "fig4_diferenca_bom_pessimo.png"), bbox_inches="tight", pad_inches=0.03, dpi=300)
plt.close(fig)

# ------------------------------------------------------------------ terminal
pd.set_option("display.width", 220)
pd.set_option("display.float_format", lambda x: f"{x:.4g}")
print("F1\n", f1.to_string(index=False))
print("\nF1 observado x esperado\n", fe.to_string(index=False))
print("\nF2 (Bom menos cada faixa, p.p.; teste Z, eq. 13.36)\n", f2[["par", "p1", "p2", "diff_pp", "ep_pp", "ic_inf", "ic_sup", "z", "p"]].to_string(index=False))
print("\nF3 por nível (Bom - Péssimo)\n", f3_nivel[["modificador", "nivel", "n_bom", "n_pessimo", "fatais_pessimo", "p1", "p2", "diff_pp", "ic_inf", "ic_sup", "z", "p"]].to_string(index=False))
print("\nF3 entre níveis (diferença das diferenças Bom - Péssimo, teste Z)\n", f3_dd.to_string(index=False))
print("\nF2b (Ruim menos Péssimo, p.p.; teste Z, eq. 13.36)\n", f2b[["par", "p1", "p2", "diff_pp", "ep_pp", "ic_inf", "ic_sup", "z", "p"]].to_string(index=False))
print("\nTodas as conferências por segunda via passaram.")
