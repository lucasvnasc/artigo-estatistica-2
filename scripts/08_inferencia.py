"""Etapa 5: inferência principal (famílias F1, F2 e F3 da especificação aprovada em 2026-12-06).

  F1  qui-quadrado de independência 4x2 (faixa do IP x sinistro fatal); sem correção de multiplicidade.
  F2  as 6 diferenças entre pares de faixas, com Holm sobre os 6 p-valores.
  F3  hipótese secundária: para cada modificador (tipo de pista, traçado, uso do solo), a diferença
      Bom - Péssimo em cada nível e o teste de homogeneidade dessas diferenças (Q de Cochran, K-1 gl),
      com Holm sobre os 3 testes.

Convenções: bilateral, alfa = 0,05, IC de 95%. Diferença = proporção da primeira faixa menos a da segunda,
em pontos percentuais. IC da diferença: Wald não combinado. p da diferença: z com variância combinada.
Cada resultado é conferido por uma segunda via de cálculo (o script para se houver divergência).

Uso:   python scripts/08_inferencia.py
Saída: output/inferencia/*.csv  e  output/inferencia/fig4_diferenca_bom_pessimo.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportions_ztest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F_BASE = os.path.join(ROOT, "data", "processed", "base_pareada.csv.gz")
OUT = os.path.join(ROOT, "output", "inferencia")
os.makedirs(OUT, exist_ok=True)

Z = stats.norm.ppf(0.975)
FAIXAS = ["Bom", "Regular", "Ruim", "Péssimo"]
PARES = [("Bom", "Regular"), ("Bom", "Ruim"), ("Bom", "Péssimo"), ("Regular", "Ruim"), ("Regular", "Péssimo"), ("Ruim", "Péssimo")]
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
    if not np.allclose(a, b, rtol=rtol, atol=0):
        sys.exit(f"DIVERGÊNCIA em {nome}: {a} x {b}")


def diferenca(x1, n1, x2, n2):
    """Diferença de proporções p1 - p2 (em p.p.), IC Wald, p (z combinado) e razão de proporções com IC."""
    p1, p2 = x1 / n1, x2 / n2
    d = p1 - p2
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    pc = (x1 + x2) / (n1 + n2)
    z = d / np.sqrt(pc * (1 - pc) * (1 / n1 + 1 / n2))
    p = 2 * stats.norm.sf(abs(z))
    # segunda via 1: qui-quadrado 2x2 sem correção; segunda via 2: statsmodels
    p_chi = stats.chi2_contingency([[x1, n1 - x1], [x2, n2 - x2]], correction=False)[1]
    p_sm = proportions_ztest([x1, x2], [n1, n2])[1]
    confere("p da diferença (qui-quadrado 2x2)", p, p_chi)
    confere("p da diferença (statsmodels)", p, p_sm)
    rr = p1 / p2
    se_log = np.sqrt((1 - p1) / x1 + (1 - p2) / x2)
    return dict(p1=100 * p1, p2=100 * p2, diff_pp=100 * d, ic_inf=100 * (d - Z * se), ic_sup=100 * (d + Z * se),
                z=z, p_bruto=p, razao=rr, razao_inf=rr * np.exp(-Z * se_log), razao_sup=rr * np.exp(Z * se_log))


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
                        v_cramer=np.sqrt(chi2 / n), esperado_minimo=esp.min())])
f1.to_csv(os.path.join(OUT, "f1_qui_quadrado.csv"), index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ F2
cont = {f: (int(tab.loc[f, 1]), int(tab.loc[f].sum())) for f in FAIXAS}
linhas = []
for a, c in PARES:
    r = diferenca(cont[a][0], cont[a][1], cont[c][0], cont[c][1])
    linhas.append(dict(par=f"{a} - {c}", n1=cont[a][1], n2=cont[c][1], **r))
f2 = pd.DataFrame(linhas)
f2["p_holm"] = multipletests(f2.p_bruto.values, method="holm")[1]
f2["rejeita_holm_5pct"] = f2.p_holm < 0.05
f2.to_csv(os.path.join(OUT, "f2_pares.csv"), index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ F3
por_nivel, homog = [], []
for nome, (col, niveis) in MODIFICADORES.items():
    ds, vs, ns = [], [], []
    for nv in niveis:
        sub = pa[pa[col] == nv]
        t = pd.crosstab(sub.faixa_ip, sub.fatal).reindex(FAIXAS).fillna(0)
        xb, nb = int(t.loc["Bom", 1]), int(t.loc["Bom"].sum())
        xp, npp = int(t.loc["Péssimo", 1]), int(t.loc["Péssimo"].sum())
        r = diferenca(xb, nb, xp, npp)
        chi_n, p_n, gl_n, esp_n = stats.chi2_contingency(t.values, correction=False)
        por_nivel.append(dict(modificador=nome, nivel=nv, n_nivel=len(sub), n_bom=nb, n_pessimo=npp, fatais_pessimo=xp,
                              qui2_4x2=chi_n, p_4x2=p_n, esperado_min_4x2=esp_n.min(), **r))
        pb, pp = xb / nb, xp / npp
        ds.append(pb - pp)
        vs.append(pb * (1 - pb) / nb + pp * (1 - pp) / npp)
    d, v = np.array(ds), np.array(vs)
    w = 1 / v
    dbar = (w * d).sum() / w.sum()
    Q = (w * (d - dbar) ** 2).sum()
    Q2 = (w * d**2).sum() - (w * d).sum() ** 2 / w.sum()  # segunda via: forma alternativa
    confere(f"F3 Q ({nome})", Q, Q2)
    homog.append(dict(modificador=nome, niveis=len(niveis), diff_ponderada_pp=100 * dbar, Q=Q, gl=len(niveis) - 1,
                      p_bruto=stats.chi2.sf(Q, len(niveis) - 1)))
f3_nivel = pd.DataFrame(por_nivel)
f3 = pd.DataFrame(homog)
f3["p_holm"] = multipletests(f3.p_bruto.values, method="holm")[1]
f3["rejeita_holm_5pct"] = f3.p_holm < 0.05
f3_nivel.to_csv(os.path.join(OUT, "f3_por_nivel.csv"), index=False, encoding="utf-8-sig")
f3.to_csv(os.path.join(OUT, "f3_homogeneidade.csv"), index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ figura: diferença Bom - Péssimo
geral = f2[f2.par == "Bom - Péssimo"].iloc[0]
rot = [("Todos os pareados", geral.diff_pp, geral.ic_inf, geral.ic_sup, n)]
for r in f3_nivel.itertuples():
    rot.append((f"{r.modificador}: {r.nivel}", r.diff_pp, r.ic_inf, r.ic_sup, r.n_bom + r.n_pessimo))
fig, ax = plt.subplots(figsize=(7, 5.6))
ypos = np.arange(len(rot))[::-1]
for y, (nm, d, lo, hi, nn) in zip(ypos, rot):
    ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="s" if nm.startswith("Todos") else "o", color="#1f4e79", capsize=3)
ax.axvline(0, color="gray", lw=1, ls=":")
ax.set_yticks(ypos, [r[0] for r in rot], fontsize=8)
ax.set_xlabel("Diferença na % de sinistros fatais: Bom menos Péssimo (p.p.), IC 95%")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_diferenca_bom_pessimo.png"), dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ terminal
pd.set_option("display.width", 220)
pd.set_option("display.float_format", lambda x: f"{x:.4g}")
print("F1\n", f1.to_string(index=False))
print("\nF2 (diferença em p.p.; p_holm sobre 6)\n", f2[["par", "p1", "p2", "diff_pp", "ic_inf", "ic_sup", "razao", "p_bruto", "p_holm"]].to_string(index=False))
print("\nF3 homogeneidade (Holm sobre 3)\n", f3.to_string(index=False))
print("\nF3 por nível (Bom - Péssimo)\n", f3_nivel[["modificador", "nivel", "n_bom", "n_pessimo", "fatais_pessimo", "p1", "p2", "diff_pp", "ic_inf", "ic_sup", "p_4x2", "esperado_min_4x2"]].to_string(index=False))
print("\nTodas as conferências por segunda via passaram.")
