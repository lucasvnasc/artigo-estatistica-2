"""Etapa 5: inferência principal, restrita aos métodos da disciplina (aulas 1 a 10 e ementa).

  F1  qui-quadrado de independência 4x2 (faixa do IP x sinistro fatal): teste de Pearson da ementa.
  F2  cada faixa comparada com a faixa Bom: diferença de proporções (média de uma variável 0/1) entre duas
      populações independentes, teste t de Welch (aula 10), com IC de 95%. Três comparações, sem correção de
      multiplicidade (o risco de falso positivo com três testes é declarado como limitação no artigo).
  F3  hipótese secundária: a diferença Bom - Péssimo dentro de cada nível do tipo de pista, do traçado e do uso
      do solo, com o mesmo teste e IC. Sem teste formal de homogeneidade: a leitura é pelos intervalos.

Convenções: bilateral, alfa = 0,05, IC de 95%. Diferença = proporção da faixa Bom menos a da outra faixa, em
pontos percentuais. Cada resultado é conferido por uma segunda via de cálculo (o script para se houver divergência).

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


def welch(x1, n1, x2, n2):
    """Diferença de médias de uma variável 0/1 (= diferença de proporções) entre dois grupos independentes.

    Teste t de Welch da aula 10: T = (m1 - m2) / raiz(S1²/n1 + S2²/n2), gl de Welch-Satterthwaite.
    """
    m1, m2 = x1 / n1, x2 / n2
    s1, s2 = m1 * (1 - m1) * n1 / (n1 - 1), m2 * (1 - m2) * n2 / (n2 - 1)  # variâncias amostrais (n - 1)
    v1, v2 = s1 / n1, s2 / n2
    ep = np.sqrt(v1 + v2)
    gl = (v1 + v2) ** 2 / (v1**2 / (n1 - 1) + v2**2 / (n2 - 1))
    d = m1 - m2
    t = d / ep
    p = 2 * stats.t.sf(abs(t), gl)
    tc = stats.t.ppf(0.975, gl)
    # segunda via: scipy sobre os dados 0/1
    a = np.r_[np.ones(x1), np.zeros(n1 - x1)]
    b = np.r_[np.ones(x2), np.zeros(n2 - x2)]
    r = stats.ttest_ind(a, b, equal_var=False)
    confere("t de Welch (scipy)", t, r.statistic)
    confere("p de Welch (scipy)", p, r.pvalue)
    return dict(p1=100 * m1, p2=100 * m2, diff_pp=100 * d, ep_pp=100 * ep, ic_inf=100 * (d - tc * ep),
                ic_sup=100 * (d + tc * ep), t=t, gl=gl, p=p)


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
    r = welch(cont[a][0], cont[a][1], cont[c][0], cont[c][1])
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
        r = welch(xb, nb, xp, npp)
        por_nivel.append(dict(modificador=nome, nivel=nv, n_nivel=len(sub), n_bom=nb, n_pessimo=npp,
                              fatais_pessimo=xp, **r))
f3_nivel = pd.DataFrame(por_nivel)
f3_nivel.to_csv(os.path.join(OUT, "f3_por_nivel.csv"), index=False, encoding="utf-8-sig")
# saídas de versões anteriores que usavam métodos fora da disciplina
for velho in ("f3_homogeneidade.csv",):
    if os.path.exists(os.path.join(OUT, velho)):
        os.remove(os.path.join(OUT, velho))

# ------------------------------------------------------------------ figura: diferença Bom - Péssimo
geral = f2[f2.par == "Bom - Péssimo"].iloc[0]
rot = [("Todos os pareados", geral.diff_pp, geral.ic_inf, geral.ic_sup)]
for r in f3_nivel.itertuples():
    rot.append((f"{r.modificador}: {r.nivel}", r.diff_pp, r.ic_inf, r.ic_sup))
fig, ax = plt.subplots(figsize=(7, 5.6))
ypos = np.arange(len(rot))[::-1]
for y, (nm, d, lo, hi) in zip(ypos, rot):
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
print("\nF1 observado x esperado\n", fe.to_string(index=False))
print("\nF2 (Bom menos cada faixa, p.p.; t de Welch)\n", f2[["par", "p1", "p2", "diff_pp", "ep_pp", "ic_inf", "ic_sup", "t", "gl", "p"]].to_string(index=False))
print("\nF3 por nível (Bom - Péssimo)\n", f3_nivel[["modificador", "nivel", "n_bom", "n_pessimo", "fatais_pessimo", "p1", "p2", "diff_pp", "ic_inf", "ic_sup", "t", "p"]].to_string(index=False))
print("\nTodas as conferências por segunda via passaram.")
