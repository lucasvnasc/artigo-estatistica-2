"""Etapa 4: estatística descritiva e intervalos de confiança (sem testes de hipótese).

Segue a especificação da análise aprovada pela equipe em 2026-12-06:
  - amostra = sinistros pareados (pareado == True); desfecho = fatal (mortos > 0);
  - IC 95% de Wilson para cada proporção, conferido por uma segunda via de cálculo;
  - traçado agrupado pela regra hierárquica da especificação.

Uso:   python scripts/07_descritiva.py
Saída: output/descritiva/*.csv  e  output/descritiva/fig_*.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F_BASE = os.path.join(ROOT, "data", "processed", "base_pareada.csv.gz")
OUT = os.path.join(ROOT, "output", "descritiva")
os.makedirs(OUT, exist_ok=True)

Z = 1.959963984540054  # quantil 0,975 da normal
FAIXAS = ["Bom", "Regular", "Ruim", "Péssimo"]


def wilson(x, n):
    """IC de Wilson, fórmula fechada (via 1)."""
    p = x / n
    den = 1 + Z**2 / n
    ctr = (p + Z**2 / (2 * n)) / den
    hw = Z * np.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / den
    return ctr - hw, ctr + hw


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


b = pd.read_csv(F_BASE, parse_dates=["data"], low_memory=False)
b["tracado"] = b["tracado_via"].map(trac_grupo)
b["ano"] = b["data"].dt.year
b["urbano"] = b["uso_solo"].map({"Sim": "Urbano", "Não": "Rural"})
pa = b[b["pareado"]].copy()
pa["faixa_ip"] = pd.Categorical(pa["faixa_ip"].astype(str), categories=FAIXAS, ordered=True)
assert len(pa) == 185512, "base pareada diferente da auditada"
assert pa["fatal"].isin([0, 1]).all()
assert not pa[["tipo_pista", "tracado", "urbano"]].isna().any().any()

checagens = []


def tabela_prop(df, chaves, rotulo):
    """n, fatais, % fatais com IC de Wilson e mortes por 100 sinistros, por grupo."""
    g = df.groupby(chaves, observed=True).agg(n=("id", "size"), fatais=("fatal", "sum"), mortos=("mortos", "sum")).reset_index()
    lo, hi = wilson(g.fatais.values, g.n.values)
    g["pct_fatais"] = 100 * g.fatais / g.n
    g["ic_inf"], g["ic_sup"] = 100 * lo, 100 * hi
    g["mortes_por_100"] = 100 * g.mortos / g.n
    # segunda via: statsmodels
    sm = np.array([proportion_confint(f, n, alpha=0.05, method="wilson") for f, n in zip(g.fatais, g.n)]) * 100
    d = max(np.abs(sm[:, 0] - g.ic_inf).max(), np.abs(sm[:, 1] - g.ic_sup).max())
    checagens.append((rotulo, d))
    assert d < 1e-8, f"IC de Wilson diverge entre as duas vias em {rotulo}: {d}"
    return g


# ------------------------------------------------------------------ Tabela 1: pareados x não pareados (S8)
def perfil(df):
    r = {"n": len(df), "% fatais": 100 * df.fatal.mean(), "mortes por 100 sinistros": 100 * df.mortos.sum() / len(df)}
    for col in ("tipo_pista", "tracado", "urbano"):
        for k, v in (100 * df[col].value_counts(normalize=True)).items():
            r[f"% {col}: {k}"] = v
    return pd.Series(r)


t1 = pd.concat({"Pareados": perfil(pa), "Não pareados": perfil(b[~b["pareado"]]), "Todos": perfil(b)}, axis=1)
t1.round(2).to_csv(os.path.join(OUT, "t1_pareados_vs_nao_pareados.csv"), encoding="utf-8-sig")

# ------------------------------------------------------------------ Tabela 2: % fatais com IC
t2 = pd.concat([tabela_prop(pa.assign(todos="Todos os pareados"), ["todos"], "geral").rename(columns={"todos": "nivel"}).assign(variavel="Geral"),
                tabela_prop(pa, ["faixa_ip"], "faixa").rename(columns={"faixa_ip": "nivel"}).assign(variavel="Faixa do IP"),
                tabela_prop(pa, ["tipo_pista"], "pista").rename(columns={"tipo_pista": "nivel"}).assign(variavel="Tipo de pista"),
                tabela_prop(pa, ["tracado"], "tracado").rename(columns={"tracado": "nivel"}).assign(variavel="Traçado"),
                tabela_prop(pa, ["urbano"], "uso").rename(columns={"urbano": "nivel"}).assign(variavel="Uso do solo")],
               ignore_index=True)
t2 = t2[["variavel", "nivel", "n", "fatais", "pct_fatais", "ic_inf", "ic_sup", "mortes_por_100"]]
t2.round(3).to_csv(os.path.join(OUT, "t2_pct_fatais_ic.csv"), index=False, encoding="utf-8-sig")

# ------------------------------------------------------------------ Tabela 3: faixa x modificador (descritivo)
partes = []
for col, nome in (("tipo_pista", "Tipo de pista"), ("tracado", "Traçado"), ("urbano", "Uso do solo")):
    g = tabela_prop(pa, ["faixa_ip", col], f"faixa x {col}").rename(columns={col: "nivel"})
    g.insert(0, "modificador", nome)
    partes.append(g)
t3 = pd.concat(partes, ignore_index=True)
t3 = t3[["modificador", "nivel", "faixa_ip", "n", "fatais", "pct_fatais", "ic_inf", "ic_sup"]]
t3.round(3).to_csv(os.path.join(OUT, "t3_faixa_por_modificador.csv"), index=False, encoding="utf-8-sig")
pequenas = t3[t3.n < 500]

# ------------------------------------------------------------------ Tabela 4: distribuição do IP
q = [0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
t4 = pd.DataFrame({k: pa.ip.describe(percentiles=q) if k == "Todos" else pa[pa.fatal == v].ip.describe(percentiles=q)
                   for k, v in (("Todos", None), ("Não fatais", 0), ("Fatais", 1))})
t4.round(2).to_csv(os.path.join(OUT, "t4_distribuicao_ip.csv"), encoding="utf-8-sig")
ip_disc = pd.Series({"valores distintos do IP": pa.ip.nunique(), "todos múltiplos de 2,5": bool((pa.ip % 2.5 == 0).all()),
                     "% com IP = 0": 100 * (pa.ip == 0).mean(), "% com IP = 100": 100 * (pa.ip == 100).mean(),
                     "% fatais com IP = 0": 100 * pa[pa.ip == 0].fatal.mean(), "% fatais com IP = 100": 100 * pa[pa.ip == 100].fatal.mean()})
ip_disc.to_csv(os.path.join(OUT, "t6_ip_discreto.csv"), encoding="utf-8-sig", header=["valor"])
print("\nIP é discreto:\n", ip_disc.to_string())
comp = pa.groupby("faixa_ip", observed=True).tipo_pista.value_counts(normalize=True).mul(100).unstack().round(1)
comp.to_csv(os.path.join(OUT, "t5_composicao_pista_por_faixa.csv"), encoding="utf-8-sig")

# ------------------------------------------------------------------ Figuras
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
COR = "#1f4e79"
g = t2[t2.variavel == "Faixa do IP"].set_index("nivel").loc[FAIXAS]

fig, ax = plt.subplots(figsize=(6, 3.8))
x = np.arange(4)
ax.errorbar(x, g.pct_fatais, yerr=[g.pct_fatais - g.ic_inf, g.ic_sup - g.pct_fatais], fmt="o", color=COR, capsize=4)
for xi, (p_, n_) in enumerate(zip(g.pct_fatais, g.n)):
    ax.annotate(f"{p_:.2f}%\n(n = {n_:,.0f})".replace(",", "."), (xi, p_), textcoords="offset points", xytext=(14, -4), fontsize=8)
ax.axhline(100 * pa.fatal.mean(), ls=":", color="gray", lw=1)
ax.text(3.45, 100 * pa.fatal.mean(), "média", fontsize=8, color="gray", va="bottom", ha="right")
ax.set_xticks(x, FAIXAS)
ax.set_xlim(-0.4, 3.5)
ax.set_xlabel("Faixa do IP (Res. DNIT 5/2022)")
ax.set_ylabel("Sinistros com morte (%)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_pct_fatais_por_faixa.png"), dpi=200)
plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.8), sharey=False)
for ax, (col, nome) in zip(axs, (("tipo_pista", "Tipo de pista"), ("tracado", "Traçado"), ("urbano", "Uso do solo"))):
    d = t3[t3.modificador == nome]
    niveis = list(pa[col].value_counts().index)
    for i, nv in enumerate(niveis):
        dd = d[d.nivel == nv].set_index("faixa_ip").reindex(FAIXAS)
        off = (i - (len(niveis) - 1) / 2) * 0.16
        ax.errorbar(np.arange(4) + off, dd.pct_fatais, yerr=[dd.pct_fatais - dd.ic_inf, dd.ic_sup - dd.pct_fatais],
                    fmt="o-", ms=3.5, lw=0.8, capsize=2, label=nv)
    ax.set_xticks(range(4), FAIXAS, fontsize=8)
    ax.set_title(nome, fontsize=10)
    ax.legend(fontsize=7, frameon=False)
axs[0].set_ylabel("Sinistros com morte (%)")
fig.supxlabel("Faixa do IP", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_pct_fatais_faixa_por_modificador.png"), dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 3.8))
# o IP só assume múltiplos de 2,5: uma barra por valor possível, centrada nele (vazios são vazios reais)
ax.hist(pa.ip, bins=np.arange(-1.25, 101.3, 2.5), color=COR, edgecolor="white")
for lim in (30, 50, 70):
    ax.axvline(lim, ls="--", color="firebrick", lw=1)
ax.set_yscale("log")
ax.set_xlabel("IP medido antes do sinistro (0 = melhor, 100 = pior)")
ax.set_ylabel("Sinistros (escala log)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_distribuicao_ip.png"), dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ resumo no terminal
pd.set_option("display.width", 200)
print("Tabela 1: pareados x não pareados\n", t1.round(2).to_string())
print("\nTabela 2: % fatais com IC 95% (Wilson)\n", t2.round(2).to_string(index=False))
print("\nTabela 4: distribuição do IP\n", t4.round(1).to_string())
print("\nComposição de pista por faixa (%)\n", comp.to_string())
print(f"\nCélulas faixa x modificador com n < 500: {len(pequenas)}")
print(pequenas[["modificador", "nivel", "faixa_ip", "n", "fatais"]].to_string(index=False))
print("\nConferência do IC de Wilson (fórmula fechada x statsmodels), diferença máxima por tabela:")
for r, d in checagens:
    print(f"  {r}: {d:.2e}")
print("\nArquivos em", OUT)
sys.exit(0)
