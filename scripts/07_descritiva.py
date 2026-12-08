"""Etapa 4: estatística descritiva e intervalos de confiança (sem testes de hipótese).

Segue a especificação da análise aprovada pela equipe em 2026-12-06:
  - amostra = sinistros pareados (pareado == True); desfecho = fatal (mortos > 0);
  - IC 95% normal para cada proporção, p ± 1,96·EP com EP = raiz(p(1-p)/n) (conteúdo das aulas 2 e 5),
    conferido por uma segunda via de cálculo;
  - traçado agrupado pela regra hierárquica da especificação.

Uso:   python scripts/07_descritiva.py
Saída: output/descritiva/*.csv  e  output/descritiva/fig1_*, fig2_* (.pdf e .png); a fig. 3 é gerada em 09_robustez.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F_BASE = os.path.join(ROOT, "data", "processed", "base_pareada.csv.gz")
OUT = os.path.join(ROOT, "output", "descritiva")
os.makedirs(OUT, exist_ok=True)

Z = 1.959963984540054  # quantil 0,975 da normal
FAIXAS = ["Bom", "Regular", "Ruim", "Péssimo"]


def ic_normal(x, n):
    """IC normal da proporção, p ± z·EP (via 1)."""
    p = x / n
    ep = np.sqrt(p * (1 - p) / n)
    return p - Z * ep, p + Z * ep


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
    """n, fatais, % fatais com IC normal e mortes por 100 sinistros, por grupo."""
    g = df.groupby(chaves, observed=True).agg(n=("id", "size"), fatais=("fatal", "sum"), mortos=("mortos", "sum")).reset_index()
    lo, hi = ic_normal(g.fatais.values, g.n.values)
    g["pct_fatais"] = 100 * g.fatais / g.n
    g["ic_inf"], g["ic_sup"] = 100 * lo, 100 * hi
    g["mortes_por_100"] = 100 * g.mortos / g.n
    # segunda via: statsmodels
    sm = np.array([proportion_confint(f, n, alpha=0.05, method="normal") for f, n in zip(g.fatais, g.n)]) * 100
    d = max(np.abs(sm[:, 0] - g.ic_inf).max(), np.abs(sm[:, 1] - g.ic_sup).max())
    checagens.append((rotulo, d))
    assert d < 1e-8, f"IC normal diverge entre as duas vias em {rotulo}: {d}"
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
# Estilo comum às figuras 1 a 5 (repetido em 08 e 09): Arial (modelo UFRN do artigo), vírgula decimal, PDF vetorial + PNG 300 dpi,
# tamanho físico igual à largura com que a figura entra no artigo (texto de 16 cm), para a fonte ficar >= 9 pt.
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 10,
                     "axes.labelsize": 10, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9,
                     "legend.title_fontsize": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "pdf.fonttype": 42, "axes.unicode_minus": True})
CM = 1 / 2.54
COR = "#1f4e79"
OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
MARCADORES = ["o", "s", "^", "D"]
LINHAS = ["-", "--", ":", "-."]


def br(v, casas):
    """Número com vírgula decimal e sinal de menos tipográfico (independe do locale do sistema)."""
    return f"{v:.{casas}f}".replace(".", ",").replace("-", "−")


EIXO_BR = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))


def salva(fig, nome):
    """Grava a mesma figura em PDF vetorial e em PNG 300 dpi."""
    fig.savefig(os.path.join(OUT, f"{nome}.pdf"), bbox_inches="tight", pad_inches=0.03, metadata={"CreationDate": None})
    fig.savefig(os.path.join(OUT, f"{nome}.png"), bbox_inches="tight", pad_inches=0.03, dpi=300)
    plt.close(fig)


g = t2[t2.variavel == "Faixa do IP"].set_index("nivel").loc[FAIXAS]
media_geral = 100 * pa.fatal.mean()

# Figura 1: % de sinistros com morte por faixa, IC 95% (entra no artigo com 0,75 da largura do texto = 12 cm)
fig, ax = plt.subplots(figsize=(12 * CM, 7.5 * CM), layout="constrained")
x = np.arange(4)
ax.errorbar(x, g.pct_fatais, yerr=[g.pct_fatais - g.ic_inf, g.ic_sup - g.pct_fatais], fmt="o", ms=5, color=COR, capsize=4)
for xi, p_ in enumerate(g.pct_fatais):
    ax.annotate(f"{br(p_, 2)}%", (xi, p_), textcoords="offset points", xytext=(8, 0), va="center", fontsize=9.5)
ax.axhline(media_geral, ls=":", color="gray", lw=1)
ax.text(3.55, media_geral, f"média geral ({br(media_geral, 2)}%)", fontsize=9, color="dimgray", va="bottom", ha="right")
ax.set_xticks(x, FAIXAS)
ax.set_xlim(-0.4, 3.6)
ax.yaxis.set_major_formatter(EIXO_BR)
ax.set_xlabel("Faixa do IP")
ax.set_ylabel("Sinistros com morte (%)")
salva(fig, "fig1_pct_fatais_por_faixa")

# Figura 2: % com morte por faixa dentro de cada nível (largura total do texto = 16 cm); mesma escala y nos três
# painéis, Okabe-Ito + marcador e traço próprios por nível (legível em preto e branco), legenda acima de cada painel
fig, axs = plt.subplots(1, 3, figsize=(16 * CM, 9.5 * CM), sharey=True, layout="constrained")
for ax, (col, nome) in zip(axs, (("tipo_pista", "Tipo de pista"), ("tracado", "Traçado"), ("urbano", "Uso do solo"))):
    d = t3[t3.modificador == nome]
    niveis = list(pa[col].value_counts().index)
    for i, nv in enumerate(niveis):
        dd = d[d.nivel == nv].set_index("faixa_ip").reindex(FAIXAS)
        off = (i - (len(niveis) - 1) / 2) * 0.09
        ax.errorbar(np.arange(4) + off, dd.pct_fatais, yerr=[dd.pct_fatais - dd.ic_inf, dd.ic_sup - dd.pct_fatais],
                    color=OKABE_ITO[i], marker=MARCADORES[i], ls=LINHAS[i], ms=4, lw=0.9, elinewidth=0.9, capsize=2,
                    label=nv)
    ax.set_xticks(range(4), FAIXAS, fontsize=9)
    ax.set_xlim(-0.45, 3.45)
    ax.yaxis.set_major_formatter(EIXO_BR)
    ax.legend(title=nome, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=1, frameon=False, borderaxespad=0,
              handlelength=2.2, columnspacing=0.8, handletextpad=0.4, alignment="left", fontsize=9)
axs[0].set_ylabel("Sinistros com morte (%)")
fig.supxlabel("Faixa do IP", fontsize=10)
salva(fig, "fig2_pct_fatais_faixa_por_modificador")

# A figura 3 (distribuição do IP por período da avaliação) passou para 09_robustez.py, que já define o período.
if os.path.exists(os.path.join(OUT, "fig3_distribuicao_ip.png")):
    os.remove(os.path.join(OUT, "fig3_distribuicao_ip.png"))

# ------------------------------------------------------------------ resumo no terminal
pd.set_option("display.width", 200)
print("Tabela 1: pareados x não pareados\n", t1.round(2).to_string())
print("\nTabela 2: % fatais com IC 95% (normal)\n", t2.round(2).to_string(index=False))
print("\nTabela 4: distribuição do IP\n", t4.round(1).to_string())
print("\nComposição de pista por faixa (%)\n", comp.to_string())
print(f"\nCélulas faixa x modificador com n < 500: {len(pequenas)}")
print(pequenas[["modificador", "nivel", "faixa_ip", "n", "fatais"]].to_string(index=False))
print("\nConferência do IC normal (fórmula x statsmodels), diferença máxima por tabela:")
for r, d in checagens:
    print(f"  {r}: {d:.2e}")
print("\nArquivos em", OUT)
sys.exit(0)
