"""App de exploração: condição do pavimento (IP) e proporção de sinistros com morte.

Lê a base agregada pequena data/processed/app_agregado.csv (gerada por scripts/11_base_app.py) e mostra, para o recorte
escolhido, a proporção de sinistros fatais em cada faixa do IP com intervalo de confiança normal de 95% (p ± 1,96·EP).

Uso:  streamlit run app.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from statsmodels.stats.proportion import proportion_confint

FAIXAS = ["Bom", "Regular", "Ruim", "Péssimo"]
LIMITES = {"Bom": "IP abaixo de 30", "Regular": "IP de 30 a 50", "Ruim": "IP de 50 a 70", "Péssimo": "IP de 70 ou mais"}
DADOS = Path(__file__).resolve().parent / "data" / "processed" / "app_agregado.csv"
N_MIN = 500  # abaixo disso, avisar que a faixa tem poucos sinistros no recorte

st.set_page_config(page_title="Pavimento e sinistros com morte", layout="wide")


@st.cache_data
def carrega():
    return pd.read_csv(DADOS)


def tabela_por_faixa(df):
    g = df.groupby("faixa").agg(n=("n", "sum"), fatais=("fatais", "sum"), mortos=("mortos", "sum")).reindex(FAIXAS).fillna(0)
    g = g.astype(int)
    com_n = g["n"] > 0
    g["pct_fatais"] = np.where(com_n, 100 * g["fatais"] / g["n"].where(com_n, 1), np.nan)
    lo = np.full(len(g), np.nan)
    hi = np.full(len(g), np.nan)
    if com_n.any():
        ic = proportion_confint(g.loc[com_n, "fatais"], g.loc[com_n, "n"], alpha=0.05, method="normal")
        lo[com_n.values], hi[com_n.values] = 100 * np.asarray(ic[0]), 100 * np.asarray(ic[1])
    g["ic_inf"], g["ic_sup"] = lo, hi
    return g


def contraste(g, a="Bom", c="Péssimo"):
    """Diferença de proporções a - c, em pontos percentuais, com IC normal (duas médias, amostras grandes)."""
    if g.loc[a, "n"] == 0 or g.loc[c, "n"] == 0:
        return None
    p1, p2 = g.loc[a, "fatais"] / g.loc[a, "n"], g.loc[c, "fatais"] / g.loc[c, "n"]
    se = np.sqrt(p1 * (1 - p1) / g.loc[a, "n"] + p2 * (1 - p2) / g.loc[c, "n"])
    d = p1 - p2
    return 100 * d, 100 * (d - 1.959964 * se), 100 * (d + 1.959964 * se)


st.title("Condição do pavimento e sinistros com morte")
st.caption("Rodovias federais, sinistros da PRF (2021 a out/2026) pareados com a avaliação do DNIT anterior ao sinistro. "
           "Estatística Econômica II, UFRN.")

dados = carrega()

with st.sidebar:
    st.header("Recorte")
    pistas = st.multiselect("Tipo de pista", sorted(dados["pista"].unique()), default=sorted(dados["pista"].unique()))
    tracados = st.multiselect("Traçado", sorted(dados["tracado"].unique()), default=sorted(dados["tracado"].unique()))
    usos = st.multiselect("Uso do solo", sorted(dados["urbano"].unique()), default=sorted(dados["urbano"].unique()))
    a0, a1 = int(dados["ano"].min()), int(dados["ano"].max())
    anos = st.slider("Ano do sinistro", a0, a1, (a0, a1))
    st.caption("Faixas do IP, Res. DNIT n. 5/2022: " + "; ".join(f"{k} ({v})" for k, v in LIMITES.items()) + ".")

sel = dados[dados["pista"].isin(pistas) & dados["tracado"].isin(tracados) & dados["urbano"].isin(usos)
            & dados["ano"].between(*anos)]
if sel.empty or sel["n"].sum() == 0:
    st.warning("Nenhum sinistro no recorte escolhido. Amplie os filtros na barra lateral.")
    st.stop()

g = tabela_por_faixa(sel)

c1, c2, c3 = st.columns(3)
c1.metric("Sinistros no recorte", f"{int(g['n'].sum()):,}".replace(",", "."))
c2.metric("Sinistros com morte", f"{int(g['fatais'].sum()):,}".replace(",", "."))
c3.metric("% com morte no recorte", f"{100 * g['fatais'].sum() / g['n'].sum():.2f}%".replace(".", ","))

esq, dir_ = st.columns([1, 1])
with esq:
    fig, ax = plt.subplots(figsize=(6, 3.8))
    x = np.arange(len(FAIXAS))
    ok = g["n"].values > 0
    ax.errorbar(x[ok], g["pct_fatais"].values[ok],
                yerr=[(g["pct_fatais"] - g["ic_inf"]).values[ok], (g["ic_sup"] - g["pct_fatais"]).values[ok]],
                fmt="o", color="#1f4e79", capsize=4)
    ax.axhline(100 * g["fatais"].sum() / g["n"].sum(), ls=":", color="gray", lw=1)
    ax.set_xticks(x, FAIXAS)
    ax.set_xlim(-0.4, len(FAIXAS) - 0.6)
    ax.set_xlabel("Faixa do IP")
    ax.set_ylabel("Sinistros com morte (%)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Pontos: proporção observada; barras: IC de 95%; linha pontilhada: proporção do recorte inteiro.")

with dir_:
    vista = g.copy()
    vista["Faixa"] = vista.index
    vista = vista.rename(columns={"n": "Sinistros", "fatais": "Com morte", "pct_fatais": "% com morte",
                                  "ic_inf": "IC inf.", "ic_sup": "IC sup."})
    st.dataframe(vista[["Faixa", "Sinistros", "Com morte", "% com morte", "IC inf.", "IC sup."]].round(2),
                 hide_index=True, width="stretch")
    pequenas = [f for f in FAIXAS if 0 < g.loc[f, "n"] < N_MIN]
    vazias = [f for f in FAIXAS if g.loc[f, "n"] == 0]
    if pequenas:
        st.warning(f"Poucos sinistros (menos de {N_MIN}) em: {', '.join(pequenas)}. O intervalo é muito largo.")
    if vazias:
        st.info(f"Sem sinistros no recorte em: {', '.join(vazias)}.")

st.subheader("Bom menos Péssimo")
ct = contraste(g)
if ct is None:
    st.info("O contraste precisa de sinistros nas faixas Bom e Péssimo.")
else:
    d, lo, hi = ct
    txt = f"{d:+.2f} (IC 95%: {lo:+.2f} a {hi:+.2f})".replace(".", ",") + " p.p."
    st.metric("Diferença na % de sinistros com morte", txt)
    if lo > 0 or hi < 0:
        st.write("O intervalo não inclui o zero neste recorte. Lembre que ele supõe sinistros independentes.")
    else:
        st.write("O intervalo inclui o zero neste recorte.")

with st.expander("Como ler este app"):
    st.markdown(
        "- **É uma associação, não um efeito.** O pavimento não foi atribuído ao acaso, e velocidade, tráfego e sinalização "
        "não estão na base.\n"
        "- **Os intervalos aqui supõem sinistros independentes.** Sinistros do mesmo trecho não são, então eles são otimistas. "
        "O artigo trata essa dependência como limitação.\n"
        "- **A amostra são os sinistros pareados:** apenas os ocorridos em trechos avaliados pelo DNIT com avaliação de até "
        "365 dias antes (45,9% dos sinistros da PRF no período). Não vale para as demais rodovias.\n"
        "- **Desfecho:** sinistro com ao menos uma morte registrada no local. Uma proporção menor de fatais em pavimento pior "
        "pode vir de mais sinistros leves (efeito do denominador), e não de menos mortes.\n"
        "- Os testes e as análises de sensibilidade estão no artigo e em `output/`."
    )
