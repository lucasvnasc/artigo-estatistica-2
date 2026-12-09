"""App do artigo: condição do pavimento (IP) e proporção de sinistros com morte.

Cada aba responde a uma pergunta do artigo, sempre na mesma ordem: números-chave, resposta em uma frase, gráfico,
teste e um expansor com detalhes. A aba Explorar permite o uso exploratório citado no artigo: a % de sinistros com
morte por faixa do IP com filtros por tipo de pista, traçado, uso do solo e ano do sinistro.
Lê só bases agregadas (nenhum registro individual):
- data/processed/app_agregado.csv e data/processed/app_ip.csv, geradas por scripts/11_base_app.py;
- output/robustez/sensibilidades.csv e output/robustez/diagnostico_exploratorio_periodo.csv, geradas por
  scripts/09_robustez.py.

Os intervalos de confiança seguem o artigo: aproximação normal, com variâncias separadas p(1 − p)/n (Bussab e Morettin, eq. 13.35).

Uso:  streamlit run app.py
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

RAIZ = Path(__file__).resolve().parent
F_AG = RAIZ / "data" / "processed" / "app_agregado.csv"
F_IP = RAIZ / "data" / "processed" / "app_ip.csv"
F_SENS = RAIZ / "output" / "robustez" / "sensibilidades.csv"
F_DIAG = RAIZ / "output" / "robustez" / "diagnostico_exploratorio_periodo.csv"

FAIXAS = ["Bom", "Regular", "Ruim", "Péssimo"]
CORES = ["#3b75af", "#e3b52f", "#e07b39", "#b2182b"]
PERIODOS = ["Até 2023", "2024 em diante"]
CINZA, VERMELHO = "#6b6f7b", "#b2182b"
Z95 = 1.96
TOTAL_PRF = 403882  # sinistros da PRF de jan/2021 a out/2026 (scripts/03_padronizar_prf.py)
PERIODO_SINISTROS = "jan/2021 a out/2026"
N_MIN = 500  # abaixo disso, ponto vazado: intervalo largo
LOCALE = {"number": {"decimal": ",", "thousands": ".", "grouping": [3], "currency": ["R$ ", ""]}}

st.set_page_config(page_title="Pavimento e sinistros com morte", layout="wide")
ESCURO = getattr(getattr(st.context, "theme", None), "type", "light") == "dark"
INK, MUDO = ("#fafafa", "#a3a8b8") if ESCURO else ("#31333f", "#5f6170")
st.markdown("""<style>
.kp{display:grid;grid-template-columns:repeat(var(--c),minmax(0,1fr));gap:12px;margin:0 0 14px}
.kp div{border:1px solid rgba(128,128,128,.35);border-radius:10px;padding:10px 14px}
.kp div.key{border-color:currentColor}
.kp span{display:block;font-size:.85rem;opacity:.75;line-height:1.3}
.kp b{display:block;font-size:1.6rem;font-weight:600;line-height:1.25}
.kp b.sm{font-size:1.25rem}
.kp small{display:block;font-size:.8rem;opacity:.75}
.ans{font-size:1.1rem;line-height:1.4;border-left:4px solid #ff4b4b;padding-left:12px;margin:0 0 18px;max-width:70ch}
.stat{background:rgba(128,128,128,.12);border-radius:10px;padding:12px 14px;margin-bottom:12px}
.stat span{display:block;font-size:.75rem;text-transform:uppercase;letter-spacing:.04em;opacity:.7}
.stat b{display:block;font-size:1.05rem;margin-top:2px}
.stat p{margin:.4rem 0 0;font-size:.9rem;opacity:.8}
.pan dl{display:grid;grid-template-columns:auto auto;gap:4px 12px;margin:0}
.pan dt{opacity:.7}.pan dd{margin:0;text-align:right;font-weight:600}
.flow{display:grid;grid-template-columns:1fr auto 1fr auto 1fr;gap:10px;align-items:center;margin-bottom:16px}
.flow>i{font-style:normal;opacity:.6;font-size:1.4rem}
@media(max-width:640px){.kp{grid-template-columns:1fr 1fr}.flow{grid-template-columns:1fr}.flow>i{text-align:center;transform:rotate(90deg)}}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- formatação e estatística
def fmt(x, d=0):
    s = f"{abs(x):,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return ("−" if x < 0 and round(abs(x), d) > 0 else "") + s


def pfmt(p):
    return "p < 0,001" if p < 0.001 else f"p = {fmt(p, 3)}"


def ic(lo, hi):
    return f"IC {fmt(lo, 2)} a {fmt(hi, 2)}"


def prop(f, n):
    """% com morte e erro-padrão (em p.p.), como no artigo."""
    p = f / n
    se = np.sqrt(p * (1 - p) / n)
    return 100 * p, 100 * se


def dif(g, a="Bom", c="Péssimo"):
    pa, sa = prop(g.loc[a, "fatais"], g.loc[a, "n"])
    pc, sc = prop(g.loc[c, "fatais"], g.loc[c, "n"])
    d, se = pa - pc, np.hypot(sa, sc)
    return {"d": d, "lo": d - Z95 * se, "hi": d + Z95 * se, "se": se}


def zdif(a, b):
    z = (a["d"] - b["d"]) / np.hypot(a["se"], b["se"])
    return z, 2 * stats.norm.sf(abs(z))


def por_faixa(df):
    return df.groupby("faixa")[["n", "fatais"]].sum().reindex(FAIXAS, fill_value=0)


def qui2(g):
    t = np.column_stack([g["fatais"], g["n"] - g["fatais"]])
    x, p, gl, esp = stats.chi2_contingency(t, correction=False)
    return x, p, gl


def mqo(ipd):
    """Regressão linear da ocorrência de morte (0/1) sobre o IP, a partir dos agregados."""
    n, x, y = ipd["n"].sum(), ipd["ip"], ipd["fatais"]
    sx, sxx, sy, sxy = (x * ipd["n"]).sum(), (x * x * ipd["n"]).sum(), y.sum(), (x * y).sum()
    cx = sxx - sx * sx / n
    b1 = (sxy - sx * sy / n) / cx
    b0 = (sy - b1 * sx) / n
    ssr = sy - b0 * sy - b1 * sxy
    se1 = np.sqrt(ssr / (n - 2) / cx)
    r2 = 1 - ssr / (sy - sy * sy / n)
    return b0, b1, se1, r2


# ---------------------------------------------------------------- blocos visuais
def html(s):
    st.markdown(s, unsafe_allow_html=True)


def kpis(itens, cols=3):
    """itens: (rótulo, valor, linha de baixo, destaque)."""
    cel = "".join(f'<div class="{"key" if k else ""}"><span>{a}</span><b>{b}</b>{f"<small>{c}</small>" if c else ""}</div>'
                  for a, b, c, k in itens)
    html(f'<div class="kp" style="--c:{cols}">{cel}</div>')


def resposta(veredito, frase):
    html(f'<p class="ans"><b>{veredito}</b> {frase}</p>')


def selo(rotulo, valor, texto=""):
    html(f'<div class="stat"><span>{rotulo}</span><b>{valor}</b>{f"<p>{texto}</p>" if texto else ""}</div>')


def cor_faixa(legenda=True):
    return alt.Color("faixa:N", scale=alt.Scale(domain=FAIXAS, range=CORES),
                     legend=alt.Legend(title=None, orient="bottom", direction="horizontal") if legenda else None)


def grafico(ch, **kw):
    return st.altair_chart(ch.configure(locale=LOCALE).configure_view(stroke=None), width="stretch", **kw)


def tabela_faixas(blocos):
    linhas = []
    for rot, g in blocos:
        tot = g["n"].sum()
        for f in FAIXAS:
            p, se = prop(g.loc[f, "fatais"], g.loc[f, "n"])
            linhas.append({"Recorte": rot, "Faixa": f, "Sinistros": fmt(g.loc[f, "n"]),
                           "% dos sinistros": fmt(100 * g.loc[f, "n"] / tot, 1) + "%", "Com morte": fmt(g.loc[f, "fatais"]),
                           "% com morte": fmt(p, 2) + "%", "IC de 95%": f"{fmt(p - Z95 * se, 2)} a {fmt(p + Z95 * se, 2)}"})
    st.dataframe(pd.DataFrame(linhas), hide_index=True, width="stretch")


# ---------------------------------------------------------------- gráficos
def mosaico(g, ymax, titulo=None, destaque=None, altura=340):
    """Largura = parte dos sinistros; altura = % com morte com IC; área = sinistros com morte."""
    tot, fat = g["n"].sum(), g["fatais"].sum()
    d = g.reset_index()
    d = d[d["n"] > 0].copy()
    d["parte"] = 100 * d["n"] / tot
    d["x1"] = d["parte"].cumsum()
    d["x0"] = d["x1"] - d["parte"]
    d["x1g"] = d["x1"] - 0.35
    d["xm"] = (d["x0"] + d["x1g"]) / 2
    pe = [prop(f, n) for f, n in zip(d["fatais"], d["n"])]
    d["pct"] = [p for p, _ in pe]
    d["lo"] = [p - Z95 * s for p, s in pe]
    d["hi"] = [p + Z95 * s for p, s in pe]
    d["t_pct"] = [fmt(p, 2) + "%" if w >= 8 else "" for p, w in zip(d["pct"], d["parte"])]
    d["t_f"] = [(fmt(f) + (" com morte" if w >= 20 else "")) if w >= 6 else "" for f, w in zip(d["fatais"], d["parte"])]
    d["Sinistros"] = d["n"].map(fmt)
    d["Parte dos sinistros"] = d["parte"].map(lambda v: fmt(v, 1) + "%")
    d["Com morte"] = d["fatais"].map(fmt)
    d["% com morte"] = [f"{fmt(p, 2)}% ({ic(a, b)})" for p, a, b in zip(d["pct"], d["lo"], d["hi"])]
    tip = ["faixa:N", "Sinistros:N", "Parte dos sinistros:N", "Com morte:N", "% com morte:N"]
    x = alt.X("x0:Q", scale=alt.Scale(domain=[0, 100], nice=False), title="Parte dos sinistros (%)",
              axis=alt.Axis(values=[0, 25, 50, 75, 100]))
    y = alt.Y("pct:Q", scale=alt.Scale(domain=[0, ymax], nice=False), title="% de sinistros com morte")
    base = alt.Chart(d)
    op = alt.condition(f"datum.faixa == '{destaque}'", alt.value(1), alt.value(0.3)) if destaque else alt.value(1)
    rect = base.mark_rect().encode(x=x, x2="x1g:Q", y=y, y2=alt.datum(0), color=cor_faixa(), opacity=op, tooltip=tip)
    barra = base.mark_rule(strokeWidth=1.5).encode(x="xm:Q", y="lo:Q", y2="hi:Q", color=alt.value(INK))
    topo = base.mark_text(dy=-8, fontSize=12, color=INK).encode(x="xm:Q", y="hi:Q", text="t_pct:N")
    dentro = base.mark_text(dy=-8, baseline="bottom", color="white", fontWeight="bold", fontSize=12).encode(
        x="xm:Q", y=alt.datum(0), text="t_f:N")
    geral = 100 * fat / tot
    ref = alt.Chart(pd.DataFrame({"y": [geral], "t": [f"{fmt(geral, 2)}% geral"]}))
    linha = ref.mark_rule(strokeDash=[5, 4]).encode(y="y:Q", color=alt.value(MUDO))
    ch = alt.layer(rect, barra, topo, dentro, linha).properties(height=altura)
    return ch.properties(title=titulo) if titulo else ch


def contagem(g):
    d = g.reset_index()
    d["t"] = d["fatais"].map(fmt)
    b = alt.Chart(d).encode(x=alt.X("faixa:N", sort=FAIXAS, title="Faixa do IP", axis=alt.Axis(labelAngle=0)),
                            y=alt.Y("fatais:Q", title="Sinistros com morte"))
    return alt.layer(b.mark_bar().encode(color=cor_faixa()), b.mark_text(dy=-8, color=INK).encode(text="t:N")).properties(height=340)


def forest(d, ref, ordem_grupos=None):
    """Diferença Bom − Péssimo com IC. d: rotulo, d, lo, hi, n_pes e, opcionais, grupo, flag e vazado.

    Com a coluna grupo, cada grupo ganha uma linha de título em negrito e os níveis ficam recuados."""
    d = d.copy()
    if "vazado" not in d:
        d["vazado"] = d["n_pes"] < N_MIN
    d["cor"] = np.where(d["flag"], VERMELHO, CINZA) if "flag" in d else CINZA
    d["t"] = d["d"].map(lambda v: fmt(v, 2))
    d["Diferença"] = [f"{fmt(a, 2)} p.p. ({ic(b, c)})" for a, b, c in zip(d["d"], d["lo"], d["hi"])]
    d["Sinistros na Péssimo"] = d["n_pes"].map(fmt)
    grupos = []
    if "grupo" in d and d["grupo"].nunique() > 1:
        grupos = ordem_grupos or list(dict.fromkeys(d["grupo"]))
        d["rotulo"] = " " + d["rotulo"]
        linhas = []
        for g in grupos:
            linhas.append(pd.DataFrame([{"rotulo": g}]))
            linhas.append(d[d["grupo"] == g])
        d = pd.concat(linhas, ignore_index=True)
    lo, hi = np.floor(min(-1, d["lo"].min()) * 2) / 2, np.ceil(max(1, d["hi"].max()) * 2) / 2
    esc, tit = alt.Scale(domain=[lo, hi], nice=False), "Diferença Bom − Péssimo (p.p.)"
    negrito = alt.expr(f"indexof({list(grupos)}, datum.value) >= 0 ? 'bold' : 'normal'")
    y = alt.Y("rotulo:N", sort=list(d["rotulo"]), scale=alt.Scale(domain=list(d["rotulo"])), title=None,
              axis=alt.Axis(labelLimit=220, labelFontSize=13, labelFontWeight=negrito, ticks=False, domain=False))
    tip = ["rotulo:N", "Diferença:N", "Sinistros na Péssimo:N"]
    b = alt.Chart(d).encode(y=y).transform_filter("isValid(datum.d)")
    camadas = [
        alt.Chart(d).mark_rule(color="#999", strokeWidth=1.2).encode(x=alt.datum(0)),
        alt.Chart(d).mark_rule(color=CINZA, strokeDash=[5, 4]).encode(x=alt.datum(ref)),
        b.mark_rule(strokeWidth=2.5).encode(x=alt.X("lo:Q", scale=esc, title=tit), x2="hi:Q",
                                            color=alt.Color("cor:N", scale=None)),
        b.mark_point(size=110, strokeWidth=2, opacity=1).encode(
            x=alt.X("d:Q", scale=esc, title=tit), color=alt.Color("cor:N", scale=None),
            fill=alt.condition("datum.vazado", alt.value("transparent"), alt.Fill("cor:N", scale=None)), tooltip=tip),
        b.mark_text(align="left", dx=8, fontSize=12, color=INK).encode(x="hi:Q", text="t:N"),
    ]
    return alt.layer(*camadas).properties(height=alt.Step(30))


# ---------------------------------------------------------------- dados
def versao_dados():
    """Data e tamanho dos arquivos: quando uma base muda, o cache é refeito."""
    return tuple((f.stat().st_mtime_ns, f.stat().st_size) for f in (F_AG, F_IP, F_SENS, F_DIAG))


@st.cache_data
def carrega(versao):
    ag = pd.read_csv(F_AG)
    ipd = pd.read_csv(F_IP)
    sens = pd.read_csv(F_SENS, encoding="utf-8-sig")
    diag = pd.read_csv(F_DIAG, encoding="utf-8-sig").set_index("subamostra")
    return ag, ipd, sens, diag


ag, ipd, sens, diag = carrega(versao_dados())
G = por_faixa(ag)
GP = {p: por_faixa(ag[ag["periodo"] == p]) for p in PERIODOS}
N, F = int(G["n"].sum()), int(G["fatais"].sum())
dA = dif(G)
dP = {p: dif(GP[p]) for p in PERIODOS}

# ---------------------------------------------------------------- topo
st.title("Condição do pavimento e sinistros com morte")
st.caption("Sinistros da PRF em rodovias federais avaliadas pelo DNIT · Estatística Econômica II, UFRN")
html('<div class="kp" style="--c:4">'
     f'<div><span>Sinistros pareados</span><b>{fmt(N)}</b></div>'
     f'<div><span>Com morte</span><b>{fmt(F)}</b></div>'
     f'<div><span>% com morte</span><b>{fmt(100 * F / N, 2)}%</b></div>'
     f'<div><span>Período dos sinistros</span><b class="sm">{PERIODO_SINISTROS}</b></div></div>')

t1, t2, t3, t4, tx, t5 = st.tabs(["Faixas", "Período", "Tipo de via", "Robustez", "Explorar", "Sobre os dados"])

# ---------------------------------------------------------------- 1. Faixas
with t1:
    st.subheader("A % de sinistros com morte difere entre as faixas do IP?")
    pb, sb = prop(G.loc["Bom", "fatais"], G.loc["Bom", "n"])
    pp, sp = prop(G.loc["Péssimo", "fatais"], G.loc["Péssimo", "n"])
    kpis([("% com morte na faixa Bom", fmt(pb, 2) + "%", ic(pb - Z95 * sb, pb + Z95 * sb), False),
          ("% com morte na faixa Péssimo", fmt(pp, 2) + "%", ic(pp - Z95 * sp, pp + Z95 * sp), False),
          ("Diferença Bom − Péssimo", fmt(dA["d"], 2) + " p.p.", ic(dA["lo"], dA["hi"]), True)])
    resposta("Sim, mas ao contrário do esperado:", "o pavimento Péssimo tem a menor % de sinistros com morte.")

    esq, dir_ = st.columns([2, 1], gap="medium")
    with dir_:
        painel = st.container(border=True)
        with painel:
            escolha = st.segmented_control("Ver os números da faixa", FAIXAS, key="faixa1")
    with esq, st.container(border=True):
        modo = st.segmented_control("Modo do gráfico", ["Mosaico", "Contagem"], default="Mosaico", key="modo1",
                                    label_visibility="collapsed") or "Mosaico"
        if modo == "Mosaico":
            st.markdown("**Quanto pesa cada faixa e quão letal ela é**")
            grafico(mosaico(G, 12, destaque=escolha))
            st.caption(f"Traço: IC de 95%. Linha tracejada: % geral ({fmt(100 * F / N, 2)}%).")
        else:
            st.markdown("**Sinistros com morte por faixa (leitura enganosa)**")
            grafico(contagem(G))
            st.caption("A Bom parece a mais perigosa só porque concentra a maior parte dos sinistros.")
    with dir_:
        with painel:
            if escolha in FAIXAS:
                p, s = prop(G.loc[escolha, "fatais"], G.loc[escolha, "n"])
                linhas = (f"<dt>Parte dos sinistros</dt><dd>{fmt(100 * G.loc[escolha, 'n'] / N, 1)}%</dd>"
                          f"<dt>Sinistros com morte</dt><dd>{fmt(G.loc[escolha, 'fatais'])}</dd>"
                          f"<dt>% com morte</dt><dd>{fmt(p, 2)}%</dd>"
                          f"<dt>IC de 95%</dt><dd>{fmt(p - Z95 * s, 2)} a {fmt(p + Z95 * s, 2)}</dd>")
                if escolha != "Bom":
                    dd = dif(G, "Bom", escolha)
                    linhas += (f"<dt>Bom − {escolha}</dt><dd>{fmt(dd['d'], 2)} p.p.</dd>"
                               f"<dt>IC de 95%</dt><dd>{fmt(dd['lo'], 2)} a {fmt(dd['hi'], 2)}</dd>")
                html(f'<div class="pan"><p><b>Faixa {escolha}</b></p><dl>{linhas}</dl></div>')
            else:
                html('<p style="opacity:.75;margin:0">Escolha uma faixa para ver os números dela e destacá-la '
                     'no mosaico.</p>')
        x2, p2, gl = qui2(G)
        selo("Teste qui-quadrado", f"χ² = {fmt(x2, 2)} · {gl} g.l. · {pfmt(p2)}",
             "As quatro faixas não têm a mesma % de sinistros com morte.")

    esq, dir_ = st.columns([2, 1], gap="medium")
    b0, b1, se1, r2 = mqo(ipd)
    with esq, st.container(border=True):
        st.markdown("**Com o IP contínuo**")
        ipd["k"] = np.minimum(95, (ipd["ip"] // 5) * 5)
        bins = ipd.groupby("k").agg(n=("n", "sum"), fatais=("fatais", "sum")).reset_index()
        pe = [prop(f, n) for f, n in zip(bins["fatais"], bins["n"])]
        bins["x"] = bins["k"] + 2.5
        bins["pct"] = [p for p, _ in pe]
        bins["lo"] = [p - Z95 * s for p, s in pe]
        bins["hi"] = [p + Z95 * s for p, s in pe]
        bins["faixa"] = pd.cut(bins["k"], [-1, 29.9, 49.9, 69.9, 101], labels=FAIXAS).astype(str)
        bins["vazado"] = bins["n"] < 1000
        bins["IP"] = [f"{k:.0f} a {k + 5:.0f}" for k in bins["k"]]
        bins["Sinistros"] = bins["n"].map(fmt)
        bins["% com morte"] = [f"{fmt(p, 2)}% ({ic(a, b)})" for p, a, b in zip(bins["pct"], bins["lo"], bins["hi"])]
        y0, y1 = max(0, np.floor(bins["lo"].min() / 2) * 2), np.ceil(bins["hi"].max() / 2) * 2
        xs = alt.X("x:Q", scale=alt.Scale(domain=[0, 100], nice=False), title="IP (quanto maior, pior o pavimento)")
        ys = alt.Y("pct:Q", scale=alt.Scale(domain=[y0, y1], nice=False, clamp=True), title="% de sinistros com morte")
        bb = alt.Chart(bins)
        reta = alt.Chart(pd.DataFrame({"x": [0, 100], "pct": [100 * b0, 100 * (b0 + 100 * b1)]})).mark_line(
            strokeDash=[6, 4], color=CINZA, strokeWidth=2).encode(x=xs, y=ys)
        lim = alt.Chart(pd.DataFrame({"x": [30, 50, 70]})).mark_rule(strokeDash=[2, 3], color="#999").encode(x="x:Q")
        nomes = alt.Chart(pd.DataFrame({"x": [15, 40, 60, 85], "faixa": FAIXAS})).mark_text(
            fontWeight="bold", dy=-4, baseline="bottom").encode(x="x:Q", y=alt.value(0), text="faixa:N",
                                                                color=cor_faixa(False))
        ipch = alt.layer(
            lim, reta,
            bb.mark_rule(strokeWidth=2).encode(x=xs, y=alt.Y("lo:Q"), y2="hi:Q", color=cor_faixa(False)),
            bb.mark_point(size=70, strokeWidth=2, opacity=1).encode(
                x=xs, y=ys, color=cor_faixa(False),
                fill=alt.condition("datum.vazado", alt.value("transparent"), cor_faixa(False)),
                tooltip=["IP:N", "Sinistros:N", "% com morte:N"]),
            nomes).properties(height=300)
        grafico(ipch)
        st.caption("Ponto e traço: % com morte e IC de 95%, por 5 pontos de IP. Linha tracejada: reta da regressão. "
                   "Ponto vazado: menos de 1.000 sinistros.")
    with dir_:
        t = b1 / se1
        selo("Regressão linear (MQO)", f"{fmt(1000 * b1, 2)} p.p. a cada 10 pontos de IP",
             f"{ic(1000 * (b1 - Z95 * se1), 1000 * (b1 + Z95 * se1))}; t = {fmt(t, 2)}; {pfmt(2 * stats.norm.sf(abs(t)))}. "
             f"Intercepto {fmt(100 * b0, 2)}%; R² = {fmt(r2, 4)}.")

    with st.expander("Detalhes"):
        a, b = st.tabs(["Como ler", "Tabela"])
        a.markdown(
            "- **Altura** da coluna: % dos sinistros da faixa que tiveram morte. O traço é o IC de 95%.\n"
            "- **Largura**: parte dos sinistros que ocorreu na faixa. A **área** é o número de sinistros com morte.\n"
            "- Para comparar o risco entre faixas, compare as alturas. \"Contagem\" mostra a leitura errada: a Bom "
            "parece pior só porque tem mais sinistros.\n"
            "- A % compara sinistros que já ocorreram. Não é risco por quilômetro nem por veículo.")
        with b:
            tabela_faixas([("Todo o período", G)])

# ---------------------------------------------------------------- 2. Período
with t2:
    st.subheader("A diferença entre as faixas depende do período da avaliação?")
    E, L = GP["Até 2023"], GP["2024 em diante"]
    dE, dL = dP["Até 2023"], dP["2024 em diante"]
    shE, shL = 100 * E.loc["Péssimo", "n"] / E["n"].sum(), 100 * L.loc["Péssimo", "n"] / L["n"].sum()
    kpis([("Diferença nas avaliações até 2023", fmt(dE["d"], 2) + " p.p.", ic(dE["lo"], dE["hi"]), True),
          ("Diferença de 2024 em diante", fmt(dL["d"], 2) + " p.p.", ic(dL["lo"], dL["hi"]), False),
          ("Parte dos sinistros na Péssimo", f"{fmt(shE, 1)}% → {fmt(shL, 1)}%", "até 2023 → 2024 em diante", False)])
    resposta("Sim.", "A diferença aparece nas avaliações até 2023 e não é detectada nas de 2024 em diante.")

    with st.container(border=True):
        st.markdown("**As faixas em cada período, na mesma escala**")
        ym = np.ceil(max(prop(g.loc[f, "fatais"], g.loc[f, "n"])[0] + 2 * Z95 * prop(g.loc[f, "fatais"], g.loc[f, "n"])[1]
                         for g in (E, L) for f in FAIXAS) * 1.05)
        c1, c2 = st.columns(2)
        with c1:
            grafico(mosaico(E, ym, titulo="Até 2023", altura=300))
        with c2:
            grafico(mosaico(L, ym, titulo="De 2024 em diante", altura=300))
        st.caption(f"Traço: IC de 95%. Linha tracejada: % geral do período ({fmt(100 * E['fatais'].sum() / E['n'].sum(), 2)}% até 2023; {fmt(100 * L['fatais'].sum() / L['n'].sum(), 2)}% de 2024 em diante).")

    esq, dir_ = st.columns([2, 1], gap="medium")
    with esq, st.container(border=True):
        st.markdown("**Diferença Bom − Péssimo em cada período**")
        d2 = pd.DataFrame([{"rotulo": "Até 2023", **dE, "n_pes": E.loc["Péssimo", "n"]},
                           {"rotulo": "De 2024 em diante", **dL, "n_pes": L.loc["Péssimo", "n"]}])
        grafico(forest(d2, dA["d"]))
        st.caption(f"Ponto e traço: diferença e IC de 95%. Linha tracejada: todo o período ({fmt(dA['d'], 2)}).")
    with dir_:
        z, p = zdif(dE, dL)
        selo("Diferença entre os períodos", f"Z = {fmt(z, 2)} · {pfmt(p)}",
             "Análise exploratória, feita depois dos primeiros resultados.")

    with st.expander("Detalhes"):
        a, b = st.tabs(["Como ler", "Tabela"])
        a.markdown(
            "- Os mosaicos seguem a regra da aba Faixas e usam a mesma escala: compare as alturas entre os períodos.\n"
            "- O período é o da avaliação do DNIT pareada ao sinistro.\n"
            "- De 2024 em diante, a Péssimo tem poucos sinistros e o intervalo dela fica mais largo.\n"
            "- A análise por período foi feita depois dos primeiros resultados e é exploratória.")
        with b:
            tabela_faixas([("Até 2023", E), ("De 2024 em diante", L)])

# ---------------------------------------------------------------- 3. Tipo de via
VARS = [("Tipo de pista", "pista", ["Simples", "Dupla", "Múltipla"]),
        ("Traçado", "tracado", ["Reta", "Curva", "Interseção/retorno", "Outros"]),
        ("Uso do solo", "urbano", ["Rural", "Urbano"])]
with t3:
    st.subheader("A diferença muda com o tipo de pista, o traçado ou o uso do solo?")
    kp3, ans3 = st.empty(), st.empty()
    esq, dir_ = st.columns([2, 1], gap="medium")
    with esq, st.container(border=True):
        per = st.segmented_control("Período da avaliação", ["Todo", "Até 2023", "2024+"], default="Todo", key="per3",
                                   label_visibility="collapsed") or "Todo"
        st.markdown("**Diferença Bom − Péssimo em cada tipo de via**")
        sub = ag if per == "Todo" else ag[ag["periodo"] == ("Até 2023" if per == "Até 2023" else "2024 em diante")]
        ref = dA if per == "Todo" else dP["Até 2023" if per == "Até 2023" else "2024 em diante"]
        niveis = []
        for grupo, col, nivs in VARS:
            for nv in nivs:
                g = por_faixa(sub[sub[col] == nv])
                niveis.append({"grupo": grupo, "rotulo": nv.replace("/", " ou "), **dif(g), "n_pes": g.loc["Péssimo", "n"],
                               "n": g["n"].sum(), "pb": prop(g.loc["Bom", "fatais"], g.loc["Bom", "n"])[0],
                               "pp": prop(g.loc["Péssimo", "fatais"], g.loc["Péssimo", "n"])[0]})
        d3 = pd.DataFrame(niveis)
        grafico(forest(d3, ref["d"], [v[0] for v in VARS]))
        st.caption(f"Ponto e traço: diferença e IC de 95%. Ponto vazado: menos de {N_MIN} sinistros na Péssimo. "
                   f"Linha tracejada: todos os tipos juntos ({fmt(ref['d'], 2)}).")
        if per != "Todo":
            st.caption(":orange[Recorte por período: exploratório, fora do artigo.]")
    pares = []
    for grupo, _, _ in VARS:
        ls = d3[d3["grupo"] == grupo].to_dict("records")
        for i in range(len(ls)):
            for j in range(i + 1, len(ls)):
                z, p = zdif(ls[i], ls[j])
                pares.append({"Característica": grupo, "Nível a": ls[i]["rotulo"], "Nível b": ls[j]["rotulo"],
                              "Diferença a − b (p.p.)": fmt(ls[i]["d"] - ls[j]["d"], 2), "Z": fmt(z, 2), "p": p,
                              "Passa 0,005?": "Sim" if p < 0.005 else "Não"})
    pares = pd.DataFrame(pares)
    bonf, mx = int((pares["p"] < 0.005).sum()), pares.loc[pares["p"].idxmin()]
    pos, acima = int((d3["d"] > 0).sum()), int((d3["lo"] > 0).sum())
    with kp3.container():
        kpis([("Níveis com Bom acima da Péssimo", f"{pos} de {len(d3)}", f"{acima} com IC acima do zero", False),
              ("Pares de níveis que diferem", f"{bonf} de {len(pares)}", "após Bonferroni (p < 0,005)", True),
              ("Diferença com todos os tipos", fmt(ref["d"], 2) + " p.p.", ic(ref["lo"], ref["hi"]), False)])
    with ans3.container():
        if bonf:
            resposta("Em parte.", f"{bonf} das {len(pares)} comparações entre níveis passa{'m' if bonf > 1 else ''} "
                                  "o critério de Bonferroni.")
        else:
            resposta("Não dá para afirmar que muda.", "Nenhuma comparação entre níveis passa o critério de Bonferroni.")
    with dir_:
        selo("Teste Z · maior diferença entre níveis", f"{mx['Nível a']} × {mx['Nível b']} ({mx['Característica'].lower()})",
             f"Z = {mx['Z']}; {pfmt(mx['p'])}. {'Passa' if mx['p'] < 0.005 else 'Não passa'} o critério de 0,005.")

    with st.expander("Detalhes"):
        a, b, c = st.tabs(["Como ler", "Dez comparações", "Tabela"])
        a.markdown(
            "- Cada linha compara Bom e Péssimo só dentro daquele tipo de via.\n"
            "- Se a diferença geral viesse só de as faixas terem vias diferentes, ela sumiria dentro de cada tipo.\n"
            "- Para dizer que a diferença muda com a característica, a diferença entre dois níveis precisa passar no "
            "teste Z.\n"
            "- São dez comparações, então cada valor-p é comparado com 0,05/10 = 0,005 (Bonferroni).")
        with b:
            st.dataframe(pares.assign(p=pares["p"].map(lambda v: fmt(v, 3))), hide_index=True, width="stretch")
        with c:
            st.dataframe(pd.DataFrame({
                "Característica": d3["grupo"], "Nível": d3["rotulo"], "Sinistros": d3["n"].map(fmt),
                "Na Péssimo": d3["n_pes"].map(fmt), "% Bom": d3["pb"].map(lambda v: fmt(v, 2) + "%"),
                "% Péssimo": d3["pp"].map(lambda v: fmt(v, 2) + "%"), "Bom − Péssimo": d3["d"].map(lambda v: fmt(v, 2)),
                "IC de 95%": [f"{fmt(a_, 2)} a {fmt(b_, 2)}" for a_, b_ in zip(d3["lo"], d3["hi"])]}),
                hide_index=True, width="stretch")

# ---------------------------------------------------------------- 4. Robustez
VN = {"Principal": "Amostra completa", "S1": "Defasagem até 90 dias", "S2": "Defasagem até 180 dias",
      "S3": "Só o mesmo sentido", "S4": "Sem abr. a set. de 2023", "S5": "Sem 2026"}
with t4:
    st.subheader("O resultado resiste a outras escolhas de pareamento?")
    sv = sens.assign(k=sens["variante"].str.split().str[0])
    sv["rotulo"] = sv["k"].map(VN)
    sv = sv.rename(columns={"diff_bom_pessimo_pp": "d", "ic_inf": "lo", "ic_sup": "hi", "n_Péssimo": "n_pes"})
    sv["cumpre"] = (sv["d"] > 0) & (sv["lo"] > 0)
    P, V = sv.iloc[0], sv.iloc[1:]
    boas, ruins = V[V["cumpre"]], V[~V["cumpre"]]
    r0 = ruins.iloc[0] if len(ruins) else None
    kpis([("Variantes que mantêm o resultado", f"{len(boas)} de {len(V)}", "mesmo sinal e IC sem o zero", True),
          ("Diferença nessas variantes", f"{fmt(boas['d'].min(), 2)} a {fmt(boas['d'].max(), 2)} p.p.",
           f"amostra completa: {fmt(P['d'], 2)} p.p.", False),
          ("Variante que se afasta", f"{fmt(r0['d'], 2)} p.p." if r0 is not None else "nenhuma",
           f"{r0['rotulo'].lower()}; {ic(r0['lo'], r0['hi'])}" if r0 is not None else "", False)])
    if r0 is not None:
        resposta("Em parte.", f"{len(boas)} das {len(V)} variantes mantêm o resultado; a variante "
                              f"\"{r0['rotulo'].lower()}\" não mantém.")
    else:
        resposta("Sim.", "Todas as variantes mantêm o resultado.")

    esq, dir_ = st.columns([2, 1], gap="medium")
    with esq, st.container(border=True):
        st.markdown("**Diferença Bom − Péssimo em cada variante da amostra**")
        d4 = pd.concat([pd.DataFrame([{"grupo": "Amostra completa", "rotulo": "Todos os pareados", "d": P["d"],
                                       "lo": P["lo"], "hi": P["hi"], "n_pes": P["n_pes"], "flag": False}]),
                        V.assign(grupo="Variantes do pareamento", flag=~V["cumpre"])[
                            ["grupo", "rotulo", "d", "lo", "hi", "n_pes", "flag"]]], ignore_index=True)
        d4["vazado"] = False
        grafico(forest(d4, P["d"], ["Amostra completa", "Variantes do pareamento"]))
        st.caption(f"Ponto e traço: diferença e IC de 95%. Em vermelho: não cumpre a regra. "
                   f"Linha tracejada: amostra completa ({fmt(P['d'], 2)}).")
    with dir_:
        s3, s3L = diag.loc["Mesmo sentido (S3)"], diag.loc["2024 em diante, mesmo sentido"]
        selo("Por que o mesmo sentido se afasta", f"{fmt(100 * s3L['n_pessimo'] / s3['n_pessimo'])}% dos sinistros "
             "Péssimo dela são de 2024+", "O sentido só aparece nas avaliações a partir do fim de 2023. A variante "
             "repete o período de 2024 em diante e não separa sentido de período.")
        selo("Regra do artigo", f"{len(boas)} de {len(V)} variantes cumprem",
             "Estável se todas tiverem o mesmo sinal e IC sem o zero."
             + (f" Na variante \"{r0['rotulo'].lower()}\", o qui-quadrado dá {pfmt(r0['p_f1'])}." if r0 is not None else ""))

    with st.expander("Detalhes"):
        a, b = st.tabs(["Como ler", "Tabela"])
        a.markdown(
            "- Cada variante refaz a comparação com parte da amostra, para ver se o resultado depende de uma escolha do "
            "pareamento.\n"
            "- **Defasagem:** tempo máximo entre a avaliação e o sinistro.\n"
            "- **Sem abr. a set. de 2023:** tira os meses pareados com avaliações antigas, por falta de arquivos com IP "
            "em 2023.\n"
            "- **Sem 2026:** tira o ano incompleto.\n"
            "- Regra do artigo, fixada antes de ver as variantes: o resultado é estável se a diferença tiver o mesmo "
            "sinal e o IC excluir o zero em todas.")
        with b:
            st.dataframe(pd.DataFrame({
                "Variante": sv["rotulo"], "Sinistros": sv["n"].map(fmt), "Na Péssimo": sv["n_pes"].map(fmt),
                "% Bom": sv["pct_Bom"].map(lambda v: fmt(v, 2) + "%"),
                "% Péssimo": sv["pct_Péssimo"].map(lambda v: fmt(v, 2) + "%"),
                "Bom − Péssimo": sv["d"].map(lambda v: fmt(v, 2)),
                "IC de 95%": [f"{fmt(a_, 2)} a {fmt(b_, 2)}" for a_, b_ in zip(sv["lo"], sv["hi"])],
                "χ² (p)": [f"{fmt(x_, 2)} ({pfmt(p_).replace('p ', '').replace('= ', '')})"
                           for x_, p_ in zip(sv["qui2"], sv["p_f1"])],
                "Cumpre a regra?": ["–"] + ["Sim" if c_ else "Não" for c_ in V["cumpre"]]}),
                hide_index=True, width="stretch")

# ---------------------------------------------------------------- 5. Explorar (uso exploratório)
def opcoes(col, ordem):
    """Níveis presentes na base, na ordem preferida; os não previstos vão ao fim."""
    presentes = list(ag[col].dropna().unique())
    return [v for v in ordem if v in presentes] + sorted(v for v in presentes if v not in ordem)


with tx:
    st.subheader("Explore a % de sinistros com morte por faixa do IP")
    st.caption(":orange[Uso exploratório, fora dos testes do artigo. Cada recorte escolhido aqui é uma nova "
               "comparação: com muitos recortes, algum resultado pode sair significativo por acaso.]")
    o_pista = opcoes("pista", ["Simples", "Dupla", "Múltipla"])
    o_trac = opcoes("tracado", ["Reta", "Curva", "Interseção/retorno", "Outros"])
    o_uso = opcoes("urbano", ["Rural", "Urbano"])
    o_ano = sorted(int(a) for a in ag["ano"].unique())
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        f_pista = c1.multiselect("Tipo de pista", o_pista, default=o_pista, key="ex_pista")
        f_trac = c2.multiselect("Traçado", o_trac, default=o_trac, key="ex_trac")
        f_uso = c3.multiselect("Uso do solo", o_uso, default=o_uso, key="ex_uso")
        f_ano = c4.multiselect("Ano do sinistro", o_ano, default=o_ano, key="ex_ano")
    rec = ag[ag["pista"].isin(f_pista) & ag["tracado"].isin(f_trac) & ag["urbano"].isin(f_uso) & ag["ano"].isin(f_ano)]
    gx = por_faixa(rec)
    nx, fx = int(gx["n"].sum()), int(gx["fatais"].sum())
    if nx == 0:
        st.info("Nenhum sinistro no recorte escolhido. Marque ao menos uma opção em cada filtro.")
    else:
        validas = [f for f in FAIXAS if gx.loc[f, "n"] >= 2]
        tem_bp = "Bom" in validas and "Péssimo" in validas
        dx = dif(gx) if tem_bp else None
        kpis([("Sinistros no recorte", fmt(nx), f"{fmt(100 * nx / ag['n'].sum(), 1)}% dos pareados", False),
              ("% com morte no recorte", fmt(100 * fx / nx, 2) + "%", f"{fmt(fx)} sinistro{'' if fx == 1 else 's'} com morte", False),
              ("Diferença Bom − Péssimo", fmt(dx["d"], 2) + " p.p." if dx else "–",
               ic(dx["lo"], dx["hi"]) if dx else "faltam sinistros em uma das faixas", True)])
        esq, dir_ = st.columns([2, 1], gap="medium")
        with esq, st.container(border=True):
            st.markdown("**Quanto pesa cada faixa no recorte e quão letal ela é**")
            if validas:
                gv = gx.loc[validas]
                his = [prop(gv.loc[f, "fatais"], gv.loc[f, "n"]) for f in validas]
                ymax = max(5.0, np.ceil(max(p + Z95 * s for p, s in his) * 1.1))
                grafico(mosaico(gv, ymax))
                st.caption("Traço: IC de 95%. Linha tracejada: % do recorte. Mesma leitura do mosaico da aba Faixas.")
            else:
                st.info("Poucos sinistros no recorte para estimar a % com morte.")
        with dir_:
            pequenas = [f for f in FAIXAS if gx.loc[f, "n"] < N_MIN]
            if (gx["n"] > 0).all() and 0 < fx < nx:
                x2, p2, gl = qui2(gx)
                selo("Teste qui-quadrado no recorte", f"χ² = {fmt(x2, 2)} · {gl} g.l. · {pfmt(p2)}",
                     "Exploratório: não substitui o teste da amostra completa.")
            else:
                selo("Teste qui-quadrado no recorte", "não calculado",
                     "Alguma faixa ficou sem sinistros, ou o recorte não tem sinistros com e sem morte.")
            if pequenas:
                selo("Atenção", f"{', '.join(pequenas)} com menos de {N_MIN} sinistros",
                     "Com poucos sinistros, o intervalo fica largo e a % oscila muito.")
        with st.expander("Tabela do recorte"):
            linhas = []
            for f in FAIXAS:
                n_f, x_f = int(gx.loc[f, "n"]), int(gx.loc[f, "fatais"])
                if n_f >= 2:
                    p, s = prop(x_f, n_f)
                    pct, faixa_ic = fmt(p, 2) + "%", f"{fmt(p - Z95 * s, 2)} a {fmt(p + Z95 * s, 2)}"
                else:
                    pct, faixa_ic = "–", "–"
                linhas.append({"Faixa": f, "Sinistros": fmt(n_f), "% dos sinistros": fmt(100 * n_f / nx, 1) + "%",
                               "Com morte": fmt(x_f), "% com morte": pct, "IC de 95%": faixa_ic})
            st.dataframe(pd.DataFrame(linhas), hide_index=True, width="stretch")
            st.caption("O ano é o do sinistro. A faixa é a da avaliação do DNIT pareada a ele.")

# ---------------------------------------------------------------- 6. Sobre os dados
with t5:
    st.subheader("Sobre os dados")
    html('<div class="flow kp" style="--c:1">'
         f'<div><span>Sinistros da PRF</span><b>{fmt(TOTAL_PRF)}</b><small>{PERIODO_SINISTROS}</small></div><i>→</i>'
         '<div><span>Pareamento com o IP do DNIT</span><b class="sm">mesma UF, BR e km</b>'
         '<small>avaliação até 365 dias antes</small></div><i>→</i>'
         f'<div><span>Base do app</span><b>{fmt(N)} sinistros</b>'
         f'<small>{fmt(100 * N / TOTAL_PRF, 1)}% do total; {fmt(F)} com morte</small></div></div>')
    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(border=True):
        st.markdown(
            "**O que é medido**\n\n"
            "- **Desfecho:** o sinistro teve ao menos uma morte no local.\n"
            "- **Medida:** % de sinistros com morte em cada faixa do IP.\n"
            "- **Faixas** (Res. DNIT n. 5/2022): Bom < 30; Regular 30–50; Ruim 50–70; Péssimo ≥ 70. Quanto maior o IP, "
            "pior o pavimento.\n"
            "- **Testes:** qui-quadrado, diferença de proporções com IC de 95% e Z entre diferenças.")
    with c2, st.container(border=True):
        st.markdown(
            "**Como foi pareado**\n\n"
            "- Avaliação mais recente antes do sinistro, no mesmo trecho; prioridade ao mesmo sentido.\n"
            "- Defasagem mediana de 30 dias; 90% até 188 dias.\n"
            "- Sem arquivos com IP para jan. a ago. e out. de 2023: esses sinistros usam avaliações mais antigas.")
    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(border=True):
        st.markdown(
            "**O que o app não responde**\n\n"
            "- **Efeito causal:** é uma associação.\n"
            "- **Risco por km ou por veículo:** não há volume de tráfego.\n"
            "- **Intervalos exatos:** sinistros do mesmo trecho não são independentes, então os IC são otimistas.\n"
            "- **Rodovias não avaliadas:** vale só para os trechos do DNIT.\n"
            "- **Período e variantes** são análises exploratórias.")
    with c2, st.container(border=True):
        st.markdown(
            "**Autoria e código**\n\n"
            "- Ana Luisa Araujo de Oliveira, Daiene Rodrigues da Silva e Lucas Vieira do Nascimento.\n"
            "- Estatística Econômica II, UFRN (DEPEC/CCSA).\n"
            "- Código, artigo e bases agregadas no "
            "[repositório do trabalho](https://github.com/lucasvnasc/artigo-estatistica-2).")
