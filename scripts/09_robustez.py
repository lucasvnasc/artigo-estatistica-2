"""Etapa 6: sensibilidades da especificação aprovada em 2026-12-06.

  S1  defasagem <= 90 dias            S4  sem sinistros de 2023-04 a 2023-09
  S2  defasagem <= 180 dias           S5  sem 2026 (ano incompleto)
  S3  só avaliação do mesmo sentido   S6  desfecho = mortes por 100 sinistros, por faixa, com IC (opcional)
  S8  pareados x não pareados: já em output/descritiva/t1_pareados_vs_nao_pareados.csv

Para cada variante: n, % fatais por faixa, qui-quadrado 4x2 (F1), diferença Bom - Péssimo com IC 95% (mesmo
IC de 08_inferencia.py, Bussab e Morettin eq. 13.35) e a comparação com a análise principal (mesmo sinal; IC excluindo ou não o
zero; ordem das faixas mantida). Só métodos da disciplina: o bootstrap por cluster (antigo S7) foi retirado, e a
dependência entre sinistros do mesmo trecho passa a ser declarada como limitação no artigo.

Complementos pedidos na revisão (teste Z de duas proporções, Z normal, t de Welch para médias de cluster e MQO
simples, cada um conferido por segunda via):
  periodo_z.csv         Bom - Péssimo antes de 2024 e de 2024 em diante (data da avaliação) e Z entre os períodos
  sentido_2024.csv      de 2024 em diante, Bom - Péssimo no mesmo sentido e no outro sentido
  ip100_por_ano.csv     na faixa Péssimo, sinistros com IP = 100 por ano da avaliação
  sem_extremos.csv      Bom - Péssimo sem IP = 100 (e sem IP = 0) e MQO fatal ~ IP/10 sem IP = 100
  cluster_segmento.csv  contagem de segmentos e de segmento-avaliação; Welch sobre as médias de cada cluster

Uso:   python scripts/09_robustez.py
Saída: output/robustez/*.csv  e  output/robustez/fig3_distribuicao_ip, fig5_sensibilidades (.pdf e .png)
       (a fig. 3, distribuição do IP por período da avaliação, saiu de 07_descritiva.py e é gerada aqui)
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
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F_BASE = os.path.join(ROOT, "data", "processed", "base_pareada.csv.gz")
OUT = os.path.join(ROOT, "output", "robustez")
os.makedirs(OUT, exist_ok=True)

Z = stats.norm.ppf(0.975)
FAIXAS = ["Bom", "Regular", "Ruim", "Péssimo"]


def diff(x1, n1, x2, n2):
    """Bom - Péssimo em p.p. com IC 95% de variâncias separadas (eq. 13.35; mesma fórmula de 08_inferencia.py)."""
    m1, m2 = x1 / n1, x2 / n2
    ep = np.sqrt(m1 * (1 - m1) / n1 + m2 * (1 - m2) / n2)
    d = m1 - m2
    return 100 * d, 100 * (d - Z * ep), 100 * (d + Z * ep)


def confere(nome, a, b, rtol=1e-6):
    """Para o script se duas vias de cálculo divergem."""
    if not np.allclose(a, b, rtol=rtol, atol=1e-300):
        sys.exit(f"DIVERGÊNCIA em {nome}: {a} x {b}")


def z_vetor(a, b):
    """Diferença de proporções entre dois vetores 0/1 (Bussab e Morettin, seção 13.5); resultado em p.p.

    Teste Z com estimativa comum da variância (eq. 13.36), valor-p pela normal; IC 95% com variâncias separadas
    (eq. 13.35). Segunda via: statsmodels.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert set(np.unique(a)) <= {0.0, 1.0} and set(np.unique(b)) <= {0.0, 1.0}
    n1, n2, x1, x2 = len(a), len(b), int(a.sum()), int(b.sum())
    m1, m2 = x1 / n1, x2 / n2
    d = m1 - m2
    ep = np.sqrt(m1 * (1 - m1) / n1 + m2 * (1 - m2) / n2)
    pc = (x1 + x2) / (n1 + n2)
    ep0 = np.sqrt(pc * (1 - pc) * (1 / n1 + 1 / n2))
    z = d / ep0
    p = 2 * stats.norm.sf(abs(z))
    zs, ps = proportions_ztest([x1, x2], [n1, n2])
    lo, hi = confint_proportions_2indep(x1, n1, x2, n2, method="wald", compare="diff")
    confere("Z combinado (statsmodels)", z, zs)
    confere("p do Z (statsmodels)", p, ps)
    confere("IC (statsmodels)", [d - Z * ep, d + Z * ep], [lo, hi])
    return dict(n_bom=n1, n_pessimo=n2, diff_pp=100 * d, ep_pp=100 * ep, ep0_pp=100 * ep0,
                ic_inf=100 * (d - Z * ep), ic_sup=100 * (d + Z * ep), z=z, p=p)


def welch_vetor(a, b):
    """Teste t de Welch (aula 10) entre dois vetores de valores contínuos (médias de cluster), com IC 95%; em p.p.

    Primeira via: fórmula à mão (S² com divisor n - 1, gl de Welch-Satterthwaite). Segunda via: scipy.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    n1, n2 = len(a), len(b)
    v1, v2 = a.var(ddof=1) / n1, b.var(ddof=1) / n2
    ep = np.sqrt(v1 + v2)
    gl = (v1 + v2) ** 2 / (v1**2 / (n1 - 1) + v2**2 / (n2 - 1))
    d = a.mean() - b.mean()
    t = d / ep
    p = 2 * stats.t.sf(abs(t), gl)
    tc = stats.t.ppf(0.975, gl)
    r = stats.ttest_ind(a, b, equal_var=False)
    confere("t de Welch (scipy)", t, r.statistic)
    confere("p de Welch (scipy)", p, r.pvalue)
    return dict(n_bom=n1, n_pessimo=n2, diff_pp=100 * d, ep_pp=100 * ep, ic_inf=100 * (d - tc * ep),
                ic_sup=100 * (d + tc * ep), t=t, gl=gl, p=p)


def z_entre(d1, ep1, d2, ep2):
    """Teste Z (aproximação normal) para a diferença entre duas diferenças de subamostras disjuntas."""
    dif = d1 - d2
    ep = np.sqrt(ep1**2 + ep2**2)
    z = dif / ep
    p = 2 * stats.norm.sf(abs(z))
    confere("p do Z (erfc)", p, math.erfc(abs(z) / math.sqrt(2)))
    return dict(dif_de_dif=dif, ep=ep, z=z, p=p)


def arred(x, casas):
    return round(float(x), casas)


b = pd.read_csv(F_BASE, parse_dates=["data"], low_memory=False)
pa = b[b["pareado"]].copy()
assert len(pa) == 185512
pa["faixa_ip"] = pd.Categorical(pa["faixa_ip"].astype(str), categories=FAIXAS, ordered=True)
assert pa["dir_match"].map(type).eq(bool).all()  # entre os pareados só há True/False (o dtype é object por causa dos não pareados)
pa["dir_match"] = pa["dir_match"].astype(bool)

VARIANTES = [
    ("Principal", pa),
    ("S1 defasagem <= 90 dias", pa[pa.defasagem_dias <= 90]),
    ("S2 defasagem <= 180 dias", pa[pa.defasagem_dias <= 180]),
    ("S3 só mesmo sentido", pa[pa.dir_match]),
    ("S4 sem abr-set/2023", pa[~pa.data.between("2023-04-01", "2023-09-30")]),
    ("S5 sem 2026", pa[pa.data.dt.year != 2026]),
]

linhas = []
for nome, d in VARIANTES:
    t = pd.crosstab(d.faixa_ip, d.fatal).reindex(FAIXAS)
    x = t[1].values.astype(int)
    n = t.sum(axis=1).values.astype(int)
    chi2, p, gl, esp = stats.chi2_contingency(t.values, correction=False)
    dd, lo, hi = diff(x[0], n[0], x[3], n[3])
    pct = 100 * x / n
    linhas.append(dict(variante=nome, n=len(d), **{f"n_{f}": int(v) for f, v in zip(FAIXAS, n)},
                       **{f"pct_{f}": round(v, 3) for f, v in zip(FAIXAS, pct)},
                       qui2=chi2, gl=gl, p_f1=p,
                       diff_bom_pessimo_pp=dd, ic_inf=lo, ic_sup=hi,
                       ordem_mantida=bool(np.all(np.diff(pct) < 0))))
s = pd.DataFrame(linhas)
ref = s.iloc[0]
s["mesmo_sinal"] = np.sign(s.diff_bom_pessimo_pp) == np.sign(ref.diff_bom_pessimo_pp)
s["ic_exclui_zero"] = (s.ic_inf > 0) | (s.ic_sup < 0)
ref_exclui_zero = bool(ref.ic_inf > 0 or ref.ic_sup < 0)
s["igual_ao_principal"] = s.mesmo_sinal & (s.ic_exclui_zero == ref_exclui_zero)
s.to_csv(os.path.join(OUT, "sensibilidades.csv"), index=False, encoding="utf-8-sig")

# S6: mortes por 100 sinistros por faixa, IC normal da média
g = pa.groupby("faixa_ip", observed=True).mortos
s6 = pd.DataFrame({"n": g.size(), "mortes_por_100": 100 * g.mean(), "ep": 100 * g.std(ddof=1) / np.sqrt(g.size())})
s6["ic_inf"], s6["ic_sup"] = s6.mortes_por_100 - Z * s6.ep, s6.mortes_por_100 + Z * s6.ep
s6.loc[FAIXAS].to_csv(os.path.join(OUT, "s6_mortes_por_100_por_faixa.csv"), encoding="utf-8-sig")

# saída de versões anteriores (bootstrap, fora da disciplina)
if os.path.exists(os.path.join(OUT, "s7_bootstrap_cluster.csv")):
    os.remove(os.path.join(OUT, "s7_bootstrap_cluster.csv"))

# Diagnóstico EXPLORATÓRIO, não previsto na especificação (desvio D-2): o S3 coincide com o período, porque o DNIT
# só informa o sentido a partir de 2023. Separa "mesmo sentido" de "avaliação de 2024 em diante".
pa["data_aval"] = pd.to_datetime(pa["data_aval"])
diag = []
for nome, d in [("Principal", pa),
                ("Avaliação antes de 2024", pa[pa.data_aval < "2024-01-01"]),
                ("Avaliação de 2024 em diante", pa[pa.data_aval >= "2024-01-01"]),
                ("2024 em diante, mesmo sentido", pa[(pa.data_aval >= "2024-01-01") & pa.dir_match]),
                ("2024 em diante, outro sentido", pa[(pa.data_aval >= "2024-01-01") & ~pa.dir_match]),
                ("Mesmo sentido (S3)", pa[pa.dir_match]),
                ("Outro sentido ou sem sentido", pa[~pa.dir_match])]:
    t = pd.crosstab(d.faixa_ip, d.fatal).reindex(FAIXAS)
    x, n = t[1].values.astype(int), t.sum(axis=1).values.astype(int)
    dd, lo, hi = diff(x[0], n[0], x[3], n[3])
    diag.append(dict(subamostra=nome, n=len(d), n_bom=n[0], n_pessimo=n[3], pct_pessimo_na_subamostra=100 * n[3] / len(d),
                     diff_bom_pessimo_pp=dd, ic_inf=lo, ic_sup=hi))
diag = pd.DataFrame(diag)
diag.to_csv(os.path.join(OUT, "diagnostico_exploratorio_periodo.csv"), index=False, encoding="utf-8-sig")
print("\nDiagnóstico exploratório: sentido x período (não previsto na especificação)\n", diag.to_string(index=False))

# ------------------------------------------------------------------ complementos pedidos na revisão do artigo
# Usam o teste Z de duas proporções, o teste Z de aproximação normal, o t de Welch (só para médias de cluster) e o MQO simples. Os valores esperados vêm de
# um cálculo independente feito na revisão; o script para se não os reproduzir.
fat = pa["fatal"].astype(float)
bom, pess = pa.faixa_ip == "Bom", pa.faixa_ip == "Péssimo"
antes, depois = pa.data_aval < "2024-01-01", pa.data_aval >= "2024-01-01"

# periodo_z.csv: Bom - Péssimo em cada período de avaliação e o Z entre os dois períodos
per = []
for nome, m in [("Avaliação antes de 2024", antes), ("Avaliação de 2024 em diante", depois)]:
    per.append(dict(periodo=nome, **z_vetor(fat[m & bom], fat[m & pess])))
per = pd.DataFrame(per)
# confere com o diagnóstico exploratório (outra fórmula, a partir das contagens)
for nome in per.periodo:
    a, c = per.set_index("periodo").loc[nome], diag.set_index("subamostra").loc[nome]
    confere(f"período {nome} (diagnóstico)", [a.diff_pp, a.ic_inf, a.ic_sup, a.n_bom, a.n_pessimo],
            [c.diff_bom_pessimo_pp, c.ic_inf, c.ic_sup, c.n_bom, c.n_pessimo])
zp = z_entre(per.diff_pp[0], per.ep_pp[0], per.diff_pp[1], per.ep_pp[1])
per_z = pd.concat([per, pd.DataFrame([dict(periodo="Antes de 2024 menos 2024 em diante (teste Z)", **zp)])],
                  ignore_index=True)
per_z[["n_bom", "n_pessimo"]] = per_z[["n_bom", "n_pessimo"]].astype("Int64")
per_z.to_csv(os.path.join(OUT, "periodo_z.csv"), index=False, encoding="utf-8-sig")
assert [arred(v, 2) for v in per.loc[0, ["diff_pp", "ic_inf", "ic_sup"]]] == [1.86, 1.29, 2.43]
assert [arred(v, 2) for v in per.loc[1, ["diff_pp", "ic_inf", "ic_sup"]]] == [0.46, -0.60, 1.53]
assert list(per.n_pessimo) == [10131, 2760]
assert (arred(zp["z"], 2), arred(zp["p"], 3)) == (2.26, 0.024)

# sentido_2024.csv: dentro das avaliações de 2024 em diante, Bom - Péssimo por sentido
sen = []
for nome, m in [("2024 em diante, mesmo sentido", depois & pa.dir_match),
                ("2024 em diante, outro sentido", depois & ~pa.dir_match)]:
    sen.append(dict(subamostra=nome, **z_vetor(fat[m & bom], fat[m & pess])))
sen = pd.DataFrame(sen)
for r in sen.itertuples():
    c = diag.set_index("subamostra").loc[r.subamostra]
    confere(f"{r.subamostra} (diagnóstico)", [r.diff_pp, r.ic_inf, r.ic_sup, r.n_pessimo],
            [c.diff_bom_pessimo_pp, c.ic_inf, c.ic_sup, c.n_pessimo])
sen.to_csv(os.path.join(OUT, "sentido_2024.csv"), index=False, encoding="utf-8-sig")
assert [arred(v, 2) for v in sen.loc[0, ["diff_pp", "ic_inf", "ic_sup"]]] == [0.46, -0.69, 1.61]
assert [arred(v, 2) for v in sen.loc[1, ["diff_pp", "ic_inf", "ic_sup"]]] == [0.40, -2.51, 3.30]
assert list(sen.n_pessimo) == [2382, 378]

# ip100_por_ano.csv: na faixa Péssimo, quantos sinistros têm IP = 100, por ano da avaliação
ps = pa[pess]
ano = ps.data_aval.dt.year
i100 = pd.DataFrame({"n_ip100": (ps.ip == 100).groupby(ano).sum(), "n_pessimo": ano.value_counts().sort_index()})
i100.index.name = "ano_avaliacao"
ct = pd.crosstab(ano, ps.ip == 100)  # segunda via
confere("IP = 100 por ano (crosstab)", i100.values, np.c_[ct[True].values, ct.sum(axis=1).values])
i100.loc["Total"] = i100.sum()
i100["pct_ip100"] = 100 * i100.n_ip100 / i100.n_pessimo
i100.to_csv(os.path.join(OUT, "ip100_por_ano.csv"), encoding="utf-8-sig")
assert i100.n_ip100.astype(int).tolist() == [56, 1495, 3848, 244, 248, 10, 31, 5932]
assert i100.n_pessimo.astype(int).tolist() == [107, 2800, 6608, 616, 993, 875, 892, 12891]
assert arred(i100.loc["Total", "pct_ip100"], 1) == 46.0

# sem_extremos.csv: Bom - Péssimo sem os valores extremos do IP, e MQO simples fatal ~ IP/10 sem IP = 100
ext = [dict(analise="Z: Bom x Péssimo sem IP = 100",
            **z_vetor(fat[bom], fat[pess & (pa.ip < 100)])),
       dict(analise="Z: Bom com IP > 0 x Péssimo com IP < 100",
            **z_vetor(fat[bom & (pa.ip > 0)], fat[pess & (pa.ip < 100)]))]
s100 = pa[pa.ip < 100]
x, y = s100.ip.values / 10.0, 100 * s100.fatal.values.astype(float)  # desfecho em p.p.
mq = smf.ols("y ~ x", data=pd.DataFrame({"x": x, "y": y})).fit()
# segunda via: b1 = Sxy / Sxx, EP(b1) = raiz(s² / Sxx)
sxx = ((x - x.mean()) ** 2).sum()
b1 = ((x - x.mean()) * (y - y.mean())).sum() / sxx
b0 = y.mean() - b1 * x.mean()
s2 = ((y - b0 - b1 * x) ** 2).sum() / (len(x) - 2)
ep_b1 = np.sqrt(s2 / sxx)
confere("MQO b1 (Sxy/Sxx)", mq.params["x"], b1)
confere("MQO EP(b1) (fórmula)", mq.bse["x"], ep_b1)
tc = stats.t.ppf(0.975, len(x) - 2)
ext.append(dict(analise="MQO simples: fatal (p.p.) ~ IP/10, sem IP = 100", n_bom=len(x), n_pessimo=np.nan,
                diff_pp=b1, ep_pp=ep_b1, ic_inf=b1 - tc * ep_b1, ic_sup=b1 + tc * ep_b1, z=np.nan, t=b1 / ep_b1,
                gl=len(x) - 2, p=mq.pvalues["x"]))
ext = pd.DataFrame(ext).rename(columns={"n_bom": "n_grupo1_ou_n", "n_pessimo": "n_grupo2",
                                        "diff_pp": "estimativa_pp"})
ext["n_grupo2"] = ext["n_grupo2"].astype("Int64")
ext.to_csv(os.path.join(OUT, "sem_extremos.csv"), index=False, encoding="utf-8-sig")
assert [arred(v, 2) for v in ext.loc[0, ["estimativa_pp", "ic_inf", "ic_sup", "z"]]] == [1.28, 0.63, 1.93, 3.61]
assert [arred(v, 2) for v in ext.loc[1, ["estimativa_pp", "ic_inf", "ic_sup", "z"]]] == [1.03, 0.36, 1.69, 2.89]
assert (arred(b1, 3), arred(ep_b1, 3), arred(b1 / ep_b1, 2)) == (-0.167, 0.031, -5.37)

# cluster_segmento.csv: dependência entre sinistros do mesmo trecho. Segmento = UF + BR + km inteiro (piso do km);
# cluster = segmento + data da avaliação ("segmento-avaliação").
pa["segmento"] = pa.uf.astype(str) + "|" + pa.br.astype(str) + "|" + np.floor(pa.km).astype(int).astype(str)
pa["cluster"] = pa.segmento + "|" + pa.data_aval.dt.strftime("%Y-%m-%d")
cont_cl = {}
for f, m in [("Bom", bom), ("Péssimo", pess)]:
    d = pa[m]
    n_cl, n_seg = d.cluster.nunique(), d.segmento.nunique()
    confere(f"clusters {f} (drop_duplicates)", [n_cl, n_seg],
            [len(d.drop_duplicates("cluster")), len(d.drop_duplicates("segmento"))])
    top10 = d.segmento.value_counts().head(10).sum()
    cont_cl[f] = dict(n_sinistros=len(d), n_clusters=n_cl, n_segmentos=n_seg, sinistros_top10_segmentos=top10,
                      pct_top10_segmentos=100 * top10 / len(d))
assert (cont_cl["Bom"]["n_clusters"], cont_cl["Péssimo"]["n_clusters"]) == (89492, 8329)
assert (cont_cl["Bom"]["n_segmentos"], cont_cl["Péssimo"]["n_segmentos"]) == (28624, 4948)
assert arred(cont_cl["Péssimo"]["pct_top10_segmentos"], 1) == 4.7
# Welch sobre a média de fatal em cada cluster, classificando o cluster pela média do IP dos seus sinistros.
# Atenção: o IP NÃO é constante em todo cluster (há 4.144 clusters com mais de um IP, em geral as duas pistas ou
# sentidos do mesmo km); por isso a classificação usa a média do IP, e o nº de clusters difere da contagem acima.
g = pa.groupby("cluster").agg(ip_medio=("ip", "mean"), fatal_medio=("fatal", "mean"))
soma, tam = pa.groupby("cluster").fatal.sum(), pa.groupby("cluster").size()
confere("média de fatal por cluster (soma / tamanho)", g.fatal_medio.values, (soma / tam).loc[g.index].values)
n_cl_varios_ip = int((pa.groupby("cluster").ip.nunique() > 1).sum())
wc = welch_vetor(g.fatal_medio[g.ip_medio < 30], g.fatal_medio[g.ip_medio >= 70])
# leitura alternativa, para registro: cluster dentro de cada faixa (sinistro classificado pelo próprio IP)
g2 = pa[bom | pess].groupby(["faixa_ip", "cluster"], observed=True).fatal.mean()
wc2 = welch_vetor(g2.loc["Bom"], g2.loc["Péssimo"])
clu = pd.DataFrame([
    dict(analise="Welch sobre médias de cluster; cluster classificado pela média do IP", **wc),
    dict(analise="Welch sobre médias de cluster; cluster x faixa do próprio sinistro (alternativa)", **wc2)])
clu = clu.rename(columns={"n_bom": "n_clusters_bom", "n_pessimo": "n_clusters_pessimo"})
for f in ("Bom", "Péssimo"):
    for k, v in cont_cl[f].items():
        clu[f"{k}_{f}"] = v
clu["clusters_com_mais_de_um_ip"] = n_cl_varios_ip
clu["n_clusters_total"] = len(g)
clu.to_csv(os.path.join(OUT, "cluster_segmento.csv"), index=False, encoding="utf-8-sig")
assert [arred(v, 2) for v in (wc["diff_pp"], wc["ic_inf"], wc["ic_sup"], wc["t"])] == [1.25, 0.61, 1.89, 3.80]

# ------------------------------------------------------------------ figuras 3 e 5
# Estilo comum às figuras 1 a 5 (o mesmo de 07 e 08): Arial (modelo UFRN do artigo), vírgula decimal, PDF vetorial + PNG 300 dpi,
# tamanho físico igual à largura com que a figura entra no artigo (texto de 16 cm).
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 10,
                     "axes.labelsize": 10, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
                     "pdf.fonttype": 42, "axes.unicode_minus": True})
CM = 1 / 2.54
COR = "#1f4e79"
EIXO_BR = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))


def br(v, casas):
    """Número com vírgula decimal e sinal de menos tipográfico (independe do locale do sistema)."""
    return f"{v:.{casas}f}".replace(".", ",").replace("-", "−")


def salva(fig, nome):
    """Grava a mesma figura em PDF vetorial e em PNG 300 dpi."""
    fig.savefig(os.path.join(OUT, f"{nome}.pdf"), bbox_inches="tight", pad_inches=0.03, metadata={"CreationDate": None})
    fig.savefig(os.path.join(OUT, f"{nome}.png"), bbox_inches="tight", pad_inches=0.03, dpi=300)
    plt.close(fig)


# Figura 3: distribuição do IP dos sinistros pareados, por período da avaliação (mesma definição de periodo_z.csv:
# data_aval < 2024-01-01 contra data_aval >= 2024-01-01). Uma barra por valor possível do IP (múltiplos de 2,5).
VALORES_IP = np.arange(0, 100.01, 2.5)
assert pa.ip.isin(VALORES_IP).all(), "IP fora dos múltiplos de 2,5"
cortes = pd.cut(pa.ip, [-np.inf, 30, 50, 70, np.inf], right=False, labels=FAIXAS).astype(str)
assert (cortes == pa.faixa_ip.astype(str)).all(), "faixa_ip difere dos cortes 30, 50, 70"
# as linhas dos cortes ficam entre as barras: o valor 30 já é Regular, 50 já é Ruim, 70 já é Péssimo
LINHA_CORTE = [27.5 + 1.25, 47.5 + 1.25, 67.5 + 1.25]
CENTRO_FAIXA = [(-1.25 + 28.75) / 2, (28.75 + 48.75) / 2, (48.75 + 68.75) / 2, (68.75 + 101.25) / 2]
fig, axs = plt.subplots(1, 2, figsize=(16 * CM, 7.6 * CM), sharey=True, layout="constrained")
dist_ip = {}
for ax, (nome, m) in zip(axs, [("Avaliações até 2023", antes), ("Avaliações de 2024 em diante", depois)]):
    pct = 100 * pa.ip[m].value_counts(normalize=True).reindex(VALORES_IP, fill_value=0)
    assert abs(pct.sum() - 100) < 1e-9
    dist_ip[nome] = (int(m.sum()), pct.loc[0.0], pct.loc[100.0], pct.max())
    ax.bar(pct.index, pct.values, width=2.1, color=COR)
    for c in LINHA_CORTE:
        ax.axvline(c, ls="--", color="gray", lw=0.9)
    for xc, f in zip(CENTRO_FAIXA, FAIXAS):
        ax.text(xc, 1.01, f, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=9.5)
    ax.annotate(f"IP = 0:\n{br(pct.loc[0.0], 1)}%", (0, pct.loc[0.0]), textcoords="offset points", xytext=(5, -2),
                ha="left", va="top", fontsize=9, linespacing=1.1)
    ax.annotate(f"IP = 100:\n{br(pct.loc[100.0], 1)}%", (100, pct.loc[100.0]), textcoords="offset points",
                xytext=(3, 3), ha="right", va="bottom", fontsize=9, linespacing=1.1)
    ax.set_title(f"{nome} (n = {int(m.sum()):,})".replace(",", "."), fontsize=10, pad=16)
    ax.set_xticks([0, 30, 50, 70, 100])
    ax.set_xlim(-3, 103)
    ax.yaxis.set_major_formatter(EIXO_BR)
axs[0].set_ylim(0, 1.12 * max(v[3] for v in dist_ip.values()))
axs[0].set_ylabel("Sinistros do período (%)")
fig.supxlabel("IP da avaliação pareada ao sinistro (0 = melhor, 100 = pior)", fontsize=10)
salva(fig, "fig3_distribuicao_ip")

# Figura 5: Bom - Péssimo na amostra completa, nas variantes do pareamento e por período da avaliação
ROTULO_VARIANTE = {"S1 defasagem <= 90 dias": "Defasagem de até 90 dias",
                   "S2 defasagem <= 180 dias": "Defasagem de até 180 dias",
                   "S3 só mesmo sentido": "Só avaliações do mesmo sentido",
                   "S4 sem abr-set/2023": "Sem sinistros de abril a setembro de 2023",
                   "S5 sem 2026": "Sem sinistros de 2026"}
assert set(s.variante[1:]) == set(ROTULO_VARIANTE), "variantes de sensibilidades.csv sem rótulo na figura 5"
linhas_fig = [("Amostra completa", "cab", None, None, None),
              ("Análise principal", "geral", ref.diff_bom_pessimo_pp, ref.ic_inf, ref.ic_sup),
              ("Variantes do pareamento", "cab", None, None, None)]
for r in s.iloc[1:].itertuples():
    linhas_fig.append((ROTULO_VARIANTE[r.variante], "s3" if r.variante.startswith("S3") else "var",
                       r.diff_bom_pessimo_pp, r.ic_inf, r.ic_sup))
linhas_fig.append(("Período da avaliação", "cab", None, None, None))
for rot_, nome in [("Até 2023", "Avaliação antes de 2024"), ("2024 em diante", "Avaliação de 2024 em diante")]:
    a = per.set_index("periodo").loc[nome]
    linhas_fig.append((rot_, "var", a.diff_pp, a.ic_inf, a.ic_sup))
ys, y = [], 0.0
for i, (_, tipo, *_) in enumerate(linhas_fig):
    y -= (1.5 if tipo == "cab" else 1.0) if i else 0.0
    ys.append(y)
fig, ax = plt.subplots(figsize=(12.8 * CM, 9.5 * CM), layout="constrained")
for yy, (rot_, tipo, d, lo, hi) in zip(ys, linhas_fig):
    if tipo == "cab":
        continue
    ax.errorbar(d, yy, xerr=[[d - lo], [hi - d]], fmt="s" if tipo == "geral" else "o", ms=5 if tipo == "geral" else 4.5,
                color=COR, mfc="white" if tipo == "s3" else COR, mew=1.2, capsize=3)
ax.axvline(0, color="gray", lw=1, ls=":")
ax.set_yticks(ys, [r if t == "cab" else "    " + r for r, t, *_ in linhas_fig])
for tl, (_, tipo, *_) in zip(ax.get_yticklabels(), linhas_fig):
    if tipo == "cab":
        tl.set_fontweight("bold")
ax.tick_params(axis="y", length=0)
ax.set_ylim(ys[-1] - 0.7, ys[0] + 0.5)
ax.xaxis.set_major_formatter(EIXO_BR)
ax.set_xlabel("Diferença Bom − Péssimo (p.p.)")
salva(fig, "fig5_sensibilidades")
fig5_valores = [(r, d, lo, hi) for r, t, d, lo, hi in linhas_fig if t != "cab"]

pd.set_option("display.width", 250)
pd.set_option("display.float_format", lambda v: f"{v:.4g}")
print(s[["variante", "n", "n_Péssimo", "pct_Bom", "pct_Regular", "pct_Ruim", "pct_Péssimo", "qui2", "p_f1",
         "diff_bom_pessimo_pp", "ic_inf", "ic_sup", "ordem_mantida", "igual_ao_principal"]].to_string(index=False))
print("\nS6 mortes por 100 sinistros\n", s6.loc[FAIXAS].to_string())
cols = ["n_bom", "n_pessimo", "diff_pp", "ic_inf", "ic_sup", "z", "p"]
print("\nBom - Péssimo por período de avaliação, e Z entre períodos\n",
      per_z[["periodo"] + cols + ["dif_de_dif"]].to_string(index=False))
print("\nAvaliações de 2024 em diante, por sentido\n", sen[["subamostra"] + cols].to_string(index=False))
print("\nPéssimo com IP = 100, por ano da avaliação\n", i100.to_string())
print("\nSem valores extremos do IP\n", ext.to_string(index=False))
print("\nCluster segmento-avaliação\n", pd.DataFrame(cont_cl).to_string())
print(clu[["analise", "n_clusters_bom", "n_clusters_pessimo", "diff_pp", "ic_inf", "ic_sup", "t", "p",
           "clusters_com_mais_de_um_ip"]].to_string(index=False))
print("\nFigura 3: % dos sinistros do período com IP = 0 e IP = 100")
for nome, (n_, p0, p100, _) in dist_ip.items():
    print(f"  {nome} (n = {n_}): IP = 0 {p0:.2f}%, IP = 100 {p100:.2f}%")
print("\nFigura 5: Bom - Péssimo (p.p.) e IC 95% de cada linha")
for r_, d_, lo_, hi_ in fig5_valores:
    print(f"  {r_}: {d_:.2f} [{lo_:.2f}; {hi_:.2f}]")
print("\nTodas as conferências por segunda via e os valores esperados passaram.")
