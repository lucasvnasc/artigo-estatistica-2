"""Etapa 6: sensibilidades da especificação aprovada em 2026-12-06.

  S1  defasagem <= 90 dias            S4  sem sinistros de 2023-04 a 2023-09
  S2  defasagem <= 180 dias           S5  sem 2026 (ano incompleto)
  S3  só avaliação do mesmo sentido   S6  desfecho = mortes por 100 sinistros, por faixa, com IC (opcional)
  S7  dependência entre sinistros do mesmo trecho: bootstrap por cluster BR x UF (opcional)
  S8  pareados x não pareados: já em output/descritiva/t1_pareados_vs_nao_pareados.csv

Para cada variante: n, % fatais por faixa, qui-quadrado 4x2 (F1), diferença Bom - Péssimo com IC 95% e a
comparação com a análise principal (mesmo sinal; IC excluindo ou não o zero; ordem das faixas mantida).
Estimativas, sem testes de significância próprios.

Uso:   python scripts/09_robustez.py
Saída: output/robustez/*.csv  e  output/robustez/fig5_sensibilidades.png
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
OUT = os.path.join(ROOT, "output", "robustez")
os.makedirs(OUT, exist_ok=True)

Z = stats.norm.ppf(0.975)
FAIXAS = ["Bom", "Regular", "Ruim", "Péssimo"]
PARES = [("Bom", "Regular"), ("Bom", "Ruim"), ("Bom", "Péssimo"), ("Regular", "Ruim"), ("Regular", "Péssimo"), ("Ruim", "Péssimo")]
SEMENTE = 20261206
B_REPS = 5000


def diff(x1, n1, x2, n2):
    p1, p2 = x1 / n1, x2 / n2
    d = p1 - p2
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return 100 * d, 100 * (d - Z * se), 100 * (d + Z * se)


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
                       qui2=chi2, gl=gl, p_f1=p, v_cramer=np.sqrt(chi2 / len(d)),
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

# S7: bootstrap por cluster BR x UF, das 6 diferenças entre pares
pa["cluster"] = pa["uf"].astype(str) + "_" + pa["br"].astype(int).astype(str)
cl = pa.groupby(["cluster", "faixa_ip"], observed=True).fatal.agg(["sum", "size"]).unstack(fill_value=0)
ids = cl.index.values
X = np.stack([cl[("sum", f)].values for f in FAIXAS], axis=1).astype(float)  # fatais por cluster x faixa
N = np.stack([cl[("size", f)].values for f in FAIXAS], axis=1).astype(float)
K = len(ids)
rng = np.random.default_rng(SEMENTE)
est = {f"{a} - {c}": [] for a, c in PARES}
feitas = 0
while feitas < B_REPS:
    m = min(500, B_REPS - feitas)
    idx = rng.integers(0, K, size=(m, K))
    xs, ns = X[idx].sum(axis=1), N[idx].sum(axis=1)  # m x 4
    pr = 100 * xs / ns
    for a, c in PARES:
        est[f"{a} - {c}"].append(pr[:, FAIXAS.index(a)] - pr[:, FAIXAS.index(c)])
    feitas += m
tot_x, tot_n = X.sum(0), N.sum(0)
s7 = []
for a, c in PARES:
    e = np.concatenate(est[f"{a} - {c}"])
    ponto = 100 * (tot_x[FAIXAS.index(a)] / tot_n[FAIXAS.index(a)] - tot_x[FAIXAS.index(c)] / tot_n[FAIXAS.index(c)])
    lo, hi = np.percentile(e, [2.5, 97.5])
    nm = f"{a} - {c}"
    wald = diff(tot_x[FAIXAS.index(a)], tot_n[FAIXAS.index(a)], tot_x[FAIXAS.index(c)], tot_n[FAIXAS.index(c)])
    s7.append(dict(par=nm, clusters=K, diff_pp=ponto, ic_boot_inf=lo, ic_boot_sup=hi,
                   largura_boot=hi - lo, ic_wald_inf=wald[1], ic_wald_sup=wald[2], largura_wald=wald[2] - wald[1],
                   exclui_zero_boot=bool(lo > 0 or hi < 0), exclui_zero_wald=bool(wald[1] > 0 or wald[2] < 0)))
s7 = pd.DataFrame(s7)
s7["razao_largura"] = s7.largura_boot / s7.largura_wald
s7.to_csv(os.path.join(OUT, "s7_bootstrap_cluster.csv"), index=False, encoding="utf-8-sig")
# a diferença pontual do bootstrap tem de coincidir com a de F2
assert abs(s7.loc[s7.par == "Bom - Péssimo", "diff_pp"].iloc[0] - ref.diff_bom_pessimo_pp) < 1e-9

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

# figura: Bom - Péssimo em cada variante
fig, ax = plt.subplots(figsize=(7, 3.8))
yp = np.arange(len(s))[::-1]
for y, r in zip(yp, s.itertuples()):
    ax.errorbar(r.diff_bom_pessimo_pp, y, xerr=[[r.diff_bom_pessimo_pp - r.ic_inf], [r.ic_sup - r.diff_bom_pessimo_pp]],
                fmt="s" if r.variante == "Principal" else "o", color="#1f4e79", capsize=3)
bs = s7[s7.par == "Bom - Péssimo"].iloc[0]
ax.errorbar(bs.diff_pp, -1, xerr=[[bs.diff_pp - bs.ic_boot_inf], [bs.ic_boot_sup - bs.diff_pp]], fmt="D", color="firebrick", capsize=3)
ax.set_yticks(list(yp) + [-1], list(s.variante) + ["S7 bootstrap por BR x UF"], fontsize=8)
ax.axvline(0, color="gray", ls=":", lw=1)
ax.set_xlabel("Bom menos Péssimo, % de sinistros fatais (p.p.), IC 95%")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig5_sensibilidades.png"), dpi=200)
plt.close(fig)

pd.set_option("display.width", 250)
pd.set_option("display.float_format", lambda v: f"{v:.4g}")
print(s[["variante", "n", "n_Péssimo", "pct_Bom", "pct_Regular", "pct_Ruim", "pct_Péssimo", "qui2", "p_f1", "v_cramer",
         "diff_bom_pessimo_pp", "ic_inf", "ic_sup", "ordem_mantida", "igual_ao_principal"]].to_string(index=False))
print("\nS6 mortes por 100 sinistros\n", s6.loc[FAIXAS].to_string())
print("\nS7 bootstrap por cluster BR x UF (", K, "clusters,", B_REPS, "reps)\n",
      s7[["par", "diff_pp", "ic_boot_inf", "ic_boot_sup", "ic_wald_inf", "ic_wald_sup", "razao_largura", "exclui_zero_boot", "exclui_zero_wald"]].to_string(index=False))
