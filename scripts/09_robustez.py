"""Etapa 6: sensibilidades da especificação aprovada em 2026-12-06.

  S1  defasagem <= 90 dias            S4  sem sinistros de 2023-04 a 2023-09
  S2  defasagem <= 180 dias           S5  sem 2026 (ano incompleto)
  S3  só avaliação do mesmo sentido   S6  desfecho = mortes por 100 sinistros, por faixa, com IC (opcional)
  S8  pareados x não pareados: já em output/descritiva/t1_pareados_vs_nao_pareados.csv

Para cada variante: n, % fatais por faixa, qui-quadrado 4x2 (F1), diferença Bom - Péssimo com IC 95% (mesmo
teste t de Welch de 08_inferencia.py) e a comparação com a análise principal (mesmo sinal; IC excluindo ou não o
zero; ordem das faixas mantida). Só métodos da disciplina: o bootstrap por cluster (antigo S7) foi retirado, e a
dependência entre sinistros do mesmo trecho passa a ser declarada como limitação no artigo.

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


def diff(x1, n1, x2, n2):
    """Bom - Péssimo em p.p. com IC 95% do teste t de Welch (mesma fórmula de 08_inferencia.py)."""
    m1, m2 = x1 / n1, x2 / n2
    v1, v2 = m1 * (1 - m1) / (n1 - 1), m2 * (1 - m2) / (n2 - 1)  # S²/n com S² de divisor n - 1
    ep = np.sqrt(v1 + v2)
    gl = (v1 + v2) ** 2 / (v1**2 / (n1 - 1) + v2**2 / (n2 - 1))
    tc = stats.t.ppf(0.975, gl)
    d = m1 - m2
    return 100 * d, 100 * (d - tc * ep), 100 * (d + tc * ep)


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

# figura: Bom - Péssimo em cada variante
fig, ax = plt.subplots(figsize=(7, 3.8))
yp = np.arange(len(s))[::-1]
for y, r in zip(yp, s.itertuples()):
    ax.errorbar(r.diff_bom_pessimo_pp, y, xerr=[[r.diff_bom_pessimo_pp - r.ic_inf], [r.ic_sup - r.diff_bom_pessimo_pp]],
                fmt="s" if r.variante == "Principal" else "o", color="#1f4e79", capsize=3)
ax.set_yticks(list(yp), list(s.variante), fontsize=8)
ax.axvline(0, color="gray", ls=":", lw=1)
ax.set_xlabel("Bom menos Péssimo, % de sinistros fatais (p.p.), IC 95%")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig5_sensibilidades.png"), dpi=200)
plt.close(fig)

pd.set_option("display.width", 250)
pd.set_option("display.float_format", lambda v: f"{v:.4g}")
print(s[["variante", "n", "n_Péssimo", "pct_Bom", "pct_Regular", "pct_Ruim", "pct_Péssimo", "qui2", "p_f1",
         "diff_bom_pessimo_pp", "ic_inf", "ic_sup", "ordem_mantida", "igual_ao_principal"]].to_string(index=False))
print("\nS6 mortes por 100 sinistros\n", s6.loc[FAIXAS].to_string())
