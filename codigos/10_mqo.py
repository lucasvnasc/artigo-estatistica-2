"""Complemento da Etapa 6: regressão linear simples por mínimos quadrados ordinários (aula 9).

Modelo: fatal_i = b0 + b1 * IP10_i + e_i, em que fatal = 1 se o sinistro teve morte e IP10 = IP / 10.
Como o desfecho é 0/1, b1 é a variação na proporção de sinistros fatais, em pontos percentuais (x100), associada a
10 pontos a mais no IP. Erro-padrão usual do MQO, teste de H0: b1 = 0 (bilateral, 5%) e IC de 95%.

Conferência por segunda via: b0, b1 e o erro-padrão calculados à mão pelas fórmulas da aula
(b1 = Sxy / Sxx, b0 = média(Y) - b1 * média(X), EP(b1) = raiz(s² / Sxx)). O script para se houver divergência.

Leitura: associação, não efeito causal. O erro-padrão supõe sinistros independentes, o que não vale por completo para
sinistros do mesmo trecho (limitação declarada no artigo).

Uso:   python codigos/10_mqo.py
Saída: output/tabelas/mqo.csv
"""
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F_BASE = os.path.join(ROOT, "dados", "tratados", "base_pareada.csv.gz")
OUT = os.path.join(ROOT, "output", "tabelas")
os.makedirs(OUT, exist_ok=True)

b = pd.read_csv(F_BASE, low_memory=False)
pa = b[b["pareado"]].copy()
assert len(pa) == 185512, "base pareada diferente da auditada"
pa["ip10"] = pa["ip"] / 10.0
assert not pa[["fatal", "ip10"]].isna().any().any(), "valores ausentes nas variáveis do modelo"

m = smf.ols("fatal ~ ip10", data=pa).fit()

# segunda via: fórmulas da aula
x, y = pa["ip10"].values, pa["fatal"].values.astype(float)
n = len(y)
sxx = ((x - x.mean()) ** 2).sum()
sxy = ((x - x.mean()) * (y - y.mean())).sum()
b1 = sxy / sxx
b0 = y.mean() - b1 * x.mean()
res = y - b0 - b1 * x
s2 = (res**2).sum() / (n - 2)
ep_b1 = np.sqrt(s2 / sxx)
for nome, a, c in (("b0", m.params["Intercept"], b0), ("b1", m.params["ip10"], b1), ("EP(b1)", m.bse["ip10"], ep_b1)):
    if abs(a - c) > 1e-10:
        sys.exit(f"DIVERGÊNCIA no MQO ({nome}): {a} x {c}")

ic = m.conf_int()
linhas = []
for termo, rot in (("Intercept", "Intercepto (IP = 0)"), ("ip10", "IP, por 10 pontos")):
    linhas.append(dict(termo=rot, coef_pp=100 * m.params[termo], ep_pp=100 * m.bse[termo],
                       ic_inf=100 * ic.loc[termo, 0], ic_sup=100 * ic.loc[termo, 1], t=m.tvalues[termo],
                       p=m.pvalues[termo], n=int(m.nobs), r2=m.rsquared))
out = pd.DataFrame(linhas)
out.to_csv(os.path.join(OUT, "mqo.csv"), index=False, encoding="utf-8-sig")

pd.set_option("display.width", 220)
pd.set_option("display.float_format", lambda v: f"{v:.4g}")
print(f"MQO simples: fatal ~ IP/10; erro-padrão usual; n = {n}")
print(out.to_string(index=False))
print(f"t crítico (gl = {n - 2}): {stats.t.ppf(0.975, n - 2):.4f}")
print("\nConferências por segunda via passaram.")
