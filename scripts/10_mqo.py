"""Complemento da Etapa 6: mínimos quadrados ordinários (modelo de probabilidade linear), desvio D-3 da especificação.

Desfecho: fatal (1 se mortos > 0). Os coeficientes são diferenças na proporção de sinistros fatais, em pontos
percentuais. Erro-padrão robusto com agrupamento por BR x UF (mesmo agrupamento do bootstrap S7), o que trata a
dependência entre sinistros do mesmo trecho.

  A) Faixas do IP (referência = Bom), três especificações:
       A1 sem controles
       A2 + ano, tipo de pista, uso do solo e traçado
       A3 + efeito fixo de BR x UF (compara sinistros da mesma rodovia na mesma UF)
  B) IP contínuo (por 10 pontos do IP), as mesmas três especificações.

Conferência por segunda via: no modelo sem controles, o coeficiente de cada faixa tem de coincidir com a diferença
das proporções observadas (F2), e o de B1 com a inclinação calculada à mão. O script para se houver divergência.

Leitura: associação, não efeito causal. O efeito fixo absorve diferenças entre rodovias, mas não a época em que o DNIT
e o concessionário decidem fazer manutenção.

Uso:   python scripts/10_mqo.py
Saída: output/mqo/*.csv
"""
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F_BASE = os.path.join(ROOT, "data", "processed", "base_pareada.csv.gz")
F_F2 = os.path.join(ROOT, "output", "inferencia", "f2_pares.csv")
OUT = os.path.join(ROOT, "output", "mqo")
os.makedirs(OUT, exist_ok=True)

FAIXAS = ["Bom", "Regular", "Ruim", "Péssimo"]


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
pa = b[b["pareado"]].copy()
assert len(pa) == 185512, "base pareada diferente da auditada"
pa["faixa"] = pd.Categorical(pa["faixa_ip"].astype(str), categories=FAIXAS)  # referência = primeira categoria (Bom)
pa["ano"] = pa["data"].dt.year
pa["pista"] = pa["tipo_pista"]
pa["urbano"] = pa["uso_solo"].map({"Sim": "Urbano", "Não": "Rural"})
pa["tracado"] = pa["tracado_via"].map(trac_grupo)
pa["cluster"] = pa["uf"].astype(str) + "_" + pa["br"].astype(int).astype(str)
pa["ip10"] = pa["ip"] / 10.0
usadas = ["fatal", "faixa", "ip10", "ano", "pista", "urbano", "tracado", "cluster"]
assert not pa[usadas].isna().any().any(), "valores ausentes nas variáveis do modelo"
grupos = pd.factorize(pa["cluster"])[0]
K = int(grupos.max()) + 1

CONTROLES = "C(ano) + C(pista) + C(urbano) + C(tracado)"
ESPEC = [("1 sem controles", ""), ("2 + ano, pista, uso do solo e traçado", " + " + CONTROLES),
         ("3 + efeito fixo BR x UF", " + " + CONTROLES + " + C(cluster)")]


def ajusta(formula):
    return smf.ols(formula, data=pa).fit(cov_type="cluster", cov_kwds={"groups": grupos})


linhas = []


def registra(familia, espec, m, termo, rotulo):
    ic = m.conf_int().loc[termo]
    linhas.append(dict(familia=familia, especificacao=espec, termo=rotulo, coef_pp=100 * m.params[termo],
                       ep_pp=100 * m.bse[termo], ic_inf=100 * ic[0], ic_sup=100 * ic[1], p=m.pvalues[termo],
                       n=int(m.nobs), clusters=K, r2=m.rsquared))


# ---------------------------------------------------------------- A) faixas
for nome, extra in ESPEC:
    m = ajusta("fatal ~ C(faixa)" + extra)
    for f in FAIXAS[1:]:
        registra("A faixas (ref. Bom)", nome, m, f"C(faixa)[T.{f}]", f)
    if nome.startswith("1"):
        # segunda via: coeficiente = diferença das proporções observadas
        pct = pa.groupby("faixa", observed=True).fatal.mean()
        for f in FAIXAS[1:]:
            if abs(m.params[f"C(faixa)[T.{f}]"] - (pct[f] - pct["Bom"])) > 1e-9:
                sys.exit(f"DIVERGÊNCIA no MQO sem controles para {f}")
        # e com a diferença Bom - Péssimo de F2
        f2 = pd.read_csv(F_F2).set_index("par")
        if abs(100 * m.params["C(faixa)[T.Péssimo]"] + f2.loc["Bom - Péssimo", "diff_pp"]) > 1e-6:
            sys.exit("DIVERGÊNCIA entre o MQO e a diferença Bom - Péssimo de f2_pares.csv")

# ---------------------------------------------------------------- B) IP contínuo (por 10 pontos)
for nome, extra in ESPEC:
    m = ajusta("fatal ~ ip10" + extra)
    registra("B IP contínuo (por 10 pontos)", nome, m, "ip10", "IP, por 10 pontos")
    if nome.startswith("1"):
        incl = np.polyfit(pa["ip10"].values, pa["fatal"].values, 1)[0]  # segunda via: inclinação direta
        if abs(m.params["ip10"] - incl) > 1e-9:
            sys.exit("DIVERGÊNCIA na inclinação do IP contínuo")

res = pd.DataFrame(linhas)
res.to_csv(os.path.join(OUT, "mqo.csv"), index=False, encoding="utf-8-sig")

pd.set_option("display.width", 220)
pd.set_option("display.float_format", lambda v: f"{v:.4g}")
print(f"MQO (modelo de probabilidade linear); erro-padrão robusto por BR x UF, {K} clusters; n = {len(pa)}")
print(res[["familia", "especificacao", "termo", "coef_pp", "ic_inf", "ic_sup", "p", "r2"]].to_string(index=False))
print("\nConferências por segunda via passaram.")
