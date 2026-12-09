"""Gera as bases agregadas pequenas que alimentam o app (app.py).

1. app_agregado.csv: sinistros, sinistros fatais e mortos por faixa do IP, tipo de pista, traçado, uso do solo, período
   da avaliação do DNIT (até 2023 / 2024 em diante) e ano do sinistro (filtro da aba Explorar).
2. app_ip.csv: sinistros e sinistros fatais por período, faixa e valor do IP, para a regressão com o IP contínuo.

Nenhum registro individual vai para o app.

Conferência: a soma das células de cada arquivo tem de reproduzir os totais da base pareada auditada (185.512
sinistros, 16.712 fatais).

Uso:   python codigos/11_base_app.py
Saída: dados/tratados/app_agregado.csv, dados/tratados/app_ip.csv
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F_BASE = os.path.join(ROOT, "dados", "tratados", "base_pareada.csv.gz")
F_OUT = os.path.join(ROOT, "dados", "tratados", "app_agregado.csv")
F_IP = os.path.join(ROOT, "dados", "tratados", "app_ip.csv")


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


b = pd.read_csv(F_BASE, parse_dates=["data", "data_aval"], low_memory=False)
pa = b[b["pareado"]].copy()
pa["tracado"] = pa["tracado_via"].map(trac_grupo)
pa["urbano"] = pa["uso_solo"].map({"Sim": "Urbano", "Não": "Rural"})
pa["pista"] = pa["tipo_pista"]
pa["faixa"] = pa["faixa_ip"].astype(str)
pa["periodo"] = np.where(pa["data_aval"].dt.year >= 2024, "2024 em diante", "Até 2023")
pa["ano"] = pa["data"].dt.year  # ano do sinistro
chaves = ["faixa", "pista", "tracado", "urbano", "periodo", "ano"]
assert not pa[chaves + ["ip"]].isna().any().any(), "valores ausentes nas chaves de agregação"

ag = (pa.groupby(chaves, observed=True)
        .agg(n=("fatal", "size"), fatais=("fatal", "sum"), mortos=("mortos", "sum"))
        .reset_index())
ip = (pa.groupby(["periodo", "faixa", "ip"], observed=True)
        .agg(n=("fatal", "size"), fatais=("fatal", "sum"))
        .reset_index())

for nome, t in (("app_agregado", ag), ("app_ip", ip)):
    if t["n"].sum() != 185512 or t["fatais"].sum() != 16712:
        sys.exit(f"DIVERGÊNCIA: {nome} não reproduz os totais da base pareada")
if ag["mortos"].sum() != pa["mortos"].sum():
    sys.exit("DIVERGÊNCIA: app_agregado não reproduz o total de mortos")
if set(ag["faixa"]) != {"Bom", "Regular", "Ruim", "Péssimo"}:
    sys.exit("DIVERGÊNCIA: faixas inesperadas na base agregada")

ag.to_csv(F_OUT, index=False, encoding="utf-8")
ip.to_csv(F_IP, index=False, encoding="utf-8")
print(f"{len(ag)} células; {ag['n'].sum():,} sinistros; {ag['fatais'].sum():,} fatais -> {F_OUT}")
print(f"{len(ip)} células -> {F_IP}")
