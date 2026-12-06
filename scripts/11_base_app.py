"""Gera a base agregada pequena que alimenta o app (app.py).

Agrega a base pareada por faixa do IP, tipo de pista, traçado, uso do solo e ano, com o número de sinistros, de
sinistros fatais e de mortos em cada célula. Nenhum registro individual vai para o app.

Conferência: a soma das células tem de reproduzir os totais da base pareada auditada (185.512 sinistros, 16.712 fatais).

Uso:   python scripts/11_base_app.py
Saída: data/processed/app_agregado.csv
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F_BASE = os.path.join(ROOT, "data", "processed", "base_pareada.csv.gz")
F_OUT = os.path.join(ROOT, "data", "processed", "app_agregado.csv")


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
pa["ano"] = pa["data"].dt.year
pa["tracado"] = pa["tracado_via"].map(trac_grupo)
pa["urbano"] = pa["uso_solo"].map({"Sim": "Urbano", "Não": "Rural"})
pa["pista"] = pa["tipo_pista"]
pa["faixa"] = pa["faixa_ip"].astype(str)
chaves = ["faixa", "pista", "tracado", "urbano", "ano"]
assert not pa[chaves].isna().any().any(), "valores ausentes nas chaves de agregação"

ag = (pa.groupby(chaves, observed=True)
        .agg(n=("fatal", "size"), fatais=("fatal", "sum"), mortos=("mortos", "sum"))
        .reset_index())

if ag["n"].sum() != 185512 or ag["fatais"].sum() != 16712 or ag["mortos"].sum() != pa["mortos"].sum():
    sys.exit("DIVERGÊNCIA: a base agregada não reproduz os totais da base pareada")
if set(ag["faixa"]) != {"Bom", "Regular", "Ruim", "Péssimo"}:
    sys.exit("DIVERGÊNCIA: faixas inesperadas na base agregada")

ag.to_csv(F_OUT, index=False, encoding="utf-8")
print(f"{len(ag)} células; {ag['n'].sum():,} sinistros; {ag['fatais'].sum():,} fatais -> {F_OUT}")
