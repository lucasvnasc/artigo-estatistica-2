"""Fase 2, etapa 1: padroniza os arquivos anuais da PRF (2021-2026).
Entrada : ../prf-acidentes-AAAA.csv (latin-1, ';', decimal ',', NA = faltante)
Saída   : prf_padronizada_2021_2026.csv.gz  e  prf_resumo_por_ano.csv
Regras  : data em formato ISO; km e coordenadas numéricos; UF maiúscula;
          BR numérica; 'fatal' = (mortos >= 1).
"""
import os, glob, re
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "dados", "brutos")
PROC = os.path.join(ROOT, "dados", "tratados")
os.makedirs(PROC, exist_ok=True)
PRF = os.path.join(RAW, "prf")
ANOS = range(2021, 2027)
frames, resumo = [], []
for ano in ANOS:
    f = os.path.join(PRF, f"prf-acidentes-{ano}.csv")
    df = pd.read_csv(f, sep=";", encoding="latin-1", decimal=",", na_values=["NA", ""],
                     dtype={"br": "string", "uf": "string"})
    n0 = len(df)
    df["arquivo_ano"] = ano
    df["data"] = pd.to_datetime(df["data_inversa"], format="%Y-%m-%d", errors="coerce")
    df["uf"] = df["uf"].str.strip().str.upper()
    df["br"] = pd.to_numeric(df["br"].str.extract(r"(\d+)")[0], errors="coerce")
    df["km"] = pd.to_numeric(df["km"], errors="coerce")
    for c in ["mortos", "feridos_leves", "feridos_graves", "feridos", "ilesos", "ignorados", "pessoas", "veiculos"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["fatal"] = (df["mortos"] >= 1).astype("Int8")
    resumo.append(dict(ano=ano, linhas=n0, ids_unicos=df["id"].nunique(),
                       data_min=df["data"].min().date(), data_max=df["data"].max().date(),
                       data_invalida=int(df["data"].isna().sum()),
                       sem_br=int(df["br"].isna().sum()), sem_km=int(df["km"].isna().sum()),
                       km_fora_0_5000=int(((df["km"] < 0) | (df["km"] > 5000)).sum()),
                       mortos=int(df["mortos"].sum()), sinistros_fatais=int(df["fatal"].sum()),
                       pct_fatais=round(100 * df["fatal"].mean(), 2)))
    frames.append(df)
prf = pd.concat(frames, ignore_index=True)
prf = prf.drop(columns=["data_inversa"])
dup = prf.duplicated("id").sum()
prf.to_csv(os.path.join(PROC, "prf_padronizada_2021_2026.csv.gz"), index=False, compression="gzip")
r = pd.DataFrame(resumo)
r.to_csv(os.path.join(PROC, "prf_resumo_por_ano.csv"), index=False)
print(r.to_string(index=False))
print("\ntotal linhas:", len(prf), "| ids duplicados entre anos:", int(dup))
print("UFs:", sorted(prf["uf"].dropna().unique()))
print("BRs distintas:", prf["br"].nunique())
print("classificacao_acidente:\n", prf["classificacao_acidente"].value_counts(dropna=False).to_string())
print("\ntipo_pista:\n", prf["tipo_pista"].value_counts(dropna=False).to_string())
print("\nmortos>0 mas classificacao != 'Com Vitimas Fatais':",
      int(((prf["mortos"] > 0) & (~prf["classificacao_acidente"].fillna("").str.contains("Fatais"))).sum()))
