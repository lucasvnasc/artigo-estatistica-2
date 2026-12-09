"""Fase 2, etapa 3: liga cada sinistro da PRF à avaliação DNIT ANTERIOR do mesmo trecho.
Regra: mesma UF e BR; km do sinistro dentro do trecho avaliado [km_min, km_max);
       avaliação estritamente anterior à data do sinistro e com defasagem <= 365 dias;
       entre as candidatas, vale a mais recente; se houver avaliação no mesmo sentido (C/D),
       ela tem prioridade sobre as de sentido desconhecido/oposto.
Saídas: base_pareada.csv.gz, perdas_pareamento.csv, resumo_pareamento.txt
"""
import os, io, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "dados", "brutos")
PROC = os.path.join(ROOT, "dados", "tratados")
os.makedirs(PROC, exist_ok=True)
DNIT = os.path.join(PROC, "dnit_consolidado.csv.gz")
LAG_MAX = 365
out = io.StringIO()
def p(*a):
    print(*a); print(*a, file=out)

prf = pd.read_csv(os.path.join(PROC, "prf_padronizada_2021_2026.csv.gz"), parse_dates=["data"], low_memory=False)
seg = pd.read_csv(DNIT, usecols=["uf", "rodovia", "sentido", "km_min", "km_max", "data", "ic", "ip", "icm"],
                  parse_dates=["data"], low_memory=False)
seg = seg[(seg.km_max >= seg.km_min) & ((seg.km_max - seg.km_min) <= 50)].copy()
seg["km_min"] = seg.km_min.round(3); seg["km_max"] = seg.km_max.round(3)
seg["sentido"] = seg["sentido"].where(seg["sentido"].isin(["C", "D"]))

# 1) geometrias (trechos distintos) e grade de células de 0,1 km
geom = seg[["uf", "rodovia", "km_min", "km_max"]].drop_duplicates().reset_index(drop=True)
geom["gid"] = geom.index
seg = seg.merge(geom, on=["uf", "rodovia", "km_min", "km_max"], how="left")
c0 = np.round(geom.km_min.values * 10).astype(int); c1 = np.round(geom.km_max.values * 10).astype(int)
n = np.maximum(c1 - c0, 1)
rep = np.repeat(np.arange(len(geom)), n)
offs = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
cells = pd.DataFrame({"gid": rep, "cell": c0[rep] + offs, "uf": geom.uf.values[rep], "br": geom.rodovia.values[rep].astype(int)})
p("geometrias distintas:", len(geom), "| células 0,1 km:", len(cells))

# 2) sinistros -> geometrias que cobrem o km
prf["cell"] = np.floor(prf["km"].values * 10 + 1e-6).astype(int)
prf["sent"] = np.where(prf["sentido_via"].astype(str).str.startswith("Cresc"), "C",
               np.where(prf["sentido_via"].astype(str).str.startswith("Decresc"), "D", None))
cand = prf[["id", "uf", "br", "cell", "data", "sent"]].merge(cells, on=["uf", "br", "cell"], how="inner")
cand = cand.drop_duplicates(["id", "gid"])
ufbr_dnit = set(zip(geom.uf, geom.rodovia.astype(int)))
prf["ufbr_no_dnit"] = [(u, b) in ufbr_dnit for u, b in zip(prf.uf, prf.br.astype("Int64").fillna(-1).astype(int))]
prf["km_coberto"] = prf["id"].isin(cand["id"])

# 3) avaliação anterior mais recente (sem limite de defasagem, para classificar as perdas)
a = seg[["gid", "sentido", "data", "ic", "ip", "icm"]].drop_duplicates().rename(columns={"data": "data_aval", "sentido": "sent"})
a = a.sort_values("data_aval")
cand = cand.sort_values("data")
any_ = pd.merge_asof(cand, a.drop(columns="sent").drop_duplicates(["gid", "data_aval"], keep="last"),
                     left_on="data", right_on="data_aval", by="gid", allow_exact_matches=False, direction="backward")
any_["dir_match"] = False
cd = cand[cand.sent.notna()]
dirm = pd.merge_asof(cd, a[a.sent.notna()], left_on="data", right_on="data_aval", by=["gid", "sent"],
                     allow_exact_matches=False, direction="backward")
dirm["dir_match"] = True
def melhor(df):
    df = df.dropna(subset=["data_aval"]).copy()
    df["lag"] = (df["data"] - df["data_aval"]).dt.days
    return df.sort_values(["id", "data_aval"], ascending=[True, False]).drop_duplicates("id")
m_any, m_dir = melhor(any_), melhor(dirm)
m_dir_ok = m_dir[m_dir.lag <= LAG_MAX]
m_any_ok = m_any[(m_any.lag <= LAG_MAX) & (~m_any.id.isin(m_dir_ok.id))]
final = pd.concat([m_dir_ok, m_any_ok], ignore_index=True)
cols_a = ["id", "gid", "data_aval", "lag", "ic", "ip", "icm", "dir_match"]
base = prf.merge(final[cols_a].rename(columns={"lag": "defasagem_dias"}), on="id", how="left")
base["pareado"] = base["ip"].notna()
base["faixa_ip"] = pd.cut(base["ip"], [-0.01, 30, 50, 70, 100.01], right=False, labels=["Bom", "Regular", "Ruim", "Péssimo"])
# motivo da perda
tem_alguma = prf["id"].isin(m_any["id"])
def motivo(r):
    if r.pareado: return "pareado"
    if not r.ufbr_no_dnit: return "A. BR/UF sem avaliação DNIT (ex.: concessões)"
    if not r.km_coberto: return "B. km fora dos trechos avaliados"
    if not r.tem_alguma: return "C. sem avaliação anterior ao sinistro"
    return "D. avaliação anterior com mais de 12 meses"
base["tem_alguma"] = base["id"].isin(m_any["id"])
base["situacao"] = [motivo(r) for r in base[["pareado", "ufbr_no_dnit", "km_coberto", "tem_alguma"]].itertuples(index=False)]
base = base.drop(columns=["tem_alguma", "cell", "sent", "gid"])
base.to_csv(os.path.join(PROC, "base_pareada.csv.gz"), index=False, compression={"method": "gzip", "compresslevel": 1})

# 4) relatórios
tot = len(base)
perd = base.groupby("situacao").agg(sinistros=("id", "size"), fatais=("fatal", "sum"), mortos=("mortos", "sum"))
perd["pct"] = (100 * perd.sinistros / tot).round(1); perd["pct_fatais"] = (100 * perd.fatais / perd.sinistros).round(2)
perd.to_csv(os.path.join(PROC, "perdas_pareamento.csv"))
p("\nSINISTROS PRF 2021-01 a 2026-10:", tot)
p(perd.to_string())
pa = base[base.pareado]
p("\nPAREADOS:", len(pa), f"({100*len(pa)/tot:.1f}%) | no mesmo sentido: {100*pa.dir_match.mean():.1f}%")
p("defasagem (dias): mediana %.0f | p90 %.0f | máx %.0f" % (pa.defasagem_dias.median(), pa.defasagem_dias.quantile(.9), pa.defasagem_dias.max()))
p("\nPareados por ano:\n", base.groupby(base.data.dt.year).pareado.agg(["sum", "size", "mean"]).assign(mean=lambda d: (100*d["mean"]).round(1)).to_string())
p("\nLetalidade (%% sinistros com morte): pareados %.2f%% | não pareados %.2f%%" % (100*pa.fatal.mean(), 100*base[~base.pareado].fatal.mean()))
g = pa.groupby("faixa_ip", observed=True).agg(n=("id", "size"), fatais=("fatal", "sum"))
g["pct_fatais"] = (100 * g.fatais / g.n).round(2)
p("\nFaixa do IP (Res. DNIT 5/2022) x letalidade — apenas descritivo, sem teste:\n", g.to_string())
p("\nTipo de pista entre pareados vs não pareados (%):")
p(pd.concat([pa.tipo_pista.value_counts(normalize=True).mul(100).round(1).rename("pareados"),
             base[~base.pareado].tipo_pista.value_counts(normalize=True).mul(100).round(1).rename("nao_pareados")], axis=1).to_string())
open(os.path.join(PROC, "resumo_pareamento.txt"), "w", encoding="utf-8").write(out.getvalue())
print("PRONTO")
