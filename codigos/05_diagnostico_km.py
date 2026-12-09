"""Por que 21% dos sinistros ficam com km fora dos trechos avaliados (categoria B)?
Para cada sinistro B mede a distância (km) ao trecho avaliado mais próximo da mesma UF/BR."""
import os, io, numpy as np, pandas as pd
pd.set_option("display.width", 200)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "dados", "brutos")
PROC = os.path.join(ROOT, "dados", "tratados")
os.makedirs(PROC, exist_ok=True)
DNIT = os.path.join(PROC, "dnit_consolidado.csv.gz")
out = io.StringIO()
def p(*a): print(*a); print(*a, file=out)

b = pd.read_csv(os.path.join(PROC, "base_pareada.csv.gz"), parse_dates=["data"], low_memory=False,
                usecols=["id", "uf", "br", "km", "data", "fatal", "mortos", "tipo_pista", "uso_solo", "situacao"])
seg = pd.read_csv(DNIT, usecols=["uf", "rodovia", "km_min", "km_max", "data"], parse_dates=["data"], low_memory=False)
seg = seg[(seg.km_max >= seg.km_min) & ((seg.km_max - seg.km_min) <= 50)]
g = seg[["uf", "rodovia", "km_min", "km_max"]].drop_duplicates()
B = b[b.situacao.str.startswith("B.")].copy()
p("Sinistros B:", len(B), "| fatais: %.2f%%" % (100 * B.fatal.mean()))

# células cobertas (0,1 km) por UF/BR
c0 = np.round(g.km_min.values * 10).astype(int); c1 = np.round(g.km_max.values * 10).astype(int)
n = np.maximum(c1 - c0, 1); rep = np.repeat(np.arange(len(g)), n)
offs = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
cells = pd.DataFrame({"uf": g.uf.values[rep], "br": g.rodovia.values[rep].astype(int), "cell": c0[rep] + offs}).drop_duplicates()
cov = {k: np.sort(v.cell.values) for k, v in cells.groupby(["uf", "br"])}
B["cell"] = np.floor(B.km.values * 10 + 1e-6).astype(int)
dist = np.full(len(B), np.nan); pos = np.empty(len(B), dtype=object)
for k, idx in B.groupby(["uf", "br"]).indices.items():
    arr = cov.get((k[0], int(k[1])))
    if arr is None: continue
    c = B.cell.values[idx]
    j = np.searchsorted(arr, c)
    lo = np.abs(c - arr[np.clip(j - 1, 0, len(arr) - 1)]); hi = np.abs(arr[np.clip(j, 0, len(arr) - 1)] - c)
    dist[idx] = np.minimum(lo, hi) / 10
    pos[idx] = np.where(c < arr[0], "antes do 1º km avaliado", np.where(c > arr[-1], "depois do último km avaliado", "dentro da extensão (lacuna)"))
B["dist_km"] = dist; B["posicao"] = pos
bins = [-0.01, 0.5, 1, 5, 20, 1e9]; lab = ["<=0,5 km", "0,5-1 km", "1-5 km", "5-20 km", ">20 km"]
B["faixa_dist"] = pd.cut(B.dist_km, bins, labels=lab)
p("\nDISTÂNCIA ATÉ O TRECHO AVALIADO MAIS PRÓXIMO (% dos B):")
p(B.faixa_dist.value_counts(normalize=True).reindex(lab).mul(100).round(1).to_string())
p("\nPOSIÇÃO EM RELAÇÃO À EXTENSÃO AVALIADA DA BR/UF (% dos B):")
p(B.posicao.value_counts(normalize=True).mul(100).round(1).to_string())
p("\nLetalidade por posição (%% fatais):\n", B.groupby("posicao").fatal.agg(["size", "mean"]).assign(mean=lambda d: (100 * d["mean"]).round(2)).to_string())
p("\nUso do solo (%): B vs todos"); 
p(pd.concat([B.uso_solo.value_counts(normalize=True).mul(100).round(1).rename("B"),
             b.uso_solo.value_counts(normalize=True).mul(100).round(1).rename("todos")], axis=1).to_string())
t = B.groupby(["uf", "br"]).size().rename("B").to_frame().join(b.groupby(["uf", "br"]).size().rename("total"))
t["pct_B"] = (100 * t.B / t.total).round(1)
t = t.join(B.groupby(["uf", "br"]).dist_km.median().round(1).rename("dist_mediana_km"))
p("\nTOP 15 UF/BR por nº de sinistros B:"); p(t.sort_values("B", ascending=False).head(15).to_string())
B.groupby(["uf", "br"]).agg(B=("id", "size"), dist_mediana_km=("dist_km", "median")).to_csv(os.path.join(PROC, "km_fora_por_br.csv"))
B[["id", "uf", "br", "km", "dist_km", "posicao"]].to_csv(os.path.join(PROC, "km_fora_sinistros.csv.gz"), index=False, compression="gzip")
open(os.path.join(PROC, "diagnostico_km.txt"), "w", encoding="utf-8").write(out.getvalue())
print("PRONTO")
