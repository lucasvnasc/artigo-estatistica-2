"""Etapa 2: auditoria da base pareada (somente leitura; não altera nenhum dado).

Confere, a partir dos arquivos já processados, cada número que a proposta e o Cap. 1 do
artigo afirmam, e refaz o pareamento por força bruta numa amostra, com código separado do
03_parear.py, para checar a regra documentada.

Uso:   python codigos/06_auditoria_base.py [--amostra N]
Saída: output/tabelas/auditoria_base.txt  e  output/tabelas/checagens.csv
Sai com código 1 se alguma checagem falhar.
"""
import argparse
import io
import os
import sys

import numpy as np
import pandas as pd

# caminhos absolutos, resolvidos a partir deste arquivo
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "dados", "tratados")
F_BASE = os.path.join(PROC, "base_pareada.csv.gz")
F_DNIT = os.path.join(PROC, "dnit_consolidado.csv.gz")
F_LOG = os.path.join(PROC, "dnit_log_arquivos.csv")
OUT = os.path.join(ROOT, "output", "tabelas")

ap = argparse.ArgumentParser()
ap.add_argument("--amostra", type=int, default=1000, help="tamanho de cada estrato da amostra de força bruta")
ap.add_argument("--base", default=F_BASE, help="base pareada a auditar (para o controle positivo)")
ap.add_argument("--saida", default=OUT, help="pasta de saída")
args = ap.parse_args()
F_BASE, OUT = args.base, args.saida
os.makedirs(OUT, exist_ok=True)
RAW_PRF = os.path.join(ROOT, "dados", "brutos", "prf")

buf = io.StringIO()
checks = []


def p(*a):
    print(*a)
    print(*a, file=buf)


def chk(secao, item, obtido, esperado, tol=0.0):
    """Registra uma checagem numérica; PASS se |obtido - esperado| <= tol."""
    ok = abs(float(obtido) - float(esperado)) <= tol
    checks.append(dict(secao=secao, item=item, obtido=obtido, esperado=esperado, tol=tol, resultado="PASS" if ok else "FAIL"))
    p(f"  [{'PASS' if ok else 'FAIL'}] {item}: obtido {obtido} | esperado {esperado}" + (f" (tol {tol})" if tol else ""))


# ---------------------------------------------------------------- 1. DNIT: arquivos e abas
p("=" * 78, "\n1. DNIT: ARQUIVOS, ABAS E COBERTURA", "\n" + "=" * 78)
log = pd.read_csv(F_LOG)
log["ok"] = log["status"].eq("ok")
n_arq, n_abas = log["arquivo"].nunique(), len(log)
com_ip = log.groupby("arquivo")["ok"].any()
p(f"arquivos: {n_arq} | abas lidas: {n_abas} | abas com IP: {int(log.ok.sum())} | abas excluídas (ICMNP): {int((~log.ok).sum())}")
p(f"arquivos com pelo menos uma aba de IP: {int(com_ip.sum())} | arquivos SEM nenhuma aba de IP: {int((~com_ip).sum())}")
chk("DNIT", "arquivos", n_arq, 70)
chk("DNIT", "abas com IP", int(log.ok.sum()), 56)
chk("DNIT", "abas excluídas", int((~log.ok).sum()), 32)
chk("DNIT", "arquivos com IP", int(com_ip.sum()), 56)
p("\nLeitura: '56 com IP' vale para abas E para arquivos; '32 só ICMNP' são ABAS (14 arquivos inteiros sem IP + 18 abas")
p("não pavimentadas em arquivos que também têm aba de IP). 56 + 32 = 88 abas, 70 arquivos.")
sem_ip = sorted(com_ip[~com_ip].index)
p("\nArquivos sem nenhuma aba de IP:")
for a in sem_ip:
    p("  ", a.replace("dnit-condicoes-pavimento-", ""))

dn = pd.read_csv(F_DNIT, usecols=["uf", "rodovia", "sentido", "km_min", "km_max", "data", "ic", "ip", "icm"],
                 parse_dates=["data"], low_memory=False)
p(f"\nregistros consolidados: {len(dn):,} | período: {dn.data.min().date()} a {dn.data.max().date()}")
meses = dn.groupby(dn.data.dt.to_period("M")).size()
todos = pd.period_range("2021-01", "2026-10", freq="M")
zer = [str(m) for m in todos if meses.get(m, 0) < 1000]
p(f"meses de 2021-01 a 2026-10 com menos de 1.000 registros de IP: {len(zer)}")
p("  ", ", ".join(zer))
chk("DNIT", "IP mínimo", dn.ip.min(), 0.0, 0.0)
chk("DNIT", "IP máximo", dn.ip.max(), 100.0, 0.0)
d_icm = (dn.icm - (0.3 * dn.ic + 0.7 * dn.ip)).abs()
chk("DNIT", "% linhas com ICM = 0,3*IC + 0,7*IP (tol 0,51)", round(100 * (d_icm < 0.51).mean(), 2), 100.0, 0.05)

# intervalo entre avaliações consecutivas do mesmo segmento
dn["sk"] = dn["sentido"].fillna("?")
srt = dn.sort_values(["uf", "rodovia", "sk", "km_min", "km_max", "data"])
dif = srt.groupby(["uf", "rodovia", "sk", "km_min", "km_max"], sort=False)["data"].diff().dt.days.dropna()
dif = dif[dif > 0]
p(f"\nintervalo entre avaliações consecutivas do mesmo segmento (dias, n = {len(dif):,}):")
p("  p10 %.0f | p25 %.0f | mediana %.0f | p75 %.0f | p90 %.0f | p99 %.0f" % tuple(dif.quantile([.1, .25, .5, .75, .9, .99])))
p(f"  % com intervalo > 365 dias: {100 * (dif > 365).mean():.1f}%")
del srt

# ---------------------------------------------------------------- 2. PRF
p("\n" + "=" * 78, "\n2. PRF: SINISTROS, DESFECHO E NÚMEROS DO CAP. 1", "\n" + "=" * 78)
b = pd.read_csv(F_BASE, parse_dates=["data"], low_memory=False)
chk("PRF", "sinistros 2021-01 a 2026-10", len(b), 403882)
# contagem nos CSV brutos (linhas e ids únicos por ano) contra a base processada
if os.path.isdir(RAW_PRF):
    for ano in range(2021, 2027):
        f = os.path.join(RAW_PRF, f"prf-acidentes-{ano}.csv")
        raw = pd.read_csv(f, sep=";", encoding="latin-1", usecols=["id"], dtype=str)
        n_base = int((b.data.dt.year == ano).sum())
        chk("PRF bruto", f"{ano}: linhas do CSV bruto = sinistros da base", len(raw), n_base)
        chk("PRF bruto", f"{ano}: ids duplicados no CSV bruto", int(raw["id"].duplicated().sum()), 0)
else:
    p("  (dados/brutos/prf ausente: conferência com os CSV brutos pulada)")
p(f"período: {b.data.min().date()} a {b.data.max().date()}")
chk("PRF", "ids duplicados", int(b["id"].duplicated().sum()), 0)
chk("PRF", "ids ausentes", int(b["id"].isna().sum()), 0)
chk("PRF", "fatal != (mortos > 0)", int((b.fatal.astype(int) != (b.mortos > 0).astype(int)).sum()), 0)
cl = b["classificacao_acidente"].fillna("(ausente)")
p("\nfatal x classificacao_acidente:")
p(pd.crosstab(b.fatal, cl).to_string())
disc = b[(b.fatal == 1) != (cl == "Com Vítimas Fatais")]
p(f"\nsinistros em que 'fatal' (mortos>0) difere da classificação: {len(disc)}")
if len(disc):
    p(disc[["id", "data", "uf", "br", "mortos", "classificacao_acidente"]].head(10).to_string(index=False))
chk("PRF", "mortos negativos ou ausentes", int((b.mortos.isna() | (b.mortos < 0)).sum()), 0)

a25 = b[b.data.dt.year == 2025]
mort25 = int(a25.mortos.sum())
chk("Cap.1", "sinistros 2025", len(a25), 72529)
chk("Cap.1", "mortes 2025", mort25, 6043)
chk("Cap.1", "mortes por 100 sinistros 2025", round(100 * mort25 / len(a25), 2), 8.33, 0.005)
tx = {y: 100 * g.mortos.sum() / len(g) for y, g in b[b.data.dt.year.between(2022, 2025)].groupby(b.data.dt.year)}
p("  mortes/100 por ano 2022-2025: " + " | ".join(f"{y}: {v:.2f}" for y, v in tx.items()))
chk("Cap.1", "mínimo 2022-2025", round(min(tx.values()), 2), 8.30, 0.005)
chk("Cap.1", "máximo 2022-2025", round(max(tx.values()), 2), 8.42, 0.005)
for pista, esp in (("Simples", 11.93), ("Dupla", 5.21)):
    g = a25[a25.tipo_pista == pista]
    chk("Cap.1", f"mortes/100 em pista {pista.lower()} 2025", round(100 * g.mortos.sum() / len(g), 2), esp, 0.005)

# ---------------------------------------------------------------- 3. pareamento
p("\n" + "=" * 78, "\n3. PAREAMENTO: NÚMEROS DA PROPOSTA", "\n" + "=" * 78)
pa = b[b.pareado]
npa = b[~b.pareado]
chk("Pareamento", "pareados", len(pa), 185512)
chk("Pareamento", "% pareados", round(100 * len(pa) / len(b), 1), 45.9, 0.05)
chk("Pareamento", "% fatais nos pareados", round(100 * pa.fatal.mean(), 2), 9.01, 0.005)
chk("Pareamento", "% fatais nos não pareados", round(100 * npa.fatal.mean(), 2), 5.64, 0.005)
chk("Pareamento", "mortes por 100 sinistros nos pareados", round(100 * pa.mortos.sum() / len(pa), 2), 10.59, 0.005)
esp = {"A. BR/UF sem avaliação DNIT (ex.: concessões)": (72439, 17.9), "B. km fora dos trechos avaliados": (86210, 21.3),
       "C. sem avaliação anterior ao sinistro": (33620, 8.3), "D. avaliação anterior com mais de 12 meses": (26101, 6.5)}
for k, (n, pc) in esp.items():
    g = b[b.situacao == k]
    chk("Pareamento", f"{k[:2]} n", len(g), n)
    chk("Pareamento", f"{k[:2]} %", round(100 * len(g) / len(b), 1), pc, 0.05)
chk("Pareamento", "soma das situações = total", int(b.situacao.notna().sum()), len(b))
chk("Pareamento", "% mesmo sentido (pareados)", round(100 * pa.dir_match.mean(), 1), 49.4, 0.05)
chk("Pareamento", "defasagem mediana (dias)", pa.defasagem_dias.median(), 30)
chk("Pareamento", "defasagem p90 (dias)", pa.defasagem_dias.quantile(.9), 188)
chk("Pareamento", "defasagem máxima (dias)", pa.defasagem_dias.max(), 365)
chk("Pareamento", "defasagem mínima >= 1 (avaliação estritamente anterior)", int(pa.defasagem_dias.min() >= 1), 1)
chk("Pareamento", "pareados sem IP", int(pa.ip.isna().sum()), 0)
chk("Pareamento", "IP fora de 0-100 nos pareados", int(((pa.ip < 0) | (pa.ip > 100)).sum()), 0)
fx = pd.cut(pa.ip, [-0.01, 30, 50, 70, 100.01], right=False, labels=["Bom", "Regular", "Ruim", "Péssimo"]).astype(str)
chk("Pareamento", "faixa_ip diverge da recomputada pelos limites da Res. 5/2022", int((fx != pa.faixa_ip.astype(str)).sum()), 0)
g = pa.groupby("faixa_ip", observed=True).agg(n=("id", "size"), fatais=("fatal", "sum"), mortos=("mortos", "sum"))
g["pct_n"] = (100 * g.n / g.n.sum()).round(1)
g["pct_fatais"] = (100 * g.fatais / g.n).round(2)
p("\nfaixas do IP nos pareados:\n" + g.to_string())
for f, n, pf in (("Bom", 127509, 9.20), ("Regular", 28389, 8.96), ("Ruim", 16723, 8.63), ("Péssimo", 12891, 7.73)):
    chk("Pareamento", f"faixa {f} n", int(g.loc[f, "n"]), n)
    chk("Pareamento", f"faixa {f} % fatais", g.loc[f, "pct_fatais"], pf, 0.005)
p("\nIP nos pareados: mediana %.1f | média %.1f | p90 %.1f" % (pa.ip.median(), pa.ip.mean(), pa.ip.quantile(.9)))
q = pa.assign(tri=pa.data.dt.to_period("Q")).groupby("tri").defasagem_dias.agg(
    n="size", mediana="median", pct_acima_90=lambda s: 100 * (s > 90).mean(), pct_acima_180=lambda s: 100 * (s > 180).mean()).round(1)
p("\ndefasagem (dias entre a avaliação e o sinistro) por trimestre, pareados:\n" + q.to_string())
q.to_csv(os.path.join(OUT, "defasagem_por_trimestre.csv"))
p("pareados por ano e % pareado:\n" + b.groupby(b.data.dt.year).pareado.agg(["sum", "size", "mean"]).assign(mean=lambda d: (100 * d["mean"]).round(1)).to_string())

# ---------------------------------------------------------------- 4. força bruta
p("\n" + "=" * 78, "\n4. REFAZER O PAREAMENTO POR FORÇA BRUTA (amostra, código independente do 03_parear.py)", "\n" + "=" * 78)
dn = dn[(dn.km_max >= dn.km_min) & ((dn.km_max - dn.km_min) <= 50)].copy()
dn["sent"] = dn["sentido"].where(dn["sentido"].isin(["C", "D"]))
dn["c0"] = np.round(dn.km_min * 10).astype(int)
dn["c1"] = np.maximum(np.round(dn.km_max * 10).astype(int), dn.c0 + 1)
grupos = {k: (g.c0.values, g.c1.values, g.km_min.values, g.km_max.values, g.data.values.astype("datetime64[D]"),
              g.ip.values, g.sent.values) for k, g in dn.groupby(["uf", "rodovia"])}
ufbr = set(grupos)
rng = np.random.default_rng(20261206)


def refaz(r):
    """Aplica a regra documentada a um sinistro; devolve (situação, data_aval, conjunto de IP possíveis)."""
    k = (r.uf, int(r.br)) if pd.notna(r.br) else None
    if k not in ufbr:
        return "A", None, set()
    c0, c1, kmn, kmx, dts, ips, sents = grupos[k]
    cell = int(np.floor(r.km * 10 + 1e-6))
    cob = (c0 <= cell) & (cell < c1)
    if not cob.any():
        return "B", None, set()
    dsin = np.datetime64(r.data.date(), "D")
    ant = cob & (dts < dsin)
    if not ant.any():
        return "C", None, set()
    lag = (dsin - dts).astype(int)
    ok = ant & (lag <= 365)
    if not ok.any():
        return "D", None, set()
    sent = "C" if str(r.sentido_via).startswith("Cresc") else ("D" if str(r.sentido_via).startswith("Decresc") else None)
    alvo = ok & (sents == sent) if sent else np.zeros_like(ok)
    if not alvo.any():
        alvo = ok
    dmax = dts[alvo].max()
    return "P", pd.Timestamp(dmax), set(np.round(ips[alvo & (dts == dmax)], 4))


estratos = [("pareado", b[b.pareado]), ("B", b[b.situacao.str.startswith("B")]),
            ("C", b[b.situacao.str.startswith("C")]), ("D", b[b.situacao.str.startswith("D")]),
            ("A", b[b.situacao.str.startswith("A")])]
tot_amostra, div = 0, []
for nome, df in estratos:
    s = df.sample(min(args.amostra, len(df)), random_state=int(rng.integers(1e9)))
    n_ok = 0
    for r in s.itertuples():
        sit, da, ipset = refaz(r)
        esperado = "P" if r.pareado else r.situacao[0]
        bom = sit == esperado
        if bom and sit == "P":
            bom = (pd.Timestamp(r.data_aval) == da) and (round(float(r.ip), 4) in ipset)
        n_ok += bom
        if not bom:
            div.append(dict(estrato=nome, id=r.id, uf=r.uf, br=r.br, km=r.km, data=r.data.date(), base=r.situacao[:2],
                            refeito=sit, data_aval_base=r.data_aval, data_aval_refeita=da, ip_base=r.ip, ip_refeito=sorted(ipset)[:3]))
    tot_amostra += len(s)
    chk("Força bruta", f"estrato {nome}: concordância (n={len(s)})", n_ok, len(s))
if div:
    pd.DataFrame(div).to_csv(os.path.join(OUT, "divergencias_forca_bruta.csv"), index=False)
    p(f"\n{len(div)} divergências de {tot_amostra}; primeiras 10:")
    p(pd.DataFrame(div).head(10).to_string(index=False))

# ---------------------------------------------------------------- fecho
res = pd.DataFrame(checks)
res.to_csv(os.path.join(OUT, "checagens.csv"), index=False)
nf = int((res.resultado == "FAIL").sum())
p("\n" + "=" * 78)
p(f"RESUMO: {len(res)} checagens | {len(res) - nf} PASS | {nf} FAIL")
if nf:
    p(res[res.resultado == "FAIL"][["secao", "item", "obtido", "esperado"]].to_string(index=False))
open(os.path.join(OUT, "auditoria_base.txt"), "w", encoding="utf-8").write(buf.getvalue())
sys.exit(1 if nf else 0)
