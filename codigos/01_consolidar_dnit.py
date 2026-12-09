"""Fase 2, etapa 2: consolida os 70 arquivos do DNIT numa única tabela de trechos pavimentados.
Saídas (nesta pasta):
  dnit_consolidado.csv.gz  - um registro por trecho/sentido/avaliação, com IC, IP, ICM
  dnit_log_arquivos.csv    - o que foi lido de cada arquivo/aba (linhas, datas, IP, motivo de exclusão)
Regras:
  * Só entra trecho com IP (índice do pavimento). Abas/arquivos 'ICMNP' (não pavimentada) são excluídos.
  * A data usada é a da avaliação (coluna Data / 'Data Aval.'), nunca o mês do nome do arquivo.
  * ICC/ICP (arquivos antigos) = IC/IP (mesma fórmula ICM = 0,3*IC + 0,7*IP, checada abaixo).
  * Duplicatas entre arquivos (mesmo UF, BR, sentido, km, data) são removidas, mantendo a primeira.
"""
import os, re, glob, sys, warnings
import pandas as pd, numpy as np
import openpyxl
warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "dados", "brutos")
PROC = os.path.join(ROOT, "dados", "tratados")
os.makedirs(PROC, exist_ok=True)
DNIT = os.path.join(RAW, "dnit")

def num(s):
    if s is None: return np.nan
    if isinstance(s, (int, float, np.number)): return float(s)
    t = str(s).strip().replace('"', '')
    if t == "" or t.upper() in ("NA", "NAN"): return np.nan
    t = t.replace(",", ".")
    try: return float(t)
    except ValueError: return np.nan

def br_num(s):
    m = re.search(r"(\d+)", str(s)) if s is not None else None
    return int(m.group(1)) if m else np.nan

def norm(c):
    c = str(c).strip().lower()
    c = (c.replace("ç", "c").replace("ã", "a").replace("õ", "o").replace("é", "e").replace("í", "i")
           .replace("ê", "e").replace("á", "a").replace("ú", "u").replace("ó", "o").replace("â", "a"))
    return re.sub(r"\s+", " ", c)

ALIAS = {"uf": "uf", "rodovia": "rodovia", "sentido": "sentido", "contrato": "contrato",
         "km inicial": "km_ini", "km final": "km_fim", "km_inicial": "km_ini", "km_final": "km_fim",
         "data": "data", "data aval.": "data", "ic": "ic", "icc": "ic", "ip": "ip", "icp": "ip",
         "icm": "icm", "icm_unificado": "icm_unif", "icmnp": "icmnp", "superficie": "superficie",
         "extensao (km)": "ext_km", "latitude": "lat", "longitude": "lon", "num_faixas": "n_faixas"}

def padroniza(df, arq, aba):
    # nomes -> padronizados, mantendo a primeira ocorrência de cada nome
    cols, seen = [], set()
    for c in df.columns:
        k = c if c in set(ALIAS.values()) else ALIAS.get(norm(c))
        if k and k not in seen:
            cols.append(k); seen.add(k)
        else:
            cols.append(None)
    df = df.copy(); df.columns = [c if c else f"_x{i}" for i, c in enumerate(cols)]
    df = df[[c for c in df.columns if not c.startswith("_x")]]
    return df

def le_csv(f):
    raw = open(f, "rb").read()
    try: txt = raw.decode("utf-8-sig"); enc = "utf-8-sig"
    except UnicodeDecodeError: enc = "latin-1"
    linhas = raw.decode(enc, errors="replace").splitlines()
    sep, hdr = None, None
    for i, l in enumerate(linhas[:30]):
        for d in (";", ","):
            p = [x.strip().strip('"') for x in l.split(d)]
            if sum(1 for x in p if x) >= 4:
                sep, hdr = d, i; break
        if hdr is not None: break
    df = pd.read_csv(f, sep=sep, encoding=enc, skiprows=hdr, dtype=str, keep_default_na=False)
    df = df.loc[~(df.apply(lambda r: "".join(map(str, r)).strip(" ;,\""), axis=1) == "")]
    return [("csv", df)]

def le_xlsx(f):
    from python_calamine import CalamineWorkbook
    wb = CalamineWorkbook.from_path(f)
    saida = []
    for nome_aba in wb.sheet_names:
        rows = wb.get_sheet_by_name(nome_aba).to_python(skip_empty_area=False)
        hdr, keep = None, {}
        for i, r in enumerate(rows[:20]):
            if any(str(v).strip() == "UF" for v in r if v not in (None, "")):
                hdr = i
                seen = set()
                for j, c in enumerate(r):
                    k = ALIAS.get(norm(c)) if c not in (None, "") else None
                    if k and k not in seen:
                        keep[j] = k; seen.add(k)
                break
        if hdr is None:
            saida.append((nome_aba, None)); continue
        buf = [{keep[j]: r[j] for j in keep if j < len(r)} for r in rows[hdr + 1:]
               if not all(v in (None, "") for v in r[:6])]
        saida.append((nome_aba, pd.DataFrame(buf)))
    return saida

arquivos = sorted(glob.glob(os.path.join(DNIT, "dnit-condicoes-pavimento-*")))
log, partes = [], []
for n, f in enumerate(arquivos, 1):
    nome = os.path.basename(f)
    try:
        blocos = le_csv(f) if f.endswith(".csv") else le_xlsx(f)
    except Exception as e:
        log.append(dict(arquivo=nome, aba="", status=f"ERRO {type(e).__name__}: {e}")); print(nome, "ERRO", e, flush=True); continue
    for aba, df in blocos:
        reg = dict(arquivo=nome, aba=aba)
        if df is None or len(df) == 0:
            reg.update(status="vazio/sem cabeçalho", linhas=0); log.append(reg); continue
        df = padroniza(df, nome, aba)
        reg["linhas"] = len(df)
        if "ip" not in df.columns:
            reg.update(status="excluído: sem IP (não pavimentada/ICMNP)"); log.append(reg); continue
        for c in ["ic", "ip", "icm", "icm_unif", "km_ini", "km_fim"]:
            if c in df.columns: df[c] = df[c].map(num)
        df["rodovia"] = df["rodovia"].map(br_num)
        if "sentido" not in df.columns: df["sentido"] = np.nan
        df["sentido"] = df["sentido"].astype("string").str.strip().str[:1].str.upper()
        df["uf"] = df["uf"].astype("string").str.strip().str.upper()
        if "data" in df.columns:
            d = df["data"]
            if d.dtype == object and d.map(lambda x: isinstance(x, str)).any():
                s = d.astype(str)
                iso = s.str.match(r"^\d{4}-\d{2}-\d{2}")
                d = pd.to_datetime(s.where(iso), format="%Y-%m-%d", errors="coerce").fillna(
                    pd.to_datetime(s.where(~iso), format="%d/%m/%Y", errors="coerce"))
            df["data"] = pd.to_datetime(d, errors="coerce")
        else:
            df["data"] = pd.NaT
        sup = df["superficie"].astype(str).value_counts().to_dict() if "superficie" in df.columns else {}
        n0 = len(df)
        df = df.dropna(subset=["ip", "rodovia", "km_ini", "km_fim", "data"])
        df["km_min"] = df[["km_ini", "km_fim"]].min(axis=1); df["km_max"] = df[["km_ini", "km_fim"]].max(axis=1)
        chk = (df["icm"] - (0.3 * df["ic"] + 0.7 * df["ip"])).abs()
        reg.update(status="ok", linhas_validas=len(df), descartadas_sem_campo=n0 - len(df),
                   data_min=df["data"].min(), data_max=df["data"].max(),
                   ip_min=df["ip"].min(), ip_med=round(df["ip"].mean(), 2), ip_max=df["ip"].max(),
                   formula_icm_ok_pct=round(100 * (chk < 0.51).mean(), 1) if len(df) else np.nan,
                   tem_sentido=bool(df["sentido"].notna().any()), superficie=str(sup)[:80])
        log.append(reg)
        df["arquivo"] = nome; df["aba"] = aba
        cols = ["arquivo", "aba", "uf", "rodovia", "sentido", "km_min", "km_max", "data", "ic", "ip", "icm"] + \
               [c for c in ("icm_unif", "contrato") if c in df.columns]
        partes.append(df[cols])
    print(f"[{n}/{len(arquivos)}] {nome}", flush=True)
    pd.DataFrame(log).to_csv(os.path.join(PROC, "dnit_log_arquivos.csv"), index=False)

erros = [r["arquivo"] for r in log if str(r["status"]).startswith("ERRO")]
if erros:
    pd.DataFrame(log).to_csv(os.path.join(PROC, "dnit_log_arquivos.csv"), index=False)
    sys.exit(f"{len(erros)} arquivo(s) do DNIT não foram lidos (ver dnit_log_arquivos.csv). "
             "Confira se as dependências do requirements.txt estão instaladas.")

tudo = pd.concat(partes, ignore_index=True)
n_antes = len(tudo)
chave = ["uf", "rodovia", "sentido", "km_min", "km_max", "data"]
tudo["sentido_k"] = tudo["sentido"].fillna("?")
tudo = tudo.drop_duplicates(subset=["uf", "rodovia", "sentido_k", "km_min", "km_max", "data"], keep="first").drop(columns="sentido_k")
tudo.to_csv(os.path.join(PROC, "dnit_consolidado.csv.gz"), index=False, compression={"method": "gzip", "compresslevel": 1})
pd.DataFrame(log).to_csv(os.path.join(PROC, "dnit_log_arquivos.csv"), index=False)
print("\nREGISTROS antes de remover duplicatas:", n_antes, "| depois:", len(tudo))
print("Período das avaliações:", tudo["data"].min().date(), "->", tudo["data"].max().date())
print("PRONTO", flush=True)
