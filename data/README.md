# Dados

## Onde baixar os brutos (não versionados)

Coloque os arquivos originais em:

- `data/raw/prf/prf-acidentes-AAAA.csv` (PRF, dados abertos de acidentes, 2007 a 2026; o estudo usa 2021 em diante).
- `data/raw/dnit/dnit-condicoes-pavimento-<mês>-AAAA.csv|xlsx` (DNIT, condições do pavimento, nov/2020 a out/2026).

Os brutos ficam fora do GitHub por tamanho. O que o repositório guarda em `data/processed/` basta para refazer o pareamento e as análises.

## Arquivos de `data/processed/`

| Arquivo | Gerado por | Conteúdo |
|---|---|---|
| `dnit_consolidado.csv.gz` | `01_consolidar_dnit.py` | Um registro por trecho e avaliação. Colunas: `arquivo, aba, uf, rodovia, sentido, km_min, km_max, data, ic, ip, icm, contrato, icm_unif` |
| `dnit_log_arquivos.csv` | `01_consolidar_dnit.py` | O que foi lido, ou descartado, de cada arquivo do DNIT |
| `diagnostico_dnit.txt` | `02_diagnostico_dnit.py` | Cobertura mensal e linhas descartadas |
| `prf_resumo_por_ano.csv` | `03_padronizar_prf.py` | Linhas, ids únicos, mortos e sinistros fatais por ano |
| `base_pareada.csv.gz` | `04_parear.py` | Todos os sinistros da PRF, com a avaliação do DNIT quando houve pareamento |
| `perdas_pareamento.csv`, `resumo_pareamento.txt` | `04_parear.py` | Por que sinistros ficaram sem pareamento; resumo descritivo |
| `diagnostico_km.txt`, `km_fora_por_br.csv` | `05_diagnostico_km.py` | Sinistros com km fora dos trechos avaliados |

| `app_agregado.csv` | `11_base_app.py` | Base pareada agregada por faixa do IP, tipo de pista, traçado, uso do solo e ano (`n`, `fatais`, `mortos`). É a única entrada do `app.py` |

`prf_padronizada_2021_2026.csv.gz` (intermediária, 20 MB) é gerada pelo `03_padronizar_prf.py` e fica só na máquina.

## Dicionário de `base_pareada.csv.gz`

Uma linha por sinistro (403.882). Colunas da PRF, mantidas como no original: `id, dia_semana, horario, uf, br, km, municipio, causa_acidente, tipo_acidente, classificacao_acidente, fase_dia, sentido_via, condicao_metereologica, tipo_pista, tracado_via, uso_solo, pessoas, mortos, feridos_leves, feridos_graves, ilesos, ignorados, feridos, veiculos, latitude, longitude, regional, delegacia, uop`.

Colunas criadas pelos scripts:

| Coluna | Significado |
|---|---|
| `arquivo_ano` | Ano do arquivo da PRF de origem |
| `data` | Data do sinistro |
| `fatal` | 1 se `mortos >= 1`, 0 caso contrário |
| `ufbr_no_dnit` | A combinação UF/BR existe em alguma avaliação do DNIT |
| `km_coberto` | O km do sinistro cai dentro de um trecho avaliado |
| `data_aval` | Data da avaliação do DNIT usada no pareamento (estritamente anterior ao sinistro) |
| `defasagem_dias` | Dias entre `data_aval` e `data`, no máximo 365 |
| `ic`, `ip`, `icm` | Índices da avaliação pareada, escala 0 (melhor) a 100. `icm = 0,3*ic + 0,7*ip` |
| `dir_match` | A avaliação é do mesmo sentido da via do sinistro (C/D). Há prioridade para o mesmo sentido |
| `pareado` | O sinistro recebeu avaliação |
| `faixa_ip` | Res. DNIT 5/2022: Bom (IP < 30), Regular (30 a < 50), Ruim (50 a < 70), Péssimo (>= 70) |
| `situacao` | `pareado`, ou o motivo da perda: A (BR/UF sem avaliação), B (km fora dos trechos), C (sem avaliação anterior), D (avaliação anterior com mais de 12 meses) |

## Variáveis derivadas nas análises

Os scripts `06` a `11` criam estas variáveis a partir de `base_pareada.csv.gz`; elas não estão no arquivo.

| Variável | Regra |
|---|---|
| Amostra de análise | `pareado == True`: 185.512 sinistros |
| Traçado agrupado | `tracado_via` traz valores combinados com ";". Se contém "Curva": Curva. Senão, se contém "Reta": Reta. Senão, se contém Interseção, Rotatória, Retorno ou Cruzamento: Interseção/retorno. Os demais: Outros |
| Uso do solo | `uso_solo` = Sim: Urbano; Não: Rural |
| Ano | Ano de `data` |
| Cluster | `uf` + `br`, usado no bootstrap e nos erros-padrão do MQO (223 grupos) |

## Saídas das análises (`output/`)

Cada pasta é gerada por um script e pode ser refeita rodando-o a partir da raiz do repositório.

| Pasta | Script | Conteúdo |
|---|---|---|
| `output/auditoria/` | `06_auditoria_base.py` | `auditoria_base.txt` e `checagens.csv` (54 checagens com a base pareada; o script faz 12 a mais se os CSV brutos da PRF estiverem em `data/raw/prf/`) e `defasagem_por_trimestre.csv` |
| `output/descritiva/` | `07_descritiva.py` | `t1` a `t6` (pareados x não pareados, % de fatais com IC de Wilson, faixa por modificador, distribuição do IP, composição de pista, IP discreto) e `fig1` a `fig3` |
| `output/inferencia/` | `08_inferencia.py` | `f1_qui_quadrado.csv`, `f2_pares.csv` (6 pares, Holm), `f3_por_nivel.csv`, `f3_homogeneidade.csv` e `fig4` |
| `output/robustez/` | `09_robustez.py` | `sensibilidades.csv` (S1 a S5), `s6_mortes_por_100_por_faixa.csv`, `s7_bootstrap_cluster.csv`, `diagnostico_exploratorio_periodo.csv` (não previsto na especificação) e `fig5` |
| `output/mqo/` | `10_mqo.py` | `mqo.csv`: modelo de probabilidade linear com erro-padrão por BR x UF, para faixas e IP contínuo (análise exploratória) |

## Cuidados

- O IP não mede atrito nem aderência. A condição do pavimento aqui é a de levantamento visual.
- `mortos` na PRF são os registrados no local do sinistro.
- Os pareados são mais letais (9,01% fatais) que os não pareados (5,64%) e têm mais pista simples. O estudo vale para rodovias avaliadas pelo DNIT.
