# Dados

## Bases originais (`dados/brutos/`, fora do GitHub)

As bases originais somam cerca de 1 GB e não estão no repositório. Para refazer todo o tratamento, baixe-as e coloque-as nestas pastas, com estes nomes:

| Base | Onde baixar | Arquivos usados | Nome esperado |
|---|---|---|---|
| PRF, sinistros em rodovias federais | [Dados abertos da PRF](https://www.gov.br/prf/pt-br/acesso-a-informacao/dados-abertos/dados-abertos-da-prf), seção "Acidentes", arquivos "Agrupados por ocorrência" (`datatranAAAA.zip`) | 2021 a 2026 | `dados/brutos/prf/prf-acidentes-AAAA.csv` |
| DNIT, condições do pavimento (ICM, com IC, IP e ICM por trecho) | [Condições do pavimento, dados abertos do DNIT](https://servicos.dnit.gov.br/dadosabertos/dataset/condicoes-do-pavimento) | Os 70 arquivos mensais de dez/2020 a out/2026 (CSV e XLSX) | `dados/brutos/dnit/dnit-condicoes-pavimento-<mês>-AAAA.csv` ou `.xlsx`, com o mês por extenso e sem acento (ex.: `marco-2024`) |

Cada `datatranAAAA.zip` traz um CSV, que deve ser extraído e renomeado para `prf-acidentes-AAAA.csv`. Os arquivos do DNIT são renomeados para o padrão acima. A lista completa dos 70 arquivos do DNIT, com o que foi lido de cada um, está em `dnit_log_arquivos.csv`.

**Versão dos dados.** A PRF atualiza o arquivo do ano corrente. O estudo usou o arquivo de 2026 baixado em 22/11/2026, que vai até 31/10/2026. Um arquivo baixado depois trará mais meses e não reproduzirá exatamente os números do artigo. Os demais anos e os arquivos do DNIT não mudam.

Sem os originais, ainda é possível refazer todas as análises: os scripts `06` a `11` partem de `dados/tratados/base_pareada.csv.gz`, que está no repositório.

## Bases tratadas (`dados/tratados/`)

| Arquivo | Gerado por | Conteúdo |
|---|---|---|
| `dnit_consolidado.csv.gz` | `01_consolidar_dnit.py` | Um registro por trecho e avaliação. Colunas: `arquivo, aba, uf, rodovia, sentido, km_min, km_max, data, ic, ip, icm, contrato, icm_unif` |
| `dnit_log_arquivos.csv` | `01_consolidar_dnit.py` | O que foi lido, ou descartado, de cada arquivo do DNIT |
| `diagnostico_dnit.txt` | `02_diagnostico_dnit.py` | Cobertura mensal e linhas descartadas |
| `prf_resumo_por_ano.csv` | `03_padronizar_prf.py` | Linhas, ids únicos, mortos e sinistros fatais por ano |
| `base_pareada.csv.gz` | `04_parear.py` | **Base usada nas análises.** Todos os sinistros da PRF, com a avaliação do DNIT quando houve pareamento |
| `perdas_pareamento.csv`, `resumo_pareamento.txt` | `04_parear.py` | Por que sinistros ficaram sem pareamento; resumo descritivo |
| `diagnostico_km.txt`, `km_fora_por_br.csv` | `05_diagnostico_km.py` | Sinistros com km fora dos trechos avaliados |
| `app_agregado.csv`, `app_ip.csv` | `11_base_app.py` | Base pareada agregada para o painel do Streamlit (`app.py`) |

Duas bases intermediárias são regeneradas pelos scripts e ficam fora do GitHub: `prf_padronizada_2021_2026.csv.gz` (`03`) e `km_fora_sinistros.csv.gz` (`05`).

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

## Cuidados

- O IP não mede atrito nem aderência. A condição do pavimento aqui é a de levantamento visual.
- `mortos` na PRF são os registrados no local do sinistro.
- Os pareados são mais letais (9,01% fatais) que os não pareados (5,64%) e têm mais pista simples. O estudo vale para rodovias avaliadas pelo DNIT.
