# Condição do pavimento e letalidade dos sinistros nas rodovias federais: evidências com dados da PRF e do DNIT, 2021–2026

Trabalho final de Estatística Econômica II (UFRN, DEPEC/CCSA). Prof. Gabriel Antony Leal de Miranda.

**Integrantes:** Ana Luisa Araujo de Oliveira, Daiene Rodrigues da Silva, Lucas Vieira do Nascimento.

**Artigo:** [`artigo/principal.pdf`](artigo/principal.pdf)

## Objetivo

Verificar se a condição do pavimento, medida pelo Índice de Pavimentação (IP) do DNIT na avaliação anterior ao sinistro, está associada à proporção de sinistros com morte nas rodovias federais.

- **H0:** a proporção de sinistros com morte é igual entre as quatro faixas do IP (Bom, Regular, Ruim, Péssimo).
- **H1:** a proporção difere em ao menos duas faixas (teste bilateral).
- **Secundária:** a associação muda com o tipo de pista, o traçado e o uso do solo.

Os resultados são lidos como associações, não como efeitos causais.

## Fontes dos dados

- **PRF:** [dados abertos de sinistros em rodovias federais](https://www.gov.br/prf/pt-br/acesso-a-informacao/dados-abertos/dados-abertos-da-prf), de 2021 a outubro de 2026 (403.882 sinistros).
- **DNIT:** [condições do pavimento](https://servicos.dnit.gov.br/dadosabertos/dataset/condicoes-do-pavimento), com IP, IC e ICM por trecho, de novembro de 2020 a outubro de 2026.
- **Base pareada:** cada sinistro recebe a avaliação do DNIT anterior a ele, no mesmo trecho, com até 365 dias de defasagem. São 185.512 sinistros pareados (45,9%).

Como baixar as bases originais, a versão usada e o dicionário de variáveis estão em [`dados/README.md`](dados/README.md).

## Software

- Python 3.13, com as bibliotecas de [`requirements.txt`](requirements.txt): pandas, numpy, scipy, statsmodels, matplotlib, openpyxl e python-calamine (leitura das planilhas do DNIT), além de streamlit e altair para o painel.
- LaTeX, no modelo de artigo da disciplina (abnTeX2), compilado com pdfLaTeX e BibTeX.

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `artigo/` | PDF final (`principal.pdf`) e o projeto LaTeX: `principal.tex`, `referencias.bib`, `config/` e `figuras/` |
| `dados/brutos/` | Bases originais da PRF e do DNIT. Não estão no GitHub, pelo tamanho; ver `dados/README.md` |
| `dados/tratados/` | Bases geradas pelos códigos, incluindo a base usada nas análises (`base_pareada.csv.gz`) |
| `codigos/` | Scripts em Python, numerados na ordem de execução |
| `output/figuras/` | Figuras 1 a 5 do artigo, em PDF e PNG |
| `output/tabelas/` | Tabelas e estimativas, em CSV, e o relatório de auditoria da base |
| `app.py` | Painel interativo no Streamlit |

## Como reproduzir

Instale as dependências e rode os scripts a partir da raiz do repositório:

```
pip install -r requirements.txt
```

**1. Tratamento dos dados** (precisa das bases originais em `dados/brutos/`):

```
python codigos/01_consolidar_dnit.py
python codigos/02_diagnostico_dnit.py
python codigos/03_padronizar_prf.py
python codigos/04_parear.py
python codigos/05_diagnostico_km.py
```

**2. Análises** (precisam só de `dados/tratados/`, que já está no repositório):

```
python codigos/06_auditoria_base.py
python codigos/07_descritiva.py
python codigos/08_inferencia.py
python codigos/09_robustez.py
python codigos/10_mqo.py
python codigos/11_base_app.py
```

| Script | O que faz | Saídas |
|---|---|---|
| `01_consolidar_dnit.py` | Lê os 70 arquivos do DNIT e junta as avaliações de pavimento | `dados/tratados/dnit_consolidado.csv.gz` |
| `02_diagnostico_dnit.py` | Cobertura mensal das avaliações | `dados/tratados/diagnostico_dnit.txt` |
| `03_padronizar_prf.py` | Junta e padroniza os sinistros da PRF de 2021 a 2026 | `dados/tratados/prf_resumo_por_ano.csv` |
| `04_parear.py` | Associa cada sinistro à avaliação anterior do trecho | `dados/tratados/base_pareada.csv.gz` |
| `05_diagnostico_km.py` | Sinistros com km fora dos trechos avaliados | `dados/tratados/diagnostico_km.txt` |
| `06_auditoria_base.py` | 54 checagens da base pareada (66 com as bases originais presentes) | `output/tabelas/auditoria_base.txt`, `checagens.csv` |
| `07_descritiva.py` | Estatísticas descritivas, figuras 1 e 2 | `output/tabelas/t1` a `t6`, `output/figuras/fig1`, `fig2` |
| `08_inferencia.py` | Qui-quadrado 4x2, testes Z de duas proporções e intervalos de confiança, figura 4 | `output/tabelas/f1`, `f2`, `f2b`, `f3`, `output/figuras/fig4` |
| `09_robustez.py` | Sensibilidades e diagnósticos, figuras 3 e 5 | `output/tabelas/sensibilidades.csv` e demais, `output/figuras/fig3`, `fig5` |
| `10_mqo.py` | Regressão linear simples (MQO) da letalidade sobre o IP | `output/tabelas/mqo.csv` |
| `11_base_app.py` | Base agregada do painel | `dados/tratados/app_agregado.csv`, `app_ip.csv` |

Cada estatística é calculada duas vezes, uma pelas fórmulas do livro-texto e outra pelas funções do scipy e do statsmodels; os scripts param se os resultados divergirem. Os valores citados no artigo também são conferidos dentro dos scripts.

**3. Artigo.** As figuras de `output/figuras/` são copiadas para `artigo/figuras/`. Para compilar, rode na pasta `artigo/`: `pdflatex principal`, `bibtex principal` e `pdflatex principal` duas vezes. O projeto também compila no Overleaf.

## Painel interativo

O painel está publicado em https://viz-artigo-estatistica.streamlit.app/. Ele mostra a proporção de sinistros com morte por faixa do IP, com intervalo de confiança de 95%, para o recorte escolhido (tipo de pista, traçado, uso do solo e ano). Para rodar localmente:

```
streamlit run app.py
```

## Convenções do grupo

- Mensagens de commit dizem o que mudou ("Cria tabela de estatísticas descritivas"), sem "final" ou "teste2".
- Cada integrante trabalha em uma parte e registra com a própria conta.
