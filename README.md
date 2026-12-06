# Condição do pavimento (IP) e letalidade nas rodovias federais

Trabalho final de Estatística Econômica II (UFRN, DEPEC/CCSA). Prof. Gabriel Antony Leal de Miranda.

**Integrantes:** Ana Luisa Araujo de Oliveira, Daiene Rodrigues da Silva, Lucas Vieira do Nascimento.

## Pergunta

A condição do pavimento, medida pelo Índice de Pavimentação (IP) do DNIT antes do sinistro, está associada à gravidade dos sinistros nas rodovias federais? O desfecho é a proporção de sinistros com morte.

- **H0:** a proporção de sinistros com morte é igual entre as quatro faixas do IP (Bom, Regular, Ruim, Péssimo).
- **H1:** a proporção difere em ao menos duas faixas (teste bilateral).
- **Secundária:** a associação muda com o tipo de pista, o traçado e o uso do solo.

Os resultados são lidos como associações, não como efeitos causais.

## Dados

- **PRF:** sinistros em rodovias federais, 2021 a out/2026 (403.882 registros).
- **DNIT:** Índice de Condição da Manutenção, com IP, IC e ICM por trecho, nov/2020 a out/2026.
- **Base pareada:** cada sinistro recebe a avaliação do DNIT anterior ao sinistro, no mesmo trecho, com até 365 dias de defasagem. 185.512 sinistros (45,9%) pareados. Detalhes e dicionário em [`data/README.md`](data/README.md).

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `data/raw/` | Dados brutos da PRF e do DNIT. Não sobem para o GitHub (ver `data/README.md`) |
| `data/processed/` | Bases consolidadas e relatórios gerados pelos scripts |
| `scripts/` | Código numerado, na ordem de execução |
| `notebooks/` | Exploração inicial no Colab |
| `artigo/` | Fonte LaTeX (`principal.tex`, `referencias.bib`, `config/`) |

## Como reproduzir

Python 3.13. Instale as dependências e rode os scripts a partir da raiz do repositório, com os brutos em `data/raw/prf/` e `data/raw/dnit/`:

```
pip install -r requirements.txt
python scripts/01_consolidar_dnit.py
python scripts/02_diagnostico_dnit.py
python scripts/03_padronizar_prf.py
python scripts/04_parear.py
python scripts/05_diagnostico_km.py
python scripts/06_auditoria_base.py
python scripts/07_descritiva.py
python scripts/08_inferencia.py
python scripts/09_robustez.py
python scripts/10_mqo.py
```

Os scripts `06` a `10` precisam apenas de `data/processed/base_pareada.csv.gz` (o `06` também usa `dnit_consolidado.csv.gz`) e gravam em `output/`. A descrição de cada saída está em [`data/README.md`](data/README.md).

Para só refazer o pareamento, sem os brutos, basta ter `data/processed/dnit_consolidado.csv.gz` e `prf_padronizada_2021_2026.csv.gz` e rodar o `04_parear.py`. A segunda é regenerável pelo `03_padronizar_prf.py` e não está no repositório.

## App

O app está publicado em https://viz-artigo-estatistica.streamlit.app/. O código (`app.py`) mostra a proporção de sinistros com morte por faixa do IP, com intervalo de confiança de Wilson, para o recorte escolhido (tipo de pista, traçado, uso do solo e ano). Ele lê só a base agregada `data/processed/app_agregado.csv`, gerada por `scripts/11_base_app.py` a partir da base pareada.

```
python scripts/11_base_app.py
streamlit run app.py
```

## Convenções do grupo

- Mensagens de commit dizem o que mudou ("Cria tabela de estatísticas descritivas"), sem "final" ou "teste2".
- Cada integrante trabalha em uma parte e registra com a própria conta.
