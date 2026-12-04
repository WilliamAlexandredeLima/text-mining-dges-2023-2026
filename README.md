# Text Mining — Corpus DGES/IES (2023–2026)

Repositório de código para o trabalho **Text Mining e Aprendizagem Automática Aplicados à Oferta Formativa e às Condições de Acesso ao Ensino Superior em Portugal**.

## Estado da reprodução

- [x] Reconstrução da amostra supervisionada: 1 042 documentos, 44 classes CNAEF, 729 treino e 313 teste.
- [x] Reprodução independente de TF-IDF + LinearSVC, incluindo validação cruzada estratificada de cinco folds.
- [x] Verificação automática das quatro métricas de teste reportadas no artigo (tolerância `1e-8`).
- [ ] Execução integral do comando com MiniLM: requer instalar `sentence-transformers` e descarregar o modelo pré-treinado na primeira execução. O código está preparado, mas esta etapa ainda não foi executada neste ambiente de auditoria.
- [ ] Modularização integral e teste autónomo das tarefas de K-Means/LDA e extração automática de informação. O notebook exploratório original está preservado sem outputs; estas etapas não devem ser consideradas reproduzidas por este comando.
- [ ] Reconstrução automatizada do corpus desde as fontes DGES/IES. O CSV processado não é distribuído neste repositório; as instruções de obtenção/reconstrução estão em `data/README.md` e o notebook original documenta a recolha.

**Importante:** o repositório não contém dados em bruto, corpus textual, ficheiros de anotação ou modelos de grande dimensão. Estes elementos devem ser obtidos/reconstruídos de acordo com as instruções e condições das fontes. O código valida os dados de entrada e interrompe a execução se a amostra não corresponder à experiência descrita.

## Estrutura

```text
TM-DGES-reproducibilidade/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── experiment.json
├── data/
│   ├── README.md
│   ├── raw/                 # não versionar
│   └── processed/           # não versionar corpus/dados
├── notebooks/
│   └── 00_notebook_exploratorio_original.ipynb
├── scripts/
│   └── reproduce_main_table.py
└── results/                 # resultados de validação da execução local
```

## Ambiente

Recomendado: Python 3.11. O núcleo da reprodução foi testado com Python 3.13.9, pandas 2.2.3, NumPy 2.3.5 e scikit-learn 1.8.0. O ambiente definitivo deve ser fixado e validado também com `sentence-transformers` antes da entrega final.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Dados necessários

Colocar o corpus textual final em:

`data/processed/corpus_textual_DGES_IES_2023_2026.csv`

O ficheiro deve conter, pelo menos, as colunas `document_id`, `area_cnaef` e `texto_lemmatizado_v2`. Ver `data/README.md` para a proveniência e as condições de reconstrução. Não adicionar o CSV ao Git.

## Reprodução da tabela principal

Com os dados e dependências instalados, executar a partir da raiz do repositório:

```bash
python scripts/reproduce_main_table.py
```

O comando:

1. filtra classes CNAEF com pelo menos dez documentos;
2. reconstrói a divisão estratificada 70/30 com `random_state=42`;
3. avalia TF-IDF + LinearSVC e MiniLM + LinearSVC;
4. executa validação cruzada estratificada de cinco folds apenas no treino;
5. calcula as métricas no conjunto de teste e o bootstrap estratificado emparelhado (5 000 reamostragens);
6. grava a tabela e as previsões em `results/`.

Na primeira execução, o modelo `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` é descarregado do Hugging Face. As execuções seguintes podem reutilizar a cache local do Hugging Face.

### Verificação offline parcial

Para testar apenas o ramo TF-IDF sem descarregar o MiniLM:

```bash
python scripts/reproduce_main_table.py --tfidf-only
```

Esta opção é apenas um teste técnico parcial; não substitui a execução integral do comando acima.

## Resultados de referência — TF-IDF

A execução de validação deste repositório reproduziu:

| Métrica | Valor reproduzido | Valor no artigo |
|---|---:|---:|
| F1-macro na validação cruzada | 70,50% | 70,50% |
| Desvio-padrão do F1-macro (5 folds) | 3,92 p.p. | 3,92 p.p. |
| Accuracy no teste | 79,55% | 79,55% |
| Precisão macro no teste | 76,92% | 76,92% |
| Revocação macro no teste | 75,17% | 75,17% |
| F1-macro no teste | 74,87% | 74,87% |

O script contém uma asserção que falha se as quatro métricas do teste divergirem dos valores publicados. O tempo de execução é registado, mas não é usado como critério de igualdade, pois depende do hardware.

## Sementes e parâmetros fixos

- Semente global: `42`.
- Divisão: 70% treino / 30% teste, estratificada por código CNAEF.
- Limiar de inclusão: pelo menos 10 documentos por classe.
- TF-IDF: `lowercase=False`, `ngram_range=(1, 2)`, `min_df=2`, `max_df=0.95`, `sublinear_tf=True`.
- LinearSVC: `C=1.0`, `max_iter=10000`, `random_state=42`.
- Validação cruzada: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- MiniLM: `paraphrase-multilingual-MiniLM-L12-v2`, embeddings normalizados, `batch_size=32`.
- Bootstrap emparelhado: 5 000 reamostragens, estratificadas por classe real, semente `42`.

## Proveniência

O notebook em `notebooks/` preserva o processo exploratório e as decisões analíticas, mas foi limpo de outputs e metadados transitórios. O script executável desta versão é `scripts/reproduce_main_table.py`. Não se deve interpretar a presença do notebook como prova de que todas as células podem ser executadas linearmente fora do Google Colab: o notebook histórico contém referências ao Google Drive e pressupostos do ambiente original.

## Licenciamento e reutilização

Antes da publicação pública, completar este README com a licença escolhida para o código do grupo e manter separada a licença/termos de reutilização das fontes DGES/IES. A licença do código não concede direitos sobre os conteúdos recolhidos.
