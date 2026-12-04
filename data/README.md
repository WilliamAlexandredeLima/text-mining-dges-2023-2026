# Dados — proveniência e reconstrução

Este repositório não distribui o corpus textual nem os dados em bruto, de acordo com as instruções de submissão.

## Ficheiro necessário para reproduzir a tabela principal

`processed/corpus_textual_DGES_IES_2023_2026.csv`

Colunas mínimas:
- `document_id`: identificador documental estável;
- `area_cnaef`: código e designação CNAEF;
- `texto_lemmatizado_v2`: texto refinado, tokenizado e lematizado utilizado na classificação supervisionada e na geração dos embeddings.

## Fontes e materiais do processo original

O processo de recolha e integração está documentado no notebook `notebooks/00_notebook_exploratorio_original.ipynb`. Entre os materiais de origem usados no desenvolvimento estiveram o histórico de classificações DGES e os ficheiros das três fases do concurso de 2026, além das páginas de detalhe dos cursos.

Fontes institucionais identificadas no artigo:
- DGES — Guias de acesso ao Ensino Superior: https://www.dges.gov.pt/guias/inddist.asp?dist=13
- IES, I. P.: https://iesuperior.pt/

## Como disponibilizar os dados ao executar

1. Reconstruir o corpus a partir das fontes institucionais, respeitando os termos de utilização, os limites de acesso e a legislação aplicável.
2. Executar as etapas de integração, recolha, limpeza e lematização documentadas no notebook original.
3. Exportar o corpus final com o nome indicado para `data/processed/`.
4. Não versionar o ficheiro CSV nem caches HTML no Git. Cada utilizador deve obter/reconstruir os dados localmente.

**Limitação desta versão:** a reconstrução automatizada de ponta a ponta ainda não foi convertida num script independente do Colab. Por isso, a reprodução da tabela principal pressupõe que o corpus final tenha sido previamente reconstruído e colocado no caminho indicado.
