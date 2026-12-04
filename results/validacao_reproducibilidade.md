# Relatório de validação local — ramo TF-IDF

- Data da execução: 2026-12-03
- Python: 3.13.9
- pandas: 2.2.3
- NumPy: 2.3.5
- scikit-learn: 1.8.0
- Corpus experimental: 1 042 documentos, 44 classes
- Divisão: 729 treino / 313 teste, estratificada, `random_state=42`
- Representação: `texto_lemmatizado_v2`

| Métrica | Valor reproduzido | Referência do artigo |
|---|---:|---:|
| F1-macro CV (5 folds) | 0,7050 | 0,7050 |
| DP F1-macro CV | 0,0392 | 0,0392 |
| Accuracy teste | 0,7955271565 | 0,7955271565 |
| Precisão macro teste | 0,7691520180 | 0,7691520180 |
| Revocação macro teste | 0,7517021489 | 0,7517021489 |
| F1-macro teste | 0,7487487091 | 0,7487487091 |

**Resultado:** aprovado para a reprodução independente do ramo TF-IDF. A execução integral que inclui MiniLM, o bootstrap emparelhado e as restantes tarefas do artigo continua por validar.
