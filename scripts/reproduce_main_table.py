#!/usr/bin/env python3
"""Reproduz a comparação principal TF-IDF vs MiniLM + LinearSVC.

A entrada é o corpus textual final, com a coluna texto_lemmatizado_v2.
A preparação dos dados, split e parâmetros seguem as células experimentais
486, 490, 496 e 672-674 do notebook original.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "processed" / "corpus_textual_DGES_IES_2023_2026.csv"
OUT = ROOT / "results"
SEED = 42
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def load_experiment(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Corpus não encontrado: {path}\n"
            "Reconstrua/coloque o ficheiro em data/processed/ conforme data/README.md."
        )
    df = pd.read_csv(path, encoding="utf-8-sig")
    required = {"document_id", "area_cnaef", "texto_lemmatizado_v2"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Colunas obrigatórias em falta: {sorted(missing)}")

    df = df.dropna(subset=["area_cnaef", "texto_lemmatizado_v2"]).copy()
    df = df[df["area_cnaef"].astype(str).str.strip() != "999 Desconhecido ou não especificado"].copy()
    df["codigo_cnaef"] = df["area_cnaef"].astype(str).str.extract(r"^(\d{3})", expand=False)
    counts = df["codigo_cnaef"].value_counts()
    valid = counts[counts >= 10].index
    df = df[df["codigo_cnaef"].isin(valid)].reset_index(drop=True)
    if df["document_id"].duplicated().any():
        raise ValueError("document_id duplicado no conjunto experimental.")
    if len(df) != 1042 or df["codigo_cnaef"].nunique() != 44:
        raise ValueError(
            "A reconstrução não coincide com a experiência publicada: "
            f"{len(df)} documentos / {df['codigo_cnaef'].nunique()} classes; esperado 1042 / 44."
        )
    return df


def split_data(df):
    train_idx, test_idx = train_test_split(
        df.index, test_size=0.30, random_state=SEED,
        stratify=df["codigo_cnaef"].astype(str)
    )
    train = df.loc[train_idx].copy()
    test = df.loc[test_idx].copy()
    assert len(train) == 729 and len(test) == 313
    assert set(train.document_id).isdisjoint(set(test.document_id))
    return train, test


def metric_row(name, y_true, y_pred, cv_mean, cv_sd, fit_seconds, predict_seconds):
    return {
        "Modelo": name,
        "F1-macro CV": cv_mean,
        "DP F1-macro CV": cv_sd,
        "Accuracy teste": accuracy_score(y_true, y_pred),
        "Precisao macro teste": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Revocacao macro teste": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1-macro teste": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Tempo treino final (s)": fit_seconds,
        "Tempo inferencia teste (s)": predict_seconds,
    }


def run_tfidf(train, test):
    Xtr = train["texto_lemmatizado_v2"].fillna("").astype(str)
    Xte = test["texto_lemmatizado_v2"].fillna("").astype(str)
    ytr = train["codigo_cnaef"].astype(str).to_numpy()
    yte = test["codigo_cnaef"].astype(str).to_numpy()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=False, ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)),
        ("classifier", LinearSVC(C=1.0, max_iter=10000, random_state=SEED)),
    ])
    cv_result = cross_validate(
        cv_pipe, Xtr, ytr, cv=cv,
        scoring={"f1_macro": "f1_macro", "accuracy": "accuracy", "precision_macro": "precision_macro", "recall_macro": "recall_macro"},
        return_train_score=False, n_jobs=-1
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=False, ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)),
        ("classifier", LinearSVC(C=1.0, max_iter=10000, random_state=SEED)),
    ])
    t0 = time.perf_counter(); model.fit(Xtr, ytr); fit_s = time.perf_counter() - t0
    t0 = time.perf_counter(); pred = model.predict(Xte); pred_s = time.perf_counter() - t0
    row = metric_row("LinearSVC + TF-IDF", yte, pred, cv_result["test_f1_macro"].mean(), cv_result["test_f1_macro"].std(ddof=1), fit_s, pred_s)
    row["CV folds F1-macro"] = cv_result["test_f1_macro"].tolist()
    row["Dimensoes TF-IDF"] = int(model.named_steps["tfidf"].transform(Xtr).shape[1])
    return row, pred


def run_minilm(df, train, test):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Falta sentence-transformers. Instale requirements.txt e execute novamente.") from exc

    # O notebook original gera embeddings para os 1 042 documentos na ordem de df_experimento.
    texts = df["texto_lemmatizado_v2"].fillna("").astype(str).tolist()
    t0 = time.perf_counter()
    encoder = SentenceTransformer(MODEL_NAME)
    embeddings = encoder.encode(texts, batch_size=32, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)
    encode_s = time.perf_counter() - t0
    E = np.asarray(embeddings, dtype=np.float32)
    if E.shape != (1042, 384):
        raise ValueError(f"Dimensão inesperada dos embeddings: {E.shape}; esperado (1042, 384).")

    # Reconstituir os índices originais do split por document_id, preservando a ordem de df.
    pos = {doc_id: i for i, doc_id in enumerate(df["document_id"].astype(str))}
    train_pos = np.array([pos[x] for x in train["document_id"].astype(str)])
    test_pos = np.array([pos[x] for x in test["document_id"].astype(str)])
    Xtr, Xte = E[train_pos], E[test_pos]
    ytr = train["codigo_cnaef"].astype(str).to_numpy()
    yte = test["codigo_cnaef"].astype(str).to_numpy()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    clf = LinearSVC(random_state=SEED, max_iter=10000)
    cv_result = cross_validate(clf, Xtr, ytr, cv=cv,
        scoring={"f1_macro": "f1_macro", "accuracy": "accuracy", "precision_macro": "precision_macro", "recall_macro": "recall_macro"},
        return_train_score=False, n_jobs=-1)
    model = LinearSVC(random_state=SEED, max_iter=10000)
    t0 = time.perf_counter(); model.fit(Xtr, ytr); fit_s = time.perf_counter() - t0
    t0 = time.perf_counter(); pred = model.predict(Xte); pred_s = time.perf_counter() - t0
    row = metric_row("LinearSVC + MiniLM", yte, pred, cv_result["test_f1_macro"].mean(), cv_result["test_f1_macro"].std(ddof=1), fit_s, pred_s)
    row["CV folds F1-macro"] = cv_result["test_f1_macro"].tolist()
    row["Tempo geração embeddings (s)"] = encode_s
    row["Dimensao embeddings"] = int(E.shape[1])
    return row, pred


def paired_stratified_bootstrap(y_true, pred_a, pred_b, n_boot=5000, seed=SEED):
    y = np.asarray(y_true); a = np.asarray(pred_a); b = np.asarray(pred_b)
    classes = np.unique(y); rng = np.random.default_rng(seed); diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(np.flatnonzero(y == cls), size=np.sum(y == cls), replace=True)
            for cls in classes
        ])
        diffs.append((f1_score(y[idx], a[idx], labels=classes, average="macro", zero_division=0)
                      - f1_score(y[idx], b[idx], labels=classes, average="macro", zero_division=0)) * 100)
    return {"diferenca_F1_TFIDF_menos_MiniLM_pp": (f1_score(y, a, labels=classes, average="macro") - f1_score(y, b, labels=classes, average="macro")) * 100,
            "IC95_inferior_pp": float(np.percentile(diffs, 2.5)),
            "IC95_superior_pp": float(np.percentile(diffs, 97.5)),
            "reamostragens": n_boot,
            "semente": seed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--tfidf-only", action="store_true", help="Executa apenas a verificação offline TF-IDF.")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    df = load_experiment(args.input)
    train, test = split_data(df)
    print(f"Corpus experimental: {len(df)} documentos / {df.codigo_cnaef.nunique()} classes")
    print(f"Treino: {len(train)} | Teste: {len(test)} | seed={SEED}")

    row_tfidf, pred_tfidf = run_tfidf(train, test)
    rows = [row_tfidf]
    preds = {"tfidf": pred_tfidf}
    if not args.tfidf_only:
        row_minilm, pred_minilm = run_minilm(df, train, test)
        rows.append(row_minilm); preds["minilm"] = pred_minilm
        comparison = paired_stratified_bootstrap(test.codigo_cnaef.astype(str).to_numpy(), pred_tfidf, pred_minilm)
        (OUT / "bootstrap_diferenca_modelos.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")

    table = pd.DataFrame(rows)
    if args.tfidf_only:
        table.to_csv(OUT / "validacao_offline_tfidf.csv", index=False, encoding="utf-8-sig")
    else:
        table.to_csv(OUT / "tabela_principal_classificacao.csv", index=False, encoding="utf-8-sig")
        (OUT / "tabela_principal_classificacao.json").write_text(table.to_json(orient="records", force_ascii=False, indent=2), encoding="utf-8")
    if not args.tfidf_only:
        pd.DataFrame({"document_id": test.document_id.astype(str).to_numpy(), "y_true": test.codigo_cnaef.astype(str).to_numpy(), **{f"pred_{k}": v for k,v in preds.items()}}).to_csv(OUT / "previsoes_teste.csv", index=False, encoding="utf-8-sig")
    metadata = {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__, "scikit_learn": sklearn.__version__, "seed": SEED, "test_size": 0.30, "stratified": True, "min_class_count": 10, "text_column": "texto_lemmatizado_v2", "minilm_model": MODEL_NAME if not args.tfidf_only else None}
    (OUT / "environment_run.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nTABELA PRINCIPAL")
    print(table[["Modelo", "F1-macro CV", "DP F1-macro CV", "Accuracy teste", "Precisao macro teste", "Revocacao macro teste", "F1-macro teste"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    if not args.tfidf_only:
        print("\nBootstrap emparelhado:", json.dumps(comparison, ensure_ascii=False))
    print(f"\nResultados guardados em: {OUT}")

    # Controlo de regressão: o TF-IDF tem de reproduzir os valores publicados.
    expected = {"F1-macro teste": 0.7487487091, "Accuracy teste": 0.7955271565, "Precisao macro teste": 0.7691520180, "Revocacao macro teste": 0.7517021489}
    for key, value in expected.items():
        if abs(float(row_tfidf[key]) - value) > 1e-8:
            raise AssertionError(f"Divergência face ao resultado publicado em {key}: {row_tfidf[key]:.10f} vs {value:.10f}")
    print("\nVALIDAÇÃO TF-IDF: métricas do teste coincidem com o artigo (tolerância 1e-8).")

if __name__ == "__main__":
    main()
