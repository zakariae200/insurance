"""
Train the claim model and register it.

    python train.py

Before this existed the only way to produce a model was to open ml.ipynb and run
48 cells by hand. That cannot be scheduled, cannot run in CI, and leaves no record
of what produced the file. This script makes training a command, and logs every run
to MLflow so the model has a version, a home, and a provenance trail.

What it deliberately does NOT do: the model comparison, the Optuna search and the
embedding benchmark. Those were exploration - ml.ipynb answered them, and the answers
do not change on every retrain. This trains the model we chose, with the settings we
settled on.

Feature-building rules are imported from src.pipeline rather than restated here.
Training and serving must clean text identically; a second copy of those rules is
how the pipeline silently drifts apart from the model it feeds.

    mlflow ui          # then open http://127.0.0.1:5000 to browse runs
"""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from hashlib import sha256
from pathlib import Path

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from src.pipeline import clean_narrative, device_from_product_code, repair_text

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "claim_use_case_dataset.xlsx"
MODEL_PATH = PROJECT_ROOT / "claim_model.joblib"
SKILL_DIR = PROJECT_ROOT / "skills"

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SEK_PER_EUR = 11.3

# Settled in ml.ipynb: four model families scored within noise of each other, and 25
# Optuna trials made things worse on folds the search had not seen (0.377 vs 0.386).
# These are the defaults that survived.
MODEL_SETTINGS = dict(
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=15,
    min_child_samples=30,
    colsample_bytree=0.7,
    reg_lambda=5.0,
    class_weight="balanced",
    verbose=-1,
    random_state=0,
)

CATEGORICAL = ["country", "coverage", "device_class", "claimType", "policyStatus"]
NUMERIC = ["excessFee_eur", "rrp_eur", "excess_ratio"]


def load_claims() -> pd.DataFrame:
    """Read the source file and apply the correctness fixes from ml.ipynb sections 2-4."""
    df = pd.read_excel(DATA_PATH, sheet_name="Sheet1")

    for column in df.select_dtypes(include="object").columns:
        df[column] = df[column].map(repair_text)

    df["y"] = (df["status"] == "Declined").astype(int)
    df["txt"] = [clean_narrative(a, b) for a, b in zip(df.issueDesc, df.other)]

    # Some claims are the same story re-submitted through another channel, sometimes
    # with the opposite outcome. Grouping them keeps both copies on the same side of
    # a split, so the model cannot score well by memorising one and predicting the other.
    df["group"] = (df.issueDesc.astype(str).str.strip() + "|"
                   + df.policyStartDate.astype(str) + "|" + df.model.astype(str))
    return df


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, TfidfVectorizer, TruncatedSVD, np.ndarray]:
    """Turn claims into the 456 columns the model trains on."""
    rate = df.country.map({"SE": SEK_PER_EUR}).fillna(1.0)

    structured = pd.DataFrame({
        "country":       df.country,
        "coverage":      df.coverage,
        # The device type is missing on 48% of rows but encoded in the product code.
        # The code wins on conflict: deviceType defaults to SMARTPHONE on rows whose
        # product is plainly a watch or a tablet.
        "device_class":  df.productName.map(device_from_product_code).fillna(
            df.deviceType.replace({"WEARABLES": "WEARABLE", "SMARTPHONES": "SMARTPHONE"})),
        "claimType":     df.claimType,
        "policyStatus":  df.policyStatus,
        "excessFee_eur": df.excessFee / rate,          # SE prices in SEK, NL/FI in EUR,
        "rrp_eur":       df.rrp / rate,                # and nothing in the file says so
        "excess_ratio":  df.excessFee / df.rrp.replace(0, np.nan),
    })
    for column in CATEGORICAL:
        structured[column] = structured[column].astype("category")

    # Character n-grams, not words: Nordic inflection would otherwise split one idea
    # across many columns, and the same vectoriser then covers all three languages.
    tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3)
    svd = TruncatedSVD(n_components=64, random_state=0)
    letters = svd.fit_transform(tfidf.fit_transform(df.txt))

    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    meaning = encoder.encode(df.txt.tolist(), batch_size=64,
                             normalize_embeddings=True).astype(np.float32)

    features = pd.concat([
        structured.reset_index(drop=True),
        pd.DataFrame(letters).add_prefix("letters_"),
        pd.DataFrame(meaning).add_prefix("meaning_"),      # kept whole: squeezing these
    ], axis=1)                                             # measured worse (0.371 vs 0.391)

    return features, tfidf, svd, meaning


def evaluate(features: pd.DataFrame, df: pd.DataFrame, folds: int = 5) -> tuple[dict, dict]:
    """Score with group-aware CV, overall and per segment.

    Per segment matters: the headline AUC of 0.72 hides laptops at 0.54, which is
    barely above guessing. A single number would look healthy while the segment
    where risk is highest quietly fails.

    Returns two views of the same numbers:

    * `metrics` - flat floats, which is all MLflow can log.
    * `segment_auc` - nested by dimension, which is what gets saved into the bundle so
      the serving side can look up "how reliable is this model for THIS claim". Without
      it the figures live only in the run history, and anything downstream that needs
      them - the routing rule, the adjuster prompt - has to hardcode a copy that goes
      stale the next time this script runs.
    """
    y = df.y.values
    out_of_fold = np.zeros(len(df))

    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=0)
    for train_rows, test_rows in splitter.split(features, y, groups=df.group):
        model = lgb.LGBMClassifier(**MODEL_SETTINGS)
        model.fit(features.iloc[train_rows], y[train_rows])
        out_of_fold[test_rows] = model.predict_proba(features.iloc[test_rows])[:, 1]

    metrics = {
        "pr_auc":   average_precision_score(y, out_of_fold),
        "roc_auc":  roc_auc_score(y, out_of_fold),
        "brier":    brier_score_loss(y, out_of_fold),
        "baseline": float(y.mean()),
    }
    segment_auc: dict = {"overall": round(metrics["roc_auc"], 3)}

    for column in ["country", "device_class", "claimType"]:
        values = (df.productName.map(device_from_product_code) if column == "device_class"
                  else df[column])
        segment_auc[column] = {}
        for segment, rows in values.groupby(values).groups.items():
            index = df.index.get_indexer(rows)
            if len(index) >= 40 and 0 < y[index].sum() < len(index):
                auc = roc_auc_score(y[index], out_of_fold[index])
                metrics[f"auc_{str(segment).lower().replace(' ', '_')}"] = auc
                segment_auc[column][str(segment)] = round(auc, 3)

    return metrics, segment_auc


class ClaimApprovalModel(mlflow.pyfunc.PythonModel):
    """Wraps the saved bundle so MLflow can register and serve it.

    log_artifact alone only uploads a file - the registry needs a *logged model* it
    knows how to load. Wrapping it also means anything that speaks MLflow can serve
    this without importing our code directly.
    """

    def load_context(self, context):
        from src.pipeline import ClaimScorer
        self.scorer = ClaimScorer(context.artifacts["bundle"])

    def predict(self, context, model_input, params=None):
        claims = (model_input.to_dict("records")
                  if isinstance(model_input, pd.DataFrame) else model_input)
        return pd.DataFrame([self.scorer.score(claim) for claim in claims])


def tracking_uri() -> str:
    """Where runs are recorded.

    MLflow 3 defaults to `sqlite:///mlflow.db` *relative to the working directory*, so
    training from the project root and opening the UI from anywhere else silently point
    at two different databases - one of them empty. Resolving an absolute path removes
    that whole class of confusion.

    MLFLOW_TRACKING_URI overrides it, which is how the same script targets a hosted
    tracking server in production without a code change:

        MLFLOW_TRACKING_URI=https://mlflow.internal.example.com python train.py --promote
    """
    configured = os.getenv("MLFLOW_TRACKING_URI")
    if configured:
        return configured
    return f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"


def current_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=PROJECT_ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "not-a-git-repo"


def skill_versions() -> dict:
    """Hash each SKILL.md.

    Explanations are as much a part of what a customer receives as the score is, so a
    run should record which prompts were live. Model versioning is common; tying prompt
    versions to the same run is what makes an explanation reproducible later.
    """
    hashes = {}
    for path in sorted(SKILL_DIR.glob("*/SKILL.md")):
        digest = sha256(path.read_bytes()).hexdigest()[:12]
        hashes[f"skill_{path.parent.name}"] = digest
    return hashes


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and register the claim model.")
    parser.add_argument("--register", action="store_true",
                        help="register this model as a new version in the MLflow registry")
    parser.add_argument("--promote", action="store_true",
                        help="point the @champion alias at this version (implies --register)")
    parser.add_argument("--experiment", default="claim-approval")
    args = parser.parse_args()
    if args.promote:
        args.register = True

    uri = tracking_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(args.experiment)
    print(f"tracking to {uri}")

    with mlflow.start_run() as run:
        started = time.time()

        df = load_claims()
        print(f"loaded {len(df):,} claims, {df.y.sum()} declined ({df.y.mean():.1%})")

        features, tfidf, svd, _ = build_features(df)
        print(f"built {features.shape[1]} features")

        metrics, segment_auc = evaluate(features, df)
        print(f"PR-AUC {metrics['pr_auc']:.3f} (baseline {metrics['baseline']:.3f})  "
              f"ROC-AUC {metrics['roc_auc']:.3f}")
        weak = {s: a for d in ("country", "device_class", "claimType")
                for s, a in segment_auc[d].items() if a < 0.62}
        print(f"weak segments (AUC < 0.62): {weak or 'none'}")

        model = lgb.LGBMClassifier(**MODEL_SETTINGS).fit(features, df.y.values)

        bundle = {
            "model": model,
            "tfidf": tfidf,
            "tfidf_svd": svd,
            "embedding_model": EMBEDDING_MODEL,
            "column_order": list(features.columns),
            "categories": {c: list(features[c].cat.categories) for c in CATEGORICAL},
            "sek_per_eur": SEK_PER_EUR,
            "trained_on": len(features),
            "decline_rate": float(df.y.mean()),
            # Five predictions from the features this script just built, kept so the
            # serving side can prove it rebuilds them identically. They travel with the
            # artefact rather than being copied into a test, because the same numbers
            # written down by hand would assert something stronger and untrue: that
            # training reproduces bit-for-bit on any machine. It does not. Measured -
            # perturbing the embeddings by 1e-7, the order of a float32 rounding
            # difference between one BLAS library and another, moves one of these from
            # 0.10 to 0.05. Tree splits are thresholds, so a value that drifts across
            # one flips a leaf. Comparing within a single run removes that variable and
            # leaves the one that matters: does pipeline.py agree with train.py?
            "golden_predictions": model.predict_proba(features.head(5))[:, 1].tolist(),
            # Measured here, consumed at serving time by ClaimScorer.reliability_for.
            # This is the single source of truth for "how much should this score be
            # trusted": the routing rule and the adjuster prompt both read it, so a
            # retrain updates them without anyone editing a threshold or a prompt.
            "segment_auc": segment_auc,
        }
        joblib.dump(bundle, MODEL_PATH)
        print(f"saved {MODEL_PATH.name} ({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")

        # --- everything needed to reproduce or audit this model -------------------
        mlflow.log_params({**MODEL_SETTINGS,
                           "embedding_model": EMBEDDING_MODEL,
                           "sek_per_eur": SEK_PER_EUR,
                           "n_features": features.shape[1]})
        mlflow.log_metrics(metrics)
        mlflow.set_tags({"git_commit": current_commit(),
                         "dataset_rows": len(df),
                         "training_seconds": round(time.time() - started),
                         **skill_versions()})
        logged = mlflow.pyfunc.log_model(
            name="claim_model",
            python_model=ClaimApprovalModel(),
            artifacts={"bundle": str(MODEL_PATH)},
            registered_model_name="claim-model" if args.register else None,
        )

        if args.register:
            client = mlflow.MlflowClient()
            version = max(
                (v.version for v in client.search_model_versions("name='claim-model'")),
                key=int,
            )

            # Recorded on the version itself, so "which model is live, and how good was
            # it?" is answerable from the registry without opening the run.
            client.set_model_version_tag("claim-model", version, "pr_auc",
                                         f"{metrics['pr_auc']:.4f}")
            client.set_model_version_tag("claim-model", version, "git_commit",
                                         current_commit())

            # Aliases, not stages. MLflow deprecated Staging/Production stages in 2.9;
            # an alias is a movable pointer, so promoting is repointing @champion at a
            # new version and rolling back is repointing it at the old one.
            if args.promote:
                client.set_registered_model_alias("claim-model", "champion", version)
                print(f"registered claim-model v{version} and set alias @champion")
            else:
                print(f"registered claim-model v{version} "
                      f"(not promoted - run with --promote to move @champion)")
        else:
            print(f"logged model at {logged.model_uri} (not registered)")

        print(f"\nrun {run.info.run_id}  ->  mlflow ui")


if __name__ == "__main__":
    main()
