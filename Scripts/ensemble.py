"""
M1 (XGBoost on PROs) + RAW clinical features -> Secondary model
"""

import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
import shap
from scipy.special import logit

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    roc_auc_score, accuracy_score, confusion_matrix,
    f1_score, brier_score_loss, fbeta_score,
    balanced_accuracy_score, precision_score, recall_score,
)
from sklearn.preprocessing import (
    OrdinalEncoder, StandardScaler, OneHotEncoder, LabelEncoder,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.calibration import calibration_curve

SEED = 1234


# ==============================================================================
# 0. HELPERS
# ==============================================================================

def bootstrap_auc(y, p, n=1000):
    aucs = []
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(SEED)
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        y_b, p_b = y[idx], p[idx]
        if len(np.unique(y_b)) < 2:
            continue
        aucs.append(roc_auc_score(y_b, p_b))
    if not aucs:
        raise ValueError("bootstrap_auc: all bootstrap samples had single class")
    return np.percentile(aucs, [2.5, 97.5])


def select_threshold_from_oof(y_true, y_prob, metric="f0.5",
                              t_min=0.05, t_max=0.95, n=181):
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    if len(np.unique(y_true)) < 2:
        return 0.5, float('nan')
    thresholds = np.linspace(t_min, t_max, int(n))
    scores = []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        if metric == "f1_weighted":
            s = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        elif metric == "balanced_acc":
            s = balanced_accuracy_score(y_true, y_pred)
        elif metric == "f0.5":
            s = fbeta_score(y_true, y_pred, beta=0.5, zero_division=0)
        elif metric == "f2":
            s = fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)
        else:
            raise ValueError(f"Unknown metric: {metric}")
        scores.append(s)
    best_idx = int(np.argmax(scores))
    return float(thresholds[best_idx]), float(scores[best_idx])


def plot_prob_density(y_true, y_probs, threshold=0.5, title="Prob density"):
    plt.figure(figsize=(8, 4))
    sns.kdeplot(y_probs[y_true == 0], fill=True, color='blue',
                label='Class 0', alpha=0.3)
    sns.kdeplot(y_probs[y_true == 1], fill=True, color='red',
                label='Class 1', alpha=0.3)
    plt.axvline(threshold, color='black', linestyle='--',
                label=f'Threshold {threshold:.2f}')
    plt.title(title)
    plt.xlabel('Predicted Probability')
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_confusion(y_true, y_pred, title, cmap='Blues'):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    labels = [f"{v1}\n{v2}\n({v3:.1%})" for v1, v2, v3 in zip(
        ['TN', 'FP', 'FN', 'TP'], cm.flatten(), cm.flatten() / np.sum(cm)
    )]
    labels = np.asarray(labels).reshape(2, 2)
    sns.heatmap(cm, annot=labels, fmt='', cmap=cmap, cbar=False)
    plt.title(title)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.show()


# ==============================================================================
# 1. M1 — XGBoost on PROs (visit-level), with fold ensemble support
# ==============================================================================

class M1_XGBoost_PROs:
    """Visit-level XGBoost on PROs. Stores per-fold artefacts for ensemble."""

    def __init__(self, outcome, predictors, data, splits):
        self.outcome = outcome
        self.predictors = predictors
        self.data = data.reset_index(drop=True)
        self.splits = splits
        self.all_shap_vals = None
        self.all_feats = None
        self.fold_artefacts = []  # populated by run()

    def _preprocess(self):
        feat = self.data[self.predictors + [self.outcome]].copy()
        obj_cols = feat.select_dtypes(include='object').columns
        feat[obj_cols] = feat[obj_cols].astype('category')
        X = feat.drop(columns=[self.outcome])
        y = pd.Series(pd.Categorical(feat[self.outcome]).codes, index=feat.index)
        cat_cols = X.select_dtypes(include='category').columns.tolist()
        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        return X, y, cat_cols, num_cols

    def run(self, max_shap_bg=100):
        X, y, cat_cols, num_cols = self._preprocess()
        oof_probs = np.zeros(len(y))
        aucs = []
        shap_vals_list, X_train_list = [], []
        self.fold_artefacts = []

        for fold, (tr_idx, te_idx) in enumerate(self.splits, 1):
            X_tr, X_te = X.iloc[tr_idx].copy(), X.iloc[te_idx].copy()
            y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]

            # Per-fold preprocessing artefacts
            imp_n = SimpleImputer(strategy='mean') if num_cols else None
            imp_c = SimpleImputer(strategy='most_frequent') if cat_cols else None
            enc = None

            if num_cols:
                X_tr[num_cols] = imp_n.fit_transform(X_tr[num_cols])
                X_te[num_cols] = imp_n.transform(X_te[num_cols])
            if cat_cols:
                X_tr[cat_cols] = imp_c.fit_transform(X_tr[cat_cols])
                X_te[cat_cols] = imp_c.transform(X_te[cat_cols])
                for c in cat_cols:
                    X_tr[c] = pd.Categorical(X_tr[c])
                    X_te[c] = pd.Categorical(X_te[c])

                cat_to_encode = [c for c in cat_cols if c not in num_cols]
                if cat_to_encode:
                    enc = OrdinalEncoder(handle_unknown="use_encoded_value",
                                         unknown_value=-1)
                    X_tr[cat_to_encode] = enc.fit_transform(X_tr[cat_to_encode])
                    X_te[cat_to_encode] = enc.transform(X_te[cat_to_encode])

            X_tr_enc, X_te_enc = X_tr, X_te

            model = xgb.XGBClassifier(
                objective='binary:logistic', eval_metric='logloss',
                n_estimators=200, max_depth=2, learning_rate=0.01,
                subsample=0.7, colsample_bytree=0.7,
                reg_lambda=2.0, min_child_weight=5,
                random_state=SEED, n_jobs=-1,
            )
            model.fit(X_tr_enc, y_tr)
            p = model.predict_proba(X_te_enc)[:, 1]
            oof_probs[te_idx] = p
            aucs.append(roc_auc_score(y_te, p))

            self.fold_artefacts.append({
                'model': model,
                'imp_n': imp_n,
                'imp_c': imp_c,
                'enc': enc,
                'num_cols': num_cols,
                'cat_cols': cat_cols,
                'feature_order': X_tr_enc.columns.tolist(),
            })

            bg = X_tr_enc.sample(min(max_shap_bg, len(X_tr_enc)), random_state=SEED)
            explainer = shap.Explainer(model, bg)
            # explainer = shap.Explainer(model.predict, bg)
            sv = explainer(X_tr_enc)
            shap_vals_list.append(sv.values)
            X_train_list.append(X_tr_enc)

        self.all_shap_vals = np.vstack(shap_vals_list)
        self.all_feats = pd.concat(X_train_list, axis=0)
        print(f"  M1 mean CV AUC: {np.mean(aucs):.4f}")
        return oof_probs, np.mean(aucs)

    def _predict_fold(self, art, X_new):
        """Apply one fold's preprocessing and return predictions."""
        Xp = X_new.copy()
        if art['num_cols']:
            Xp[art['num_cols']] = art['imp_n'].transform(Xp[art['num_cols']])
        if art['cat_cols']:
            Xp[art['cat_cols']] = art['imp_c'].transform(Xp[art['cat_cols']])
            for c in art['cat_cols']:
                Xp[c] = pd.Categorical(Xp[c])
            if art['enc'] is not None:
                cat_to_enc = [c for c in art['cat_cols'] if c not in art['num_cols']]
                if cat_to_enc:
                    Xp[cat_to_enc] = art['enc'].transform(Xp[cat_to_enc])
        Xp = Xp[art['feature_order']]
        return art['model'].predict_proba(Xp)[:, 1]

    def predict_ensemble(self, X_new):
        """Return (mean, std) of predictions across all fold models."""
        per_fold = np.stack(
            [self._predict_fold(art, X_new) for art in self.fold_artefacts],
            axis=0,
        )
        return np.mean(per_fold, axis=0), np.std(per_fold, axis=0)

    def compute_oof_uncertainty(self):
        """Std of predictions for each training sample across all 5 fold models.

        Every fold model predicts ALL training rows (even those it trained on),
        so we can compute per-sample disagreement across the ensemble.
        """
        all_preds = []
        X_train = self.data[self.predictors].copy()
        obj_cols = X_train.select_dtypes(include='object').columns
        X_train[obj_cols] = X_train[obj_cols].astype('category')
        for art in self.fold_artefacts:
            all_preds.append(self._predict_fold(art, X_train))
        return np.std(np.stack(all_preds, axis=0), axis=0)

    def plot_shap(self, title_prefix="M1"):
        if self.all_shap_vals is None:
            return
        plt.figure()
        shap.summary_plot(
            self.all_shap_vals, features=self.all_feats,
            feature_names=self.all_feats.columns.tolist(),
            plot_type='violin', max_display=40, show=False,
        )
        plt.title(f"{title_prefix} SHAP Summary")
        plt.tight_layout()
        plt.show()


# ==============================================================================
# 2. Secondary model — M1_Prob + raw clinical features
# ==============================================================================

def build_secondary_pipeline(num_cols, cat_cols, C=0.1, l1_ratio=0.5):
    """ElasticNet logistic regression. M1_LogOdds should already be in num_cols."""
    num_t = Pipeline([
        ('imp', SimpleImputer(strategy='mean')),
        ('sc', StandardScaler()),
    ])
    cat_t = Pipeline([
        ('imp', SimpleImputer(strategy='most_frequent')),
        ('enc', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    pre = ColumnTransformer([
        ('num', num_t, num_cols),
        ('cat', cat_t, cat_cols),
    ], remainder='passthrough')

    model = LogisticRegression(
        penalty='elasticnet', solver='saga',
        C=C, l1_ratio=l1_ratio,
        max_iter=5000, random_state=SEED,
    )
    return Pipeline([('pre', pre), ('model', model)])


def get_secondary_feature_names(pipeline):
    try:
        raw = pipeline.named_steps['pre'].get_feature_names_out()
        return [n.replace('num__', '').replace('cat__', '')
                 .replace('remainder__', '') for n in raw]
    except Exception:
        return None


# ==============================================================================
# 3. Main pipeline
# ==============================================================================

def train_and_evaluate(
    train_df, test_df, outcome_col,
    pro_cols, clinical_cols,
    patient_id_col='record_id',
    secondary_C=0.1,
    secondary_l1_ratio=0.5,
    threshold_metric='f0.5',
    calibration_bins=5,            # n_bins for the calibration-curve plot
):
    """
    Architecture:
        PROs ──→ M1 (XGB fold-ensemble) ──→ logit(M1_Prob) = M1_LogOdds ┐
                                                                        ├→ M2 → CTCAE-DIGEST
        clinical (RAW features) ───────────────────────────────────────┘

    M2 is an ElasticNet logistic regression (sparse feature selection) fed the
    M1 log-odds (not the raw probability); no M1 uncertainty feature and no
    explicit probability calibration.
    """
    print("=" * 60)
    print("PIPELINE: M1 ensemble + raw clinical → Secondary")
    print("=" * 60)

    train_df = train_df.copy().reset_index(drop=True)
    test_df = test_df.copy().reset_index(drop=True)

    le = LabelEncoder()
    y_train = le.fit_transform(train_df[outcome_col].astype(str))
    unknown = set(test_df[outcome_col].astype(str).unique()) - set(le.classes_)
    if unknown:
        raise ValueError(f"Unseen test labels: {sorted(unknown)}")
    y_test = le.transform(test_df[outcome_col].astype(str))
    train_df[outcome_col] = y_train
    test_df[outcome_col] = y_test

    print(f"\nLabel mapping: " + ", ".join(f"{i}={c}" for i, c in enumerate(le.classes_)))
    print(f"Train visits: {len(train_df)}, patients: {train_df[patient_id_col].nunique()}")
    print(f"Test visits:  {len(test_df)},  patients: {test_df[patient_id_col].nunique()}")
    print(f"Train prevalence: {y_train.mean():.3f}")

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits = list(sgkf.split(train_df, y_train,
                             groups=train_df[patient_id_col]))

    # ---------- M1: XGBoost on PROs ----------
    print("\n>>> M1: XGBoost on PROs (saving fold models) <<<")
    m1 = M1_XGBoost_PROs(outcome_col, pro_cols, train_df, splits)
    oof_m1, auc_m1 = m1.run()

    # ---------- M1 ensemble prediction on test (no full retrain) ----------
    test_pro = test_df[pro_cols].copy()
    obj_cols_test = test_pro.select_dtypes(include='object').columns
    test_pro[obj_cols_test] = test_pro[obj_cols_test].astype('category')
    test_prob_m1, test_prob_m1_std = m1.predict_ensemble(test_pro)
    oof_m1_std = m1.compute_oof_uncertainty()

    print(f"\nM1 distribution check:")
    print(f"  OOF M1:       mean={oof_m1.mean():.3f}, std={oof_m1.std():.3f}")
    print(f"  Test M1:      mean={test_prob_m1.mean():.3f}, std={test_prob_m1.std():.3f}")
    print(f"  drift:        {test_prob_m1.mean() - oof_m1.mean():+.3f}")
    print(f"  OOF M1 unc:   mean={oof_m1_std.mean():.3f}, std={oof_m1_std.std():.3f}")
    print(f"  Test M1 unc:  mean={test_prob_m1_std.mean():.3f}, std={test_prob_m1_std.std():.3f}")

    # ---------- Build secondary training matrix ----------
    # Feed M1 log-odds (not the raw probability); no M1 uncertainty feature.
    X_sec_train = train_df[clinical_cols].copy()
    X_sec_train['M1_LogOdds'] = logit(np.clip(oof_m1, 1e-5, 1 - 1e-5))

    sec_num_cols = X_sec_train.select_dtypes(include=np.number).columns.tolist()
    sec_cat_cols = X_sec_train.select_dtypes(exclude=np.number).columns.tolist()

    print(f"\nSecondary feature matrix: {X_sec_train.shape}")
    print(f"  numeric: {len(sec_num_cols)} (incl. M1_LogOdds)")
    print(f"  categorical: {len(sec_cat_cols)}")

    # ---------- Secondary OOF CV ----------
    print("\n>>> Secondary OOF CV <<<")
    oof_sec = np.zeros(len(y_train))
    aucs_sec = []
    sgkf2 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    groups = train_df[patient_id_col].values

    for tr, va in sgkf2.split(X_sec_train, y_train, groups=groups):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pipe = build_secondary_pipeline(
                sec_num_cols, sec_cat_cols,
                C=secondary_C, l1_ratio=secondary_l1_ratio,
            )
            pipe.fit(X_sec_train.iloc[tr], y_train[tr])
        oof_sec[va] = pipe.predict_proba(X_sec_train.iloc[va])[:, 1]
        aucs_sec.append(roc_auc_score(y_train[va], oof_sec[va]))

    auc_sec_oof = np.mean(aucs_sec)
    auc_m1_only = roc_auc_score(y_train, oof_m1)
    print(f"  Secondary OOF AUC: {auc_sec_oof:.4f}")
    print(f"  (M1-only OOF AUC:  {auc_m1_only:.4f}, "
          f"Δ: {auc_sec_oof - auc_m1_only:+.4f})")
    print(f"  Secondary OOF prob mean: {oof_sec.mean():.3f}")

    # ---------- Threshold selection ----------
    fixed_thresh, oof_score = select_threshold_from_oof(
        y_train, oof_sec, metric=threshold_metric,
    )
    pos_rate = (oof_sec >= fixed_thresh).mean()
    print(f"\nThreshold ({threshold_metric}): {fixed_thresh:.3f}, "
          f"OOF pos rate: {pos_rate:.3f}")

    plot_confusion(
        y_train, (oof_sec >= fixed_thresh).astype(int),
        title=f"Secondary OOF CM (thr={fixed_thresh:.2f})",
        cmap='Oranges',
    )

    # ---------- Fit final secondary model on full training data ----------
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        secondary_model = build_secondary_pipeline(
            sec_num_cols, sec_cat_cols,
            C=secondary_C, l1_ratio=secondary_l1_ratio,
        )
        secondary_model.fit(X_sec_train, y_train)

    # Non-zero coefficients (ElasticNet sparse selection)
    names = get_secondary_feature_names(secondary_model)
    coefs = secondary_model.named_steps['model'].coef_[0]
    intercept = secondary_model.named_steps['model'].intercept_[0]
    if names and len(names) == len(coefs):
        coef_df = pd.DataFrame({
            'feature': names,
            'coef': coefs,
            'odds_ratio': np.exp(coefs),
        }).query('coef != 0').sort_values('odds_ratio', ascending=False)
        print(f"\nSecondary non-zero features: {len(coef_df)} / {len(coefs)}")
        print(coef_df.to_string(index=False))
        print(f"Intercept: {intercept:.4f}")

    # ---------- Test predictions ----------
    X_sec_test = test_df[clinical_cols].copy()
    X_sec_test['M1_LogOdds'] = logit(np.clip(test_prob_m1, 1e-5, 1 - 1e-5))
    final_probs = secondary_model.predict_proba(X_sec_test)[:, 1]
    final_preds = (final_probs >= fixed_thresh).astype(int)

    # Compare OOF vs test distributions for secondary
    print(f"\nSecondary distribution check:")
    print(f"  OOF sec:    mean={oof_sec.mean():.3f}, std={oof_sec.std():.3f}")
    print(f"  Test final: mean={final_probs.mean():.3f}, std={final_probs.std():.3f}")
    print(f"  drift:      {final_probs.mean() - oof_sec.mean():+.3f}")

    # Threshold-by-threshold positive rate comparison
    print("\nPos-rate at various thresholds (OOF vs test):")
    for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
        op = (oof_sec >= t).mean()
        tp = (final_probs >= t).mean()
        print(f"  thr={t}: OOF={op:.3f}, test={tp:.3f}")

    # Overlay histogram
    plt.figure(figsize=(10, 4))
    plt.hist(oof_sec, bins=30, alpha=0.5, label='OOF (train)', density=True)
    plt.hist(final_probs, bins=30, alpha=0.5, label='Test', density=True)
    plt.axvline(fixed_thresh, color='red', linestyle='--',
                label=f'thr={fixed_thresh:.2f}')
    plt.xlabel('Predicted probability')
    plt.ylabel('Density')
    plt.legend()
    plt.title('OOF vs Test probability distributions')
    plt.tight_layout()
    plt.show()

    # ---------- Test evaluation ----------
    print("\n>>> Test set evaluation <<<")
    acc = accuracy_score(y_test, final_preds)
    f1w = f1_score(y_test, final_preds, average='weighted')
    auc = roc_auc_score(y_test, final_probs)
    bal = balanced_accuracy_score(y_test, final_preds)
    prec = precision_score(y_test, final_preds, zero_division=0)
    rec = recall_score(y_test, final_preds, zero_division=0)
    brier = brier_score_loss(y_test, final_probs)
    ci_low, ci_high = bootstrap_auc(y_test, final_probs, n=1000)
    auc_m1_test = roc_auc_score(y_test, test_prob_m1)

    print(f"  Accuracy:       {acc:.4f}")
    print(f"  Balanced acc:   {bal:.4f}")
    print(f"  F1 weighted:    {f1w:.4f}")
    print(f"  Precision:      {prec:.4f}")
    print(f"  Recall:         {rec:.4f}")
    print(f"  AUC:            {auc:.4f}  [95% CI: {ci_low:.3f}, {ci_high:.3f}]")
    print(f"  Brier:          {brier:.4f}")
    print(f"  (M1-only test AUC: {auc_m1_test:.4f}, Δ: {auc - auc_m1_test:+.4f})")

    plot_confusion(y_test, final_preds,
                   title=f"Test CM (thr={fixed_thresh:.2f}) "
                         f"AUC={auc:.3f} F1={f1w:.3f}",
                   cmap='Blues')

    prob_true, prob_pred = calibration_curve(y_test, final_probs, n_bins=calibration_bins)
    plt.figure(figsize=(6, 5))
    plt.plot(prob_pred, prob_true, marker='o', label='Model')
    plt.plot([0, 1], [0, 1], '--', label='Perfect')
    plt.xlabel("Predicted probability")
    plt.ylabel("Observed probability")
    plt.title(f"Calibration (Brier={brier:.3f})")
    plt.legend()
    plt.tight_layout()
    plt.show()

    m1.plot_shap(title_prefix="M1 (PROs)")

    # Misclassification table
    test_out = test_df.copy()
    test_out['y_true'] = y_test
    test_out['y_prob'] = final_probs
    test_out['y_pred'] = final_preds
    test_out['M1_Prob'] = test_prob_m1
    test_out['M1_Prob_std'] = test_prob_m1_std
    test_out['misclassified'] = test_out['y_true'] != test_out['y_pred']
    mis = test_out[test_out['misclassified']]
    print(f"\nMisclassified test visits: {len(mis)} / {len(test_out)}")
    cols_show = [c for c in [patient_id_col, outcome_col,
                              'y_true', 'y_pred', 'M1_Prob', 'M1_Prob_std', 'y_prob']
                  if c in mis.columns]
    print(mis[cols_show].head(20).to_string(index=False))

    return {
        'm1': m1,
        'secondary_model': secondary_model,
        'threshold': fixed_thresh,
        'oof_m1': oof_m1,
        'oof_secondary': oof_sec,
        'test_prob_m1': test_prob_m1,
        'test_prob_m1_std': test_prob_m1_std,
        'oof_m1_std': oof_m1_std,
        'test_probs': final_probs,
        'test_preds': final_preds,
        'metrics': dict(
            acc=acc, bal_acc=bal, f1w=f1w, auc=auc,
            precision=prec, recall=rec, brier=brier,
            auc_ci=(ci_low, ci_high),
            m1_only_test_auc=auc_m1_test,
            m1_only_oof_auc=auc_m1_only,
            secondary_oof_auc=auc_sec_oof,
        ),
    }
