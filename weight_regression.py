"""Training-fold preprocessing, group weighting and prediction heads."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import HuberRegressor, Ridge

from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVR
from catboost import CatBoostRegressor
def equal_goose_weights(gids):
    ug, cnt = np.unique(gids, return_counts=True)
    m = dict(zip(ug, cnt))
    w = np.array([1.0 / m[g] for g in gids], dtype=np.float64)
    return w * (len(w) / w.sum())

def fit_predict_tabular(X_tr, y_tr, gids_tr, X_te, seed=42):
    """Fit Log-Linear (Huber+Ridge) and Tabular Ensemble strictly on X_tr, predict on X_te."""
    sw = equal_goose_weights(gids_tr)
    log_y = np.log(y_tr)

    Xtr = X_tr.astype(np.float64).copy()
    Xte = X_te.astype(np.float64).copy()
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    for arr in (Xtr, Xte):
        bad = ~np.isfinite(arr)
        if bad.any():
            arr[bad] = np.take(med, np.where(bad)[1])

    sc = RobustScaler()
    Xtr_s = np.clip(sc.fit_transform(Xtr), -6.0, 6.0)
    Xte_s = np.clip(sc.transform(Xte), -6.0, 6.0)

    m_hub = HuberRegressor(alpha=35.0, epsilon=1.35, max_iter=1500)
    m_hub.fit(Xtr_s, log_y, sample_weight=sw)
    p_hub = np.exp(m_hub.predict(Xte_s))

    m_rid = Ridge(alpha=60.0)
    m_rid.fit(Xtr_s, log_y, sample_weight=sw)
    p_rid = np.exp(m_rid.predict(Xte_s))

    m_svr = SVR(C=1.5, epsilon=0.025, gamma="scale")
    m_svr.fit(Xtr_s, log_y, sample_weight=sw)
    p_svr = np.exp(m_svr.predict(Xte_s))

    m_cb = CatBoostRegressor(
        iterations=500, depth=4, learning_rate=0.035, l2_leaf_reg=6.0,
        loss_function="MAE", random_seed=seed, verbose=0, allow_writing_files=False, thread_count=4
    )
    m_cb.fit(Xtr, log_y, sample_weight=sw)
    p_cb = np.exp(m_cb.predict(Xte))

    m_et = ExtraTreesRegressor(
        n_estimators=300, max_depth=10, min_samples_leaf=3, random_state=seed, n_jobs=4
    )
    m_et.fit(Xtr, log_y, sample_weight=sw)
    p_et = np.exp(m_et.predict(Xte))

    p_lin = 0.55 * p_hub + 0.45 * p_rid
    p_ens = 0.25 * p_hub + 0.20 * p_rid + 0.25 * p_svr + 0.20 * p_cb + 0.10 * p_et
    return p_lin, p_ens


def fit_predict_multimodal(X3d_tr, y_tr, gids_tr, X3d_te, dino_tr, dino_te, rn_tr, rn_te, col_tr, col_te, seed=42):
    """
    Two-stage density-residual multimodal fusion (fit strictly inside training fold!):
      Stage 1: 3D Biophysics predicts base weight W_3d (both Log-Linear and Ensemble).
      Stage 2: Frozen DINOv2-Giant + ResNet50 + plumage color stats predict the biological density residual
               log(W / W_3d) via PCA + Ridge/Huber (strictly regularized to prevent overfitting!).
    """
    sw = equal_goose_weights(gids_tr)
    # Out-of-fold or clean Ridge base 3D inside train to avoid in-sample residual overfitting
    Xtr = X3d_tr.astype(np.float64).copy()
    Xte = X3d_te.astype(np.float64).copy()
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    for arr in (Xtr, Xte):
        bad = ~np.isfinite(arr)
        if bad.any():
            arr[bad] = np.take(med, np.where(bad)[1])

    # Fit RGB PCA strictly inside training fold!
    rgb_tr_parts, rgb_te_parts = [], []
    if dino_tr is not None:
        sc_d = StandardScaler()
        d_tr_s = sc_d.fit_transform(dino_tr)
        d_te_s = sc_d.transform(dino_te)
        pca_d = PCA(n_components=min(16, d_tr_s.shape[0] - 2), random_state=seed)
        rgb_tr_parts.append(pca_d.fit_transform(d_tr_s))
        rgb_te_parts.append(pca_d.transform(d_te_s))
    sc_r = StandardScaler()
    r_tr_s = sc_r.fit_transform(rn_tr)
    r_te_s = sc_r.transform(rn_te)
    pca_r = PCA(n_components=min(10, r_tr_s.shape[0] - 2), random_state=seed)
    rgb_tr_parts.append(pca_r.fit_transform(r_tr_s))
    rgb_te_parts.append(pca_r.transform(r_te_s))
    rgb_tr_parts.append(col_tr)
    rgb_te_parts.append(col_te)

    Z_rgb_tr = np.hstack(rgb_tr_parts)
    Z_rgb_te = np.hstack(rgb_te_parts)

    # Joint 3D + Compact RGB (Linear & Ensemble)
    Xjoint_tr = np.hstack([Xtr, Z_rgb_tr])
    Xjoint_te = np.hstack([Xte, Z_rgb_te])
    p_lin_joint, p_ens_joint = fit_predict_tabular(Xjoint_tr, y_tr, gids_tr, Xjoint_te, seed=seed)

    # Also explicit Density-Residual Ridge on DINOv2-Giant (pure high-dim L2 shrinkage without PCA truncation!)
    p_3d_lin, p_3d_ens = fit_predict_tabular(Xtr, y_tr, gids_tr, Xte, seed=seed)
    sc3 = RobustScaler()
    Xtr_s = np.clip(sc3.fit_transform(Xtr), -6.0, 6.0)
    m_base = Ridge(alpha=80.0).fit(Xtr_s, np.log(y_tr), sample_weight=sw)
    log_resid_tr = np.log(y_tr) - m_base.predict(Xtr_s)

    if dino_tr is not None:
        V_tr = np.hstack([StandardScaler().fit_transform(dino_tr), StandardScaler().fit_transform(col_tr)])
        # Fit scalers properly
        sd1 = StandardScaler().fit(dino_tr)
        sd2 = StandardScaler().fit(col_tr)
        V_tr = np.hstack([sd1.transform(dino_tr), sd2.transform(col_tr)])
        V_te = np.hstack([sd1.transform(dino_te), sd2.transform(col_te)])
        m_res = Ridge(alpha=2500.0).fit(V_tr, log_resid_tr, sample_weight=sw)
        res_pred = np.clip(m_res.predict(V_te), -0.35, 0.35)
        p_lin_res = p_3d_lin * np.exp(0.65 * res_pred)
        p_ens_res = p_3d_ens * np.exp(0.65 * res_pred)
        p_lin_final = 0.50 * p_lin_joint + 0.50 * p_lin_res
        p_ens_final = 0.50 * p_ens_joint + 0.50 * p_ens_res
    else:
        p_lin_final = p_lin_joint
        p_ens_final = p_ens_joint

    return p_lin_final, p_ens_final
def fit_predict_1d_2d(X_tr, y_tr, g_tr, X_te):
    sw = equal_goose_weights(g_tr)
    sc = StandardScaler()
    m = HuberRegressor(alpha=1.0, epsilon=1.35, max_iter=1500)
    m.fit(sc.fit_transform(X_tr), np.log(y_tr), sample_weight=sw)
    return np.exp(m.predict(sc.transform(X_te)))

def fit_predict_rgb_only(y_tr, g_tr, dino_tr, dino_te, rn_tr, rn_te, col_tr, col_te, seed=42):
    from sklearn.decomposition import PCA
    parts_tr, parts_te = [], []
    sc_d = StandardScaler(); d_tr = sc_d.fit_transform(dino_tr); d_te = sc_d.transform(dino_te)
    pca_d = PCA(n_components=min(16, d_tr.shape[0] - 2), random_state=seed)
    parts_tr.append(pca_d.fit_transform(d_tr)); parts_te.append(pca_d.transform(d_te))
    sc_r = StandardScaler(); r_tr = sc_r.fit_transform(rn_tr); r_te = sc_r.transform(rn_te)
    pca_r = PCA(n_components=min(10, r_tr.shape[0] - 2), random_state=seed)
    parts_tr.append(pca_r.fit_transform(r_tr)); parts_te.append(pca_r.transform(r_te))
    parts_tr.append(col_tr); parts_te.append(col_te)
    _, p_ens = fit_predict_tabular(np.hstack(parts_tr), y_tr, g_tr, np.hstack(parts_te), seed=seed)
    return p_ens


def aggregate_passes(predictions_kg, fill_fractions):
    """Return one bird's median prediction and label-free quality decision."""
    p = np.asarray(predictions_kg, dtype=float)
    f = np.asarray(fill_fractions, dtype=float)
    if p.ndim != 1 or not len(p) or p.shape != f.shape:
        raise ValueError("Supply one fill fraction per prediction")
    if not np.isfinite(p).all() or not np.isfinite(f).all() or np.any((f < 0) | (f > 1)):
        raise ValueError("Invalid prediction or fill fraction")
    return float(np.median(p)), bool(len(p) >= 2 and f.mean() < 0.35)
