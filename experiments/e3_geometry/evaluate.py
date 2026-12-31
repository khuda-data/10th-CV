"""E3 round 2. Run landmarks.py first. Prints summaries only; nothing personal is saved.

python experiments/e3_geometry/evaluate.py check CACHE_DIR LONDON_RATINGS_CSV   (never opens the votes)
python experiments/e3_geometry/evaluate.py votes CACHE_DIR VOTES_CSV            (the three tests fixed in README.md)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core.geometry import CHIN, FOREHEAD, REGION_IDS, extract_geom_features, region_patch_masks  # noqa: E402
from core import geometry as g  # noqa: E402

EXPR = ("neutral", "smiling")
LAM = 17.0  # shortcut: prior SD .17 per feature, i.e. 10 features together reach the ~60% ceiling; tune only on new data
PAIRS = np.array([g.EYE_OUT, g.EYE_IN, g.EYE_TOP, g.EYE_BOT, g.BROW, g.MOUTH_CORNER, g.JAW, g.SIDE_OVAL])


def residual(X, ypr):
    """Remove what |yaw| and pitch explain, then scale. Uses no ratings or votes."""
    a, b = np.abs(ypr[:, 0]), ypr[:, 1]
    C = np.c_[np.ones(len(X)), a, a ** 2, b]
    X = X - C @ np.linalg.lstsq(C, X, rcond=None)[0]
    return X / X.std(0)


def pose_free(p):
    """Turn the 3D points to the front using the face's own symmetry, then left minus right features."""
    out = (p[PAIRS[:, 1]] - p[PAIRS[:, 0]]).astype(float)
    out = (out / np.linalg.norm(out, axis=1, keepdims=True)).mean(0)
    out /= np.linalg.norm(out)
    down = (p[CHIN] - p[FOREHEAD]).astype(float)
    down -= down @ out * out
    q = np.c_[p @ out, p @ (down / np.linalg.norm(down))]
    left, right = (extract_geom_features(q, y) for y in (-90, 90))
    return [left[k] - right[k] for k in ("eye_open_near", "brow_gap_near", "mouth_drop_near", "cheek_width_near", "jaw_angle_near",
                                         "nose_shift", "mouth_shift")]


def load(cache, kind):
    z = np.load(Path(cache) / f"{kind}.npz")
    return z, np.array([list(extract_geom_features(p, y).values()) for p, y in zip(z["p"], z["ypr"][:, 0])])


def rating_model(cache):
    """Ridge from geometry to beauty ratings of other people (SCUT-FBP5500 + MEBeauty). Never sees London."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold, cross_val_predict
    parts = {}
    for kind in ("scut", "mebeauty"):
        z, X = load(cache, kind)
        parts[kind] = residual(X, z["ypr"]), (z["score"] - z["score"].mean()) / z["score"].std()
    X, y = (np.concatenate(v) for v in zip(*parts.values()))
    m = RidgeCV(np.logspace(-1, 4, 11))
    r = {k: round(float(np.corrcoef(cross_val_predict(m, *v, cv=KFold(5, shuffle=True, random_state=0)), v[1])[0, 1]), 2) for k, v in parts.items()}
    return m.fit(X, y), r


def side_tables(cache):
    """Three tables indexed [expression][person] of left minus right values, centred, without using votes."""
    z, X = load(cache, "london")
    t = pd.DataFrame([i.split("|") for i in z["id"]], columns=["person", "expr", "view"])
    turned = (t["view"] != "front").values
    assert (np.sign(z["ypr"][turned, 0]) == np.where(t["view"][turned] == "left", -1, 1)).all()
    people = sorted(t.person.unique())
    at = t.reset_index().pivot(index="person", columns=["expr", "view"], values="index").loc[people]
    R = np.full_like(X, np.nan)
    R[turned] = residual(X[turned], z["ypr"][turned])
    model, r = rating_model(cache)
    diff = np.stack([R[at[e, "left"]] - R[at[e, "right"]] for e in EXPR])
    A = np.array([pose_free(p) for p in z["p"]])
    A = np.stack([[A[at[e, v]] - A[at[e, v]].mean(0) for v in ("left", "front", "right")] for e in EXPR])  # expr, view, person, feature
    scale = lambda D: (D - D.mean(1, keepdims=True)) / D.std(1, keepdims=True)  # noqa: E731
    tables = {"T1 rating model": scale(diff @ model.coef_)[..., None], "T2 ten features": scale(diff), "T3 pose-free asymmetry": scale(np.stack([A.mean((0, 1))] * 2))}
    return people, tables, dict(z=z, X=X, t=t, at=at, model=model, r=r, diff=diff, A=A)


def fit(Z, L, R):
    """Ridge logistic with a free intercept (the overall side preference), by Newton steps."""
    Z = np.c_[np.ones(len(Z)), Z]
    w, P = np.zeros(Z.shape[1]), np.diag([0.0] + [2 * LAM] * (Z.shape[1] - 1))
    for _ in range(6):
        q = 1 / (1 + np.exp(-Z @ w))
        w = w - np.linalg.solve((Z * ((L + R) * q * (1 - q))[:, None]).T @ Z + P, Z.T @ ((L + R) * q - L) + P @ w)
    return w[1:]


def margin(Z, person, L, R, fold):
    """Geometry part of the prediction for people not used in the fit. One frozen column needs no fit."""
    if Z.shape[1] == 1:
        return Z[:, 0]
    m = np.zeros(len(Z))
    for k in range(5):
        b = fold[person] == k
        m[b] = Z[b] @ fit(Z[~b], L[~b], R[~b])
    return m


def p_value(T, expr, person, L, R, n=1000, seed=0):
    """Give each person someone else's geometry; votes, and so any overall side preference, stay as they are. One-sided."""
    rng = np.random.default_rng(seed)
    P = T.shape[1]
    fold = rng.permutation(P) % 5
    stat = lambda o: margin(T[expr, o[person]], person, L, R, fold) @ (L - R)  # noqa: E731
    real = stat(np.arange(P))
    return (1 + sum(stat(rng.permutation(P)) >= real for _ in range(n))) / (n + 1)


def check(cache, ratings):
    people, tables, d = side_tables(cache)
    names, z, t, at = list(extract_geom_features(d["z"]["p"][0], 0.0)), d["z"], d["t"], d["at"]
    print("ratings of new people from geometry, correlation:", d["r"])
    print("weights:", dict(zip(names, d["model"].coef_.round(2).tolist())))
    raw = pd.read_csv(ratings)
    raw = raw[[c for c in raw if c[:1] == "X" and c[1:].isdigit()]].mean()
    raw.index = raw.index.str[1:].str.zfill(3)
    f = at["neutral", "front"].values
    s = residual(d["X"][f], z["ypr"][f]) @ d["model"].coef_
    print(f"same model on London front photos, 102 people: r = {np.corrcoef(s, raw[people])[0, 1]:+.2f}")
    print("left-right gap, neutral vs smiling:", dict(zip(names, [round(float(np.corrcoef(*d['diff'][..., k])[0, 1]), 2) for k in range(len(names))])))
    A = d["A"].mean(0)
    r = lambda a, b: [round(float(np.corrcoef(a[:, k], b[:, k])[0, 1]), 2) for k in range(a.shape[1])]  # noqa: E731
    print("pose-free asymmetry of one person: left vs right photo", r(A[0], A[2]), "| their mean vs front photo", r((A[0] + A[2]) / 2, A[1]),
          "| neutral vs smiling, all views", r(*d["A"].mean(1)))
    M = np.stack([region_patch_masks((p[:, :2] - q[:2]) * 224 / q[2]) for p, q in zip(z["p"], z["square"])])
    kept = (M >= .5).sum((2, 3))
    print("masks, 612 photos:", {r: f"min {kept[:, i].min()} median {np.median(kept[:, i]):.0f}" for i, r in enumerate(REGION_IDS)})
    # power: plant a preference inside T2 and count how often the test finds it
    rng = np.random.default_rng(1)
    T, P = tables["T2 ten features"], len(people)
    expr, person = np.repeat([0, 1], P), np.tile(np.arange(P), 2)
    n = np.where(rng.random(2 * P) < .25, 14, 5)  # non-tie votes per pair, like the real design
    for amp in (0, .15, .3, .45):
        found, best = [], []
        for i in range(40):
            u = T[expr, person] @ rng.normal(size=T.shape[2])
            u = amp * u / u.std()
            L = rng.binomial(n, 1 / (1 + np.exp(-u)))
            found.append(p_value(T, expr, person, L, n - L, 60, i) < .05)
            best.append(np.where(u > 0, L, n - L).sum() / n.sum())
        print(f"planted signal, knowing the answer gives {np.mean(best) if amp else .5:.1%}: T2 finds it in {np.mean(found):.0%} of 40 runs")


def votes(cache, path):
    people, tables, _ = side_tables(cache)
    v = pd.read_csv(path, dtype={"person_id": str}, encoding="utf-8-sig")
    v = v[v.choice_canonical.isin(["left_cheek", "right_cheek"])]
    raters = sorted(v.rater_uid.unique())
    P, K = len(people), len(raters)
    H = np.zeros((2, P, K, 2))  # expression, person, rater, (left, right)
    np.add.at(H, (v.expression.map(EXPR.index), v.person_id.str.zfill(3).map(people.index), v.rater_uid.map(raters.index),
                  (v.choice_canonical == "right_cheek").astype(int)), 1)
    expr, person = np.nonzero(H.sum((2, 3)))
    votes_ = H[expr, person]
    L, R = votes_.sum(1).T
    rng = np.random.default_rng(0)
    wp, wr = rng.multinomial(P, np.ones(P) / P, 4000), rng.multinomial(K, np.ones(K) / K, 4000)

    def agree(m):  # people and raters are both drawn again
        hit, all_ = np.zeros((P, K)), np.zeros((P, K))
        np.add.at(hit, person, np.where((m > 0)[:, None], votes_[..., 0], votes_[..., 1]))
        np.add.at(all_, person, votes_.sum(2))
        b = ((wp @ hit) * wr).sum(1) / ((wp @ all_) * wr).sum(1)
        return hit.sum() / all_.sum(), *np.percentile(b, [2.5, 97.5])

    print(f"pairs {len(L)}, people {P}, raters {K}, votes {int((L + R).sum())}")
    print("always left cheek: {:.1%} [{:.1%}, {:.1%}]".format(*agree(np.ones(len(L)))))
    out = {}
    for name, T in tables.items():
        folds = [np.random.default_rng(s).permutation(P) % 5 for s in range(1 if T.shape[2] == 1 else 20)]
        a = np.mean([agree(margin(T[expr, person], person, L, R, f)) for f in folds], 0)
        out[name] = p_value(T, expr, person, L, R), a
    order = sorted(out, key=lambda k: out[k][0])
    worst = 0
    for i, k in enumerate(order):
        p, (a, lo, hi) = out[k]
        worst = max(worst, min(1, p * (3 - i)))
        print(f"{k}: agreement {a:.1%} [{lo:.1%}, {hi:.1%}], p {p:.3f}, Holm p {worst:.3f} -> {'supported' if worst < .05 and lo > .5 else 'not supported'}")
    T = tables["T2 ten features"][expr, person]  # round 1 single-feature result, redone with the corrected null
    rng = np.random.default_rng(0)
    null = np.array([tables["T2 ten features"][expr, rng.permutation(P)[person]].T @ (L - R) for _ in range(4000)])
    zed = (T.T @ (L - R) - null.mean(0)) / null.std(0)
    top = np.abs((null - null.mean(0)) / null.std(0)).max(1)
    print("single features, p corrected for 10:", {k: round(float((1 + (top >= abs(q)).sum()) / 4001), 2) for k, q in
                                                  zip(extract_geom_features(np.random.default_rng(0).random((478, 2)), 0.0), zed)})


if __name__ == "__main__":
    {"check": check, "votes": votes}[sys.argv[1]](*sys.argv[2:])
