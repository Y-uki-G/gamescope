"""The AI parts. Every function takes the live market tables (from data.load_market) and returns pandas tables."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

REVIEW_MULTIPLIER = (20, 30, 60)  # rule of thumb: one review per 20-60 buyers


def top_tags(m, n=5):
    """Each game's n strongest tags (rare tags add noise)."""
    return m["tags"].sort_values("votes", ascending=False).groupby("game_id").head(n)


def games_view(m, players=None):
    g = m["games"].copy()
    g["reviews_total"] = g.positive.fillna(0) + g.negative.fillna(0)
    g["positive_%"] = (g.positive / g.reviews_total.replace(0, np.nan) * 100).round(1)
    if players is not None:
        g = g.merge(players, on="game_id", how="left")
    return g


# ---------- 1. Sales estimator ----------
FEATURES = ["log_reviews", "price", "age_years", "positive_share", "log_playtime", "log_peak_players"]


def _features(g):
    age = (pd.Timestamp.today() - pd.to_datetime(g.release_date, errors="coerce")).dt.days / 365
    return pd.DataFrame({
        "log_reviews": np.log1p(g.reviews_total), "price": g.price.fillna(0), "age_years": age.fillna(age.median()),
        "positive_share": (g.positive / g.reviews_total.replace(0, np.nan)).fillna(0.5),
        "log_playtime": np.log1p(g.avg_playtime_h.fillna(0)), "log_peak_players": np.log1p(g.peak_ccu.fillna(0)),
    }).fillna(0)


def sales_estimates(g):
    """Returns (estimates, report). Learns from SteamSpy owner ranges; falls back to the reviews rule."""
    out = g[["game_id", "name"]].copy()
    out["low"], out["mid"], out["high"] = (g.reviews_total * k for k in REVIEW_MULTIPLIER)
    out["method"] = "reviews x 20/30/60 rule"
    report = {"model": "rule only (need 30+ games with owner data to train)"}
    known = g.owners_high.fillna(0) > 0
    if known.sum() >= 30:
        X, y = _features(g), np.log1p((g.owners_low + g.owners_high) / 2)
        Xtr, Xte, ytr, yte = train_test_split(X[known], y[known], test_size=0.25, random_state=0)
        model = GradientBoostingRegressor(random_state=0, max_depth=3, n_estimators=200).fit(Xtr, ytr)
        pred, actual = np.expm1(model.predict(Xte)), np.expm1(yte)
        rule = np.expm1(Xte.log_reviews) * REVIEW_MULTIPLIER[1]
        ratio = pred / actual
        report = {
            "model": "Gradient boosting", "test_games": int(len(yte)),
            "model_error_%": round(float(np.median(np.abs(ratio - 1))) * 100, 1),
            "rule_error_%": round(float(np.median(np.abs(rule / actual - 1))) * 100, 1),
            "importance": dict(zip(FEATURES, model.feature_importances_.round(3))),
            "test": pd.DataFrame({"name": g.loc[yte.index, "name"], "actual": actual, "model": pred, "rule": rule}),
        }
        lo, hi = np.percentile(ratio, [10, 90])
        model.fit(X[known], y[known])
        mid = np.expm1(model.predict(X))
        out["mid"], out["low"], out["high"] = mid, mid / max(hi, 1e-9), mid / max(lo, 1e-9)
        out["method"] = "AI model trained on SteamSpy owner ranges"
    out[["low", "mid", "high"]] = out[["low", "mid", "high"]].round(-2)
    return out, report


# ---------- 2. Trends in any time window ----------
def _link(m, kind):
    if kind == "genre":
        return m["genres"].rename(columns={"genre": "item"})
    if kind == "tag":
        return top_tags(m)[["game_id", "tag"]].rename(columns={"tag": "item"})
    return m["games"][["game_id", "name"]].rename(columns={"name": "item"})


def _reviews_in(h, start, end):
    """Reviews per game in [start, end]; a week/month bucket counts only for its days inside the window."""
    a = h.date.clip(lower=start)
    b = (h.date + pd.to_timedelta(h.days, unit="D")).clip(upper=end + pd.Timedelta(days=1))
    share = ((b - a).dt.total_seconds() / 86400 / h.days).clip(0, 1)
    return (h.reviews * share).groupby(h.game_id).sum().round()


def window_activity(m, start, end, kind="game"):
    """New reviews in [start, end] vs the same length of time just before. Growth % = change."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    prev_end = start - pd.Timedelta(days=1)
    h = m["history"]
    now = _reviews_in(h, start, end).rename("reviews_now")
    before = _reviews_in(h, prev_end - (end - start), prev_end).rename("reviews_before")
    t = _link(m, kind).merge(now, on="game_id", how="left").merge(before, on="game_id", how="left").fillna(0)
    t = t.groupby("item").agg(games=("game_id", "nunique"), reviews_now=("reviews_now", "sum"),
                              reviews_before=("reviews_before", "sum")).reset_index()
    t["growth_%"] = ((t.reviews_now - t.reviews_before) / t.reviews_before.clip(lower=1) * 100).round(1)
    return t.sort_values("reviews_now", ascending=False).reset_index(drop=True)


def monthly(m, kind="genre"):
    h = m["history"].assign(month=lambda d: d.date.dt.to_period("M").dt.to_timestamp())
    return (h.merge(_link(m, kind), on="game_id").groupby(["month", "item"]).reviews.sum().reset_index())


def forecast(series, months=3, fit_on=12):
    """Linear trend in log space over the last `fit_on` full months -> (future values, growth % per month)."""
    s = series.sort_index().iloc[-fit_on - 1:-1]  # skip the current, unfinished month
    if len(s) < 4:
        return pd.Series(dtype=float), 0.0
    x = np.arange(len(s))
    slope, icpt = np.polyfit(x, np.log1p(s.values), 1)
    fx = np.arange(len(s), len(s) + months)
    future = pd.Series(np.expm1(icpt + slope * fx), index=pd.date_range(s.index[-1], periods=months + 1, freq="MS")[1:])
    return future, round((np.exp(slope) - 1) * 100, 1)


def opportunities(m, players):
    """Tags with growing interest, many players per game and few competing games."""
    mo = monthly(m, "tag")
    rows = []
    for tag, grp in mo.groupby("item"):
        _, growth = forecast(grp.set_index("month").reviews)
        rows.append({"tag": tag, "growth_%_per_month": growth})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    link = top_tags(m)[["game_id", "tag"]].merge(players, on="game_id", how="left")
    supply = link.groupby("tag").agg(games=("game_id", "nunique"), players_per_game=("players_now", "mean")).reset_index()
    t = t.merge(supply, on="tag")
    t = t[t.games >= 2]
    z = lambda c: (c - c.mean()) / (c.std() or 1)  # noqa: E731
    t["opportunity"] = (z(t["growth_%_per_month"]) + z(np.log1p(t.players_per_game.fillna(0))) - z(t.games)).round(2)
    return t.sort_values("opportunity", ascending=False).reset_index(drop=True)


# ---------- 3. Market map (clustering) ----------
def market_map(m, k=6):
    """Places games on a 2D map by their tags and groups them into k clusters named by their top tags."""
    t = top_tags(m, 10)
    pivot = t.pivot_table(index="game_id", columns="tag", values="votes", fill_value=0)
    if len(pivot) < k + 2:
        return pd.DataFrame()
    X = pivot.div(pivot.sum(axis=1), axis=0).values
    xy = TruncatedSVD(2, random_state=0).fit_transform(X)
    labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
    names = {c: " / ".join(pivot[labels == c].sum().nlargest(3).index) for c in range(k)}
    out = pd.DataFrame({"game_id": pivot.index, "x": xy[:, 0], "y": xy[:, 1], "cluster": [names[c] for c in labels]})
    return out.merge(m["games"][["game_id", "name"]], on="game_id")


# ---------- 4. Hidden gems and review alerts ----------
def hidden_gems(g, n=10):
    """Loved by players (90%+ positive, enough reviews) but small compared with the rest."""
    c = g[(g["positive_%"] >= 90) & (g.reviews_total >= 200)]
    return c[c.reviews_total <= g.reviews_total.median()].nlargest(n, "positive_%")


def review_alerts(m, days=30, min_reviews=30):
    """Games whose negative share in the last `days` is far above their own history (possible review bomb)."""
    h = m["history"]
    cut = h.date.max() - pd.Timedelta(days=days)
    recent = h[h.date > cut].groupby("game_id")[["up", "down"]].sum()
    past = h[h.date <= cut].groupby("game_id")[["up", "down"]].sum()
    r = recent.join(past, lsuffix="_now", rsuffix="_before").dropna()
    r = r[(r.up_now + r.down_now) >= min_reviews]
    r["neg_now_%"] = (r.down_now / (r.up_now + r.down_now) * 100).round(1)
    r["neg_before_%"] = (r.down_before / (r.up_before + r.down_before).clip(lower=1) * 100).round(1)
    r["jump"] = r["neg_now_%"] - r["neg_before_%"]
    r = r[r.jump >= 15].reset_index().merge(m["games"][["game_id", "name"]], on="game_id")
    return r.sort_values("jump", ascending=False)[["name", "neg_before_%", "neg_now_%", "jump"]]


# ---------- 5. Tag classifier ----------
def tag_classifier(m, n_tags=3, min_count=5):
    """Learns tags from store descriptions; scored against always guessing the most common tags."""
    games = m["games"][m["games"].description.str.len() > 0]
    top = top_tags(m, n_tags)
    common = top.tag.value_counts()
    labels = top[top.tag.isin(common[common >= min_count].index)].groupby("game_id").tag.apply(list)
    train = games[games.game_id.isin(labels.index)]
    if len(train) < 20:
        return {"model": "not enough tagged games (need 20+)"}
    Y = MultiLabelBinarizer().fit_transform(labels.loc[train.game_id])
    X = TfidfVectorizer(stop_words="english", min_df=2).fit_transform(train.description)
    Xtr, Xte, Ytr, Yte = train_test_split(X, Y, test_size=0.25, random_state=0)
    clf = OneVsRestClassifier(LogisticRegression(max_iter=1000, class_weight="balanced")).fit(Xtr, Ytr)
    freq = Ytr.mean(axis=0)
    base = np.tile((freq >= np.sort(freq)[-n_tags]).astype(int), (Yte.shape[0], 1))
    return {"model": "TF-IDF + logistic regression", "tags_learned": Y.shape[1], "test_games": Yte.shape[0],
            "model_f1": round(f1_score(Yte, clf.predict(Xte), average="micro", zero_division=0), 3),
            "baseline_f1": round(f1_score(Yte, base, average="micro", zero_division=0), 3)}


# ---------- 6. Similar games ----------
def similar_games(m, game_id, k=6):
    g = m["games"][["game_id", "name", "description", "header_image"]]
    tags = m["tags"].groupby("game_id").tag.apply(lambda t: " ".join(t.str.replace(" ", "_")))
    g = g.merge(tags.rename("tags"), on="game_id", how="left")
    if game_id not in set(g.game_id) or len(g) < 2:
        return pd.DataFrame()
    text = (g.tags.fillna("") + " " + g.tags.fillna("") + " " + g.description.fillna("")).str.strip().replace("", "empty")
    X = TfidfVectorizer(stop_words="english").fit_transform(text)  # tags twice: they matter more than wording
    i = g.index[g.game_id == game_id][0]
    g = g.assign(similarity=cosine_similarity(X[i], X).ravel().round(3))
    return g.drop(index=i).nlargest(k, "similarity")


# ---------- 7. Marketing strategy types ----------
STRATEGY_NAMES = {"lead_days": "Long build-up", "pre_events": "Busy pre-launch", "post_per_month": "Live-service rhythm"}


def marketing_types(m, k=4):
    e = m["events"].merge(m["games"][["game_id", "name", "release_date"]], on="game_id").dropna(subset=["release_date"])
    if e.empty:
        return pd.DataFrame()
    e["date"], e["release_date"] = pd.to_datetime(e.date), pd.to_datetime(e.release_date)
    today = pd.Timestamp.today()
    f = e.groupby(["game_id", "name"]).apply(lambda x: pd.Series({
        "lead_days": max((x.release_date.iloc[0] - x.date.min()).days, 0),
        "pre_events": int((x.date < x.release_date).sum()),
        "post_per_month": round((x.date >= x.release_date).sum() / max((today - x.release_date.iloc[0]).days / 30, 1), 2),
        "has_demo": bool((x.type == "demo").any()), "has_festival": bool((x.type == "festival").any()),
    }), include_groups=False).reset_index()
    if len(f) < k:
        return f.assign(strategy="(need more games)")
    cols = list(STRATEGY_NAMES)
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(StandardScaler().fit_transform(f[cols]))
    names = {c: (STRATEGY_NAMES[cols[int(np.argmax(cen))]] if cen.max() > 0.3 else "Quiet / surprise launch")
             for c, cen in enumerate(km.cluster_centers_)}
    return f.assign(strategy=[names[c] for c in km.labels_])


# ---------- 8. Music analyser ----------
def music_features(path):
    """Tempo, energy, brightness and a mood label for one audio file. Needs: pip install librosa"""
    import librosa  # optional, heavy dependency
    y, sr = librosa.load(path, duration=60)
    tempo = float(np.atleast_1d(librosa.beat.beat_track(y=y, sr=sr)[0])[0])
    energy = float(librosa.feature.rms(y=y).mean())
    bright = float(librosa.feature.spectral_centroid(y=y, sr=sr).mean())
    return {"tempo_bpm": round(tempo), "energy": round(energy, 4), "brightness_hz": round(bright),
            "mood": music_mood(tempo, energy, bright)}


def music_mood(tempo, energy, bright):
    # shortcut: hand-set thresholds, replace with a trained model once you label 50+ tracks
    if tempo >= 120 and energy >= 0.1:
        return "energetic"
    if energy >= 0.1 and bright < 2000:
        return "epic / heavy"
    if tempo < 90 and energy < 0.05:
        return "calm"
    if bright < 1500:
        return "dark / tense"
    return "playful / light"
