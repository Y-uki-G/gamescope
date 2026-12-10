"""Builds the market tables live from the sources. Nothing is saved to disk; the app caches results in memory."""
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pandas as pd

import sources

EVENT_WORDS = [  # first match wins
    ("festival", ("next fest", "festival", "showcase")), ("demo", ("demo",)),
    ("trailer", ("trailer",)), ("launch", ("out now", "launch", "release", "available now")),
    ("early access", ("early access",)), ("sale", ("sale", "% off", "discount")),
    ("update", ("update", "patch", "hotfix", "season", "dlc")),
]
_spy_lock = threading.Lock()  # SteamSpy allows about 1 request per second, so never call it in parallel


def event_type(title):
    t = (title or "").lower()
    return next((kind for kind, words in EVENT_WORDS if any(w in t for w in words)), "news")


def day(ts):
    return datetime.fromtimestamp(int(ts), timezone.utc).strftime("%Y-%m-%d")


def game_bundle(appid, spy_row):
    d = sources.store_details(appid) or {}
    with _spy_lock:
        spy = sources.steamspy_app(appid)
    spy_row = {**spy, **(spy_row or {})}
    rel = pd.to_datetime((d.get("release_date") or {}).get("date"), errors="coerce")
    low, high = sources.parse_owners(spy_row.get("owners"))
    game = {
        "game_id": appid, "name": d.get("name") or spy_row.get("name"),
        "developer": ", ".join(d.get("developers") or []) or spy_row.get("developer"),
        "publisher": ", ".join(d.get("publishers") or []) or spy_row.get("publisher"),
        "price": ((d.get("price_overview") or {}).get("final") or 0) / 100, "is_free": bool(d.get("is_free")),
        "release_date": None if pd.isna(rel) else rel.strftime("%Y-%m-%d"),
        "description": d.get("short_description") or "", "header_image": d.get("header_image"),
        "owners_low": low, "owners_high": high, "positive": spy_row.get("positive"), "negative": spy_row.get("negative"),
        "avg_playtime_h": round((spy_row.get("average_forever") or 0) / 60, 1), "peak_ccu": spy_row.get("ccu"),
    }
    genres = [{"game_id": appid, "genre": g["description"]} for g in d.get("genres") or []]
    tags = spy.get("tags") if isinstance(spy.get("tags"), dict) else {}
    tags = [{"game_id": appid, "tag": t, "votes": v} for t, v in tags.items()]

    rollups, recent, bucket = sources.review_history(appid)
    hist = [{"game_id": appid, "date": day(p["date"]), "up": p.get("recommendations_up", 0),
             "down": p.get("recommendations_down", 0), "bucket": b}
            for b, pts in ((bucket or "month", rollups), ("day", recent)) for p in pts]
    events = [{"game_id": appid, "date": day(n["date"]), "type": event_type(n["title"]), "title": n["title"], "url": n["url"]}
              for n in sources.news(appid)]
    engine = sources.pcgw_engine(appid)
    return game, genres, tags, hist, events, [{"game_id": appid, "engine": engine}] if engine else []


def load_market(limit=60, extra_ids=(), progress=None):
    """Top games by peak players (plus any extra app ids), with everything the app shows."""
    spy = sources.steamspy_top()
    ids = sorted(spy, key=lambda k: spy[k].get("ccu") or 0, reverse=True)[:limit]
    ids += [i for i in extra_ids if i not in ids]
    parts = [[] for _ in range(6)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(game_bundle, i, spy.get(i)) for i in ids]
        for n, f in enumerate(futures, 1):
            try:
                game, *rest = f.result()
                parts[0].append(game)
                for part, rows in zip(parts[1:], rest):
                    part += rows
            except Exception as e:  # one broken game must not break the whole page
                print(f"  ! game failed: {e}")
            if progress:
                progress(n / len(ids))
    cols = [["game_id"], ["game_id", "genre"], ["game_id", "tag", "votes"], ["game_id", "date", "up", "down", "bucket"],
            ["game_id", "date", "type", "title", "url"], ["game_id", "engine"]]
    names = ["games", "genres", "tags", "history", "events", "tech"]
    m = {n: pd.DataFrame(p, columns=None if p else c) for n, p, c in zip(names, parts, cols)}
    m["history"] = clean_history(m["history"])
    m["loaded_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return m


def clean_history(h):
    """Steam sends week/month rollups plus daily points for the last ~30 days, which overlap.
    A rollup that runs into the daily part keeps only its share of days before it (assumes an even spread)."""
    h = h.copy()
    h["date"] = pd.to_datetime(h.date)
    daily_start = h[h.bucket == "day"].groupby("game_id").date.min().rename("daily_start")
    h = h.merge(daily_start, on="game_id", how="left")
    length = h.bucket.map({"day": 1, "week": 7}).fillna(30.4)  # average month length
    share = ((h.daily_start - h.date).dt.days / length).clip(0, 1).where(h.bucket != "day", 1).fillna(1)
    h["up"], h["down"] = (h.up * share).round(), (h.down * share).round()
    h["days"] = length * share  # how many days this row covers, starting at `date`
    h = h[share > 0].drop(columns=["daily_start", "bucket"])
    h["reviews"] = h.up + h.down
    return h.sort_values(["game_id", "date"]).reset_index(drop=True)


def live_players(ids):
    with ThreadPoolExecutor(max_workers=16) as pool:
        counts = list(pool.map(sources.players_now, ids))
    return pd.DataFrame({"game_id": list(ids), "players_now": counts})
