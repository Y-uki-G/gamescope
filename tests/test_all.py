"""Runs everything on a fake Steam (no internet). Run: python -m pytest tests"""
import os
import random
import sys
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, ROOT)

import ai  # noqa: E402
import data  # noqa: E402
import sources  # noqa: E402

GENRES = {"Action": ["Shooter", "Fast", "Pixel Graphics"], "RPG": ["Fantasy", "Story Rich", "Turn-Based"],
          "Simulation": ["Farming", "Cozy", "Relaxing"], "Strategy": ["Turn-Based", "Tactics", "4X"]}
WORDS = {"Action": "shoot fast guns enemies arena combat", "RPG": "quest dragon magic story party fantasy",
         "Simulation": "farm crops cozy village relax animals", "Strategy": "empire tactics turns build armies map"}
rnd = random.Random(1)


def ts(d):
    return int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())


def genre_of(appid):
    return list(GENRES)[appid % 4]


def fake_history(appid):
    today = date.today()
    months = [date(today.year, today.month, 1)]
    for _ in range(23):
        months.insert(0, (months[0] - timedelta(days=1)).replace(day=1))
    grow = 1.15 if genre_of(appid) == "Simulation" else 0.97
    rollups = [{"date": ts(mo), "recommendations_up": int(100 * grow ** i), "recommendations_down": 10} for i, mo in enumerate(months)]
    recent = [{"date": ts(today - timedelta(days=d)), "recommendations_up": 5, "recommendations_down": 30 if appid == 3 else 1}
              for d in range(30)]
    return rollups, recent, "month"


@pytest.fixture(autouse=True)
def fake_steam(monkeypatch):
    spy = {i: {"name": f"Game {i}", "ccu": rnd.randint(100, 90000), "owners": f"{(o := rnd.randint(1, 50) * 20000):,} .. {o * 2:,}",
               "positive": (p := rnd.randint(300, 50000)), "negative": p // rnd.randint(3, 30), "average_forever": rnd.randint(60, 6000)}
           for i in range(1, 81)}
    monkeypatch.setattr(sources, "steamspy_top", lambda: spy)
    monkeypatch.setattr(sources, "steamspy_app", lambda a: {"tags": {t: 100 - i for i, t in enumerate(GENRES[genre_of(a)])}})
    monkeypatch.setattr(sources, "store_details", lambda a: {
        "name": f"Game {a}", "release_date": {"date": str(date.today() - timedelta(days=100 + a * 7))},
        "genres": [{"description": genre_of(a)}], "price_overview": {"final": 1999}, "developers": [f"Studio {a % 7}"],
        "short_description": " ".join(rnd.sample(WORDS[genre_of(a)].split(), 4)), "header_image": "https://example.com/x.jpg"})
    monkeypatch.setattr(sources, "review_history", fake_history)
    monkeypatch.setattr(sources, "players_now", lambda a: a * 100)
    monkeypatch.setattr(sources, "news", lambda a: [{"date": ts(date.today() - timedelta(days=100 + a * 7 + rnd.randint(-200, 200))),
                                                     "title": rnd.choice(["Demo out", "Patch 1.1", "Trailer"]), "url": f"u{a}-{k}"}
                                                    for k in range(rnd.randint(1, 8))])
    monkeypatch.setattr(sources, "pcgw_engine", lambda a: ["Unity", "Unreal", "Godot"][a % 3])
    monkeypatch.setattr(sources, "musicbrainz_soundtrack", lambda n: {"album": f"{n} OST", "composer": "Composer A", "release_date": "2024"})
    monkeypatch.setattr(sources, "store_search", lambda t: [{"game_id": 999, "name": "Found"}])


def test_helpers():
    assert data.event_type("Demo out now for Next Fest!") == "festival"
    assert data.event_type("Patch 1.2 notes") == "update"
    assert sources.parse_owners("1,000,000 .. 2,000,000") == (1_000_000, 2_000_000)
    assert sources.parse_owners(None) == (None, None)


def test_history_has_no_double_counting():
    rollups, recent, _ = fake_history(1)
    rows = [{"game_id": 1, "date": data.day(p["date"]), "up": p["recommendations_up"], "down": p["recommendations_down"], "bucket": b}
            for b, pts in (("month", rollups), ("day", recent)) for p in pts]
    h = data.clean_history(pd.DataFrame(rows))
    daily_start = h[h.reviews == 6].date.min()
    month = h[h.date < daily_start].iloc[-1]  # the month that runs into the daily part
    days_before = (daily_start - month.date).days
    src = next(r for r in rollups if data.day(r["date"]) == month.date.strftime("%Y-%m-%d"))
    assert month.up == round(src["recommendations_up"] * days_before / 30.4)
    assert (h.date >= daily_start).sum() == 30


def test_ai():
    m = data.load_market(80)
    live = data.live_players(tuple(m["games"].game_id))
    g = ai.games_view(m, live)
    est, rep = ai.sales_estimates(g)
    assert rep["model"] == "Gradient boosting" and (est.low <= est.mid).all() and (est.mid <= est.high).all()
    for kind in ("game", "genre", "tag"):
        t = ai.window_activity(m, date.today() - timedelta(days=29), date.today(), kind)
        assert t.reviews_now.sum() > 0
    # an old window inside one month bucket gets that month's share of days, not all or nothing
    old = pd.Timestamp(date.today().replace(day=1)) - pd.DateOffset(months=6)
    w = ai.window_activity(m, old + pd.Timedelta(days=10), old + pd.Timedelta(days=19), "game").query("item == 'Game 1'").iloc[0]
    assert 0 < w.reviews_now < 60 and abs(w["growth_%"]) < 20  # 10 of ~30 days of a ~150-review month
    s = ai.monthly(m, "genre").query("item == 'Simulation'").set_index("month").reviews
    assert ai.forecast(s)[1] > 5  # fake Simulation grows 15% a month
    op = ai.opportunities(m, live)
    assert op.iloc[0].tag in GENRES["Simulation"]
    assert ai.market_map(m, k=4).cluster.nunique() == 4
    assert len(ai.hidden_gems(g)) >= 0
    assert "Game 3" in set(ai.review_alerts(m).name)
    rep = ai.tag_classifier(m)
    assert rep["model_f1"] > rep["baseline_f1"]
    assert len(ai.similar_games(m, 1)) == 6
    mt = ai.marketing_types(m)
    assert len(mt) == 80 and mt.strategy.nunique() > 1
    assert ai.music_mood(130, 0.2, 3000) == "energetic"


def test_every_page_runs():
    from streamlit.testing.v1 import AppTest
    for page in ["Home", "Trends", "Games", "Production", "Marketing", "Music", "AI Lab"]:
        at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=120).run()
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, (page, [e.message for e in at.exception])
        assert not at.error, (page, [e.value for e in at.error])
