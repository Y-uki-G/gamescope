"""GameScope web app. Local: streamlit run app.py  ·  Online: deploy on Streamlit Community Cloud (see README)."""
import os
import tempfile
from datetime import date, timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ai
import data
import sources

st.set_page_config(page_title="GameScope", page_icon="🎮", layout="wide")
px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = px.colors.qualitative.Bold
st.markdown("""<style>
.block-container {padding-top: 1.5rem;}
.card {background: #161b26; border: 1px solid #263042; border-radius: 12px; padding: 0 0 10px; overflow: hidden; height: 100%;}
.card img {width: 100%; display: block;}
.card .t {font-weight: 600; padding: 8px 12px 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}
.card .s {color: #8b98ad; font-size: 0.85rem; padding: 2px 12px 0;}
.hero {background: linear-gradient(120deg, #1d2b4a, #3b1d4a); border-radius: 16px; padding: 24px 28px; margin-bottom: 16px;}
.hero h1 {margin: 0; font-size: 2.2rem;} .hero p {color: #c3cbe0; margin: 4px 0 0;}
div[data-testid="stMetric"] {background: #161b26; border: 1px solid #263042; border-radius: 12px; padding: 12px 16px;}
</style>""", unsafe_allow_html=True)


# ---------------- live data (cached in memory, nothing saved on your computer) ----------------
@st.cache_data(ttl=6 * 3600, show_spinner="Loading live Steam data... the first load takes about a minute.")
def market(limit, extra_ids):
    return data.load_market(limit, extra_ids)


@st.cache_data(ttl=600, show_spinner="Counting players online right now...")
def players(ids):
    return data.live_players(ids)


@st.cache_data(ttl=24 * 3600, show_spinner="Looking up soundtracks...")
def soundtracks(games):
    rows = [{"game_id": gid, "game": name, **(sources.musicbrainz_soundtrack(name) or {})} for gid, name in games]
    return pd.DataFrame(rows)


with st.sidebar:
    st.markdown("## 🎮 GameScope")
    page = st.radio("Go to", ["Home", "Trends", "Games", "Production", "Marketing", "Music", "AI Lab"], label_visibility="collapsed")
    st.divider()
    limit = st.slider("Games to track", 20, 150, 60, 10, help="Most-played Steam games. More = slower first load.")
    st.session_state.setdefault("extra", [])
    found = sources.store_search(term) if (term := st.text_input("Add any Steam game", placeholder="e.g. Hollow Knight")) else []
    if found:
        pick = st.selectbox("Found", found, format_func=lambda f: f["name"])
        if st.button("Add to GameScope") and pick["game_id"] not in st.session_state.extra:
            st.session_state.extra.append(pick["game_id"])
    if st.button("Refresh data now"):
        st.cache_data.clear()

m = market(limit, tuple(st.session_state.extra))
if m["games"].empty or "name" not in m["games"]:
    st.error("Could not reach Steam right now. Try again in a minute.")
    st.stop()
live = players(tuple(m["games"].game_id))
g = ai.games_view(m, live)
st.sidebar.caption(f"Data loaded {m['loaded_at']}. Players refresh every 10 minutes.")


def cards(df, sub, n=8, per_row=4):
    df = df.head(n)
    for start in range(0, len(df), per_row):
        for col, (_, r) in zip(st.columns(per_row), df.iloc[start:start + per_row].iterrows()):
            img = f"<img src='{r.header_image}'>" if isinstance(r.get("header_image"), str) else ""
            col.markdown(f"<div class='card'>{img}<div class='t'>{r['name']}</div><div class='s'>{sub(r)}</div></div>",
                         unsafe_allow_html=True)


def fmt(n):
    return "-" if pd.isna(n) else f"{n:,.0f}"


def time_picker():
    c1, c2 = st.columns([1, 2])
    mode = c1.selectbox("Time window", ["Today", "This week", "This month", "This year", "Custom range", "Specific date"], 2)
    today = date.today()
    if mode == "Custom range":
        picked = c2.date_input("From - to", (today - timedelta(days=90), today))
        start, end = picked if len(picked) == 2 else (picked[0], picked[0])
    elif mode == "Specific date":
        start = end = c2.date_input("Date", today - timedelta(days=1))
    else:
        start, end = today - timedelta(days={"Today": 0, "This week": 6, "This month": 29, "This year": 364}[mode]), today
    c2.caption(f"{start} → {end}, compared with the same length of time just before. "
               "Steam gives daily review counts for the last ~30 days, weekly/monthly before that.")
    return start, end


# ---------------- pages ----------------
def page_home():
    st.markdown("<div class='hero'><h1>GameScope</h1><p>Live Steam market: who plays what, what is rising, and why.</p></div>",
                unsafe_allow_html=True)
    c = st.columns(4)
    c[0].metric("Players online (tracked games)", fmt(g.players_now.sum()))
    c[1].metric("Games tracked", len(g))
    week = ai.window_activity(m, date.today() - timedelta(days=6), date.today(), "genre")
    c[2].metric("Hottest genre this week", week.item.iloc[0] if len(week) else "-")
    rising = ai.window_activity(m, date.today() - timedelta(days=6), date.today(), "game").query("reviews_now >= 20 and `growth_%` > 0")
    c[3].metric("Fastest rising game", rising.nlargest(1, "growth_%").item.iloc[0] if len(rising) else "-")
    st.subheader("Most played right now")
    cards(g.sort_values("players_now", ascending=False), lambda r: f"👥 {fmt(r.players_now)} playing · ⭐ {r['positive_%']}%")
    if len(rising):
        st.subheader("Rising this week")
        up = g.merge(rising.rename(columns={"item": "name"})[["name", "growth_%"]], on="name").nlargest(4, "growth_%")
        cards(up, lambda r: f"📈 {r['growth_%']:+.0f}% reviews vs last week", n=4)


def page_trends():
    st.title("📈 Trends")
    start, end = time_picker()
    kind = st.radio("Show", ["genre", "tag", "game"], horizontal=True)
    t = ai.window_activity(m, start, end, kind)
    t = t[t.reviews_now + t.reviews_before > 0]
    if t.empty:
        return st.info("No review activity in this window.")
    top, moving = t.iloc[0], t[t.reviews_now + t.reviews_before >= 20]
    line = f"**{top['item']}** led this window with {fmt(top.reviews_now)} new reviews."
    if len(moving):
        best = moving.nlargest(1, "growth_%").iloc[0]
        line += f" Fastest rising: **{best['item']}** ({best['growth_%']:+.0f}%)."
    st.markdown(line)
    l, r = st.columns(2)
    l.plotly_chart(px.bar(t.head(15), x="reviews_now", y="item", orientation="h", title="Most active (new reviews)",
                          labels={"item": "", "reviews_now": "new reviews"}).update_yaxes(autorange="reversed"), width="stretch")
    rf = pd.concat([moving.nlargest(7, "growth_%"), moving.nsmallest(7, "growth_%")]).drop_duplicates("item")
    r.plotly_chart(px.bar(rf, x="growth_%", y="item", orientation="h", color="growth_%", color_continuous_scale="RdYlGn",
                          title="Rising and falling", labels={"item": ""}), width="stretch")
    if kind != "game":
        st.subheader(f"{kind.title()} share over time")
        mo = ai.monthly(m, kind)
        keep = mo.groupby("item").reviews.sum().nlargest(10).index
        st.plotly_chart(px.area(mo[mo.item.isin(keep)], x="month", y="reviews", color="item", groupnorm="percent",
                                labels={"reviews": "% of reviews", "item": ""}), width="stretch")
        st.subheader("AI forecast")
        pick = st.selectbox(f"Forecast a {kind}", list(keep))
        s = mo[mo.item == pick].set_index("month").reviews
        future, growth = ai.forecast(s)
        fig = go.Figure([go.Scatter(x=s.index, y=s.values, name="actual")])
        if len(future):
            fig.add_scatter(x=future.index, y=future.values, name="forecast", line={"dash": "dash"})
        st.plotly_chart(fig.update_layout(title=f"{pick}: {growth:+.1f}% per month trend (last 12 months)"), width="stretch")
    st.dataframe(t.rename(columns={"item": kind}), hide_index=True, width="stretch")


def page_games():
    st.title("🕹️ Games")
    c1, c2 = st.columns([2, 1])
    text = c1.text_input("Filter by name, developer or publisher")
    pick = c2.multiselect("Genres", sorted(m["genres"].genre.unique()))
    view = g
    if text:
        view = view[view[["name", "developer", "publisher"]].fillna("").apply(lambda c: c.str.contains(text, case=False)).any(axis=1)]
    if pick:
        view = view[view.game_id.isin(m["genres"][m["genres"].genre.isin(pick)].game_id)]
    view = view.sort_values("players_now", ascending=False)
    st.dataframe(view[["name", "players_now", "peak_ccu", "positive_%", "reviews_total", "price", "release_date", "developer"]]
                 .rename(columns={"players_now": "playing now", "peak_ccu": "peak yesterday"}), hide_index=True, width="stretch")
    if view.empty:
        return
    gm = view[view.name == st.selectbox("Open game", view.name)].iloc[0]
    gid = int(gm.game_id)
    st.divider()
    a, b = st.columns([1, 2])
    if isinstance(gm.header_image, str):
        a.image(gm.header_image, width="stretch")
    b.header(gm["name"])
    b.write(gm.description)
    b.caption("Genres: " + ", ".join(m["genres"].query("game_id == @gid").genre) + "  \nTags: "
              + ", ".join(ai.top_tags(m, 8).query("game_id == @gid").tag))
    c = st.columns(5)
    c[0].metric("Playing now", fmt(gm.players_now))
    c[1].metric("Peak yesterday", fmt(gm.peak_ccu))
    c[2].metric("Avg playtime", f"{gm.avg_playtime_h:g} h")
    c[3].metric("Positive", f"{gm['positive_%']}%")
    c[4].metric("Price", "Free" if gm.is_free else f"${gm.price:.2f}")
    s = ai.sales_estimates(g)[0].query("game_id == @gid").iloc[0]
    st.info(f"💰 **Estimated sales:** {fmt(s.low)} – {fmt(s.high)} (middle {fmt(s.mid)}) · {s.method}. Estimate, not an official number.")
    h = m["history"].query("game_id == @gid")
    if len(h):
        fig = go.Figure([go.Bar(x=h.date, y=h.up, name="positive", marker_color="#4caf50"),
                         go.Bar(x=h.date, y=-h.down, name="negative", marker_color="#e53935")])
        st.plotly_chart(fig.update_layout(barmode="relative", title="Review history (Steam)"), width="stretch")
    st.subheader("Games like this (AI)")
    cards(ai.similar_games(m, gid), lambda r: f"similarity {r.similarity:.2f}", n=4)


def page_production():
    st.title("🛠️ Production")
    t = m["tech"].merge(m["genres"], on="game_id")
    if t.empty:
        st.info("No engine data found on PCGamingWiki for these games.")
    else:
        l, r = st.columns(2)
        l.plotly_chart(px.pie(m["tech"], names="engine", hole=0.5, title="Engine share"), width="stretch")
        r.plotly_chart(px.histogram(t, x="genre", color="engine", title="Engines by genre").update_xaxes(categoryorder="total descending"),
                       width="stretch")
        eng = st.selectbox("Built with", sorted(m["tech"].engine.unique()))
        cards(g[g.game_id.isin(m["tech"].query("engine == @eng").game_id)].sort_values("players_now", ascending=False),
              lambda r: f"👥 {fmt(r.players_now)} playing", n=8)
    styles = ["Pixel Graphics", "2D", "3D", "Hand-drawn", "Low-poly", "Realistic", "Voxel", "Cartoony", "Anime", "Stylized"]
    art = ai.top_tags(m, 15).query("tag in @styles").merge(m["genres"], on="game_id")
    if len(art):
        st.plotly_chart(px.histogram(art, x="genre", color="tag", title="Art styles by genre", labels={"tag": "style"}),
                        width="stretch")


def page_marketing():
    st.title("📣 Marketing")
    mt = ai.marketing_types(m)
    if mt.empty:
        return st.info("No studio announcements found for these games.")
    st.subheader("Strategy types (AI clustering of announcement timelines)")
    st.plotly_chart(px.scatter(mt, x="lead_days", y="post_per_month", color="strategy", hover_name="name", size_max=14,
                               labels={"lead_days": "days of announcements before launch", "post_per_month": "posts per month after launch"}),
                    width="stretch")
    l, r = st.columns(2)
    l.plotly_chart(px.pie(mt, names="strategy", hole=0.5, title="How games are marketed"), width="stretch")
    r.plotly_chart(px.histogram(m["events"], x="type", title="What studios post").update_xaxes(categoryorder="total descending"),
                   width="stretch")
    gm = st.selectbox("Timeline of", mt.name)
    gid = int(mt.query("name == @gm").game_id.iloc[0])
    ev, h = m["events"].query("game_id == @gid"), m["history"].query("game_id == @gid")
    fig = go.Figure([go.Bar(x=h.date, y=h.reviews, name="reviews", marker_color="#3d5a80")])
    fig.add_scatter(x=pd.to_datetime(ev.date), y=[h.reviews.max() if len(h) else 1] * len(ev), mode="markers", name="announcement",
                    text=ev.type + ": " + ev.title, marker={"size": 10, "symbol": "diamond", "color": "#ffb703"})
    st.plotly_chart(fig.update_layout(title="Announcements vs player reviews"), width="stretch")
    st.caption("Steam keeps posts from the store page onward, so build-up before that is not counted.")


def page_music():
    st.title("🎵 Music")
    genre = st.selectbox("Genre", sorted(m["genres"].genre.unique()))
    top = g[g.game_id.isin(m["genres"].query("genre == @genre").game_id)].nlargest(12, "players_now")
    s = soundtracks(tuple(zip(top.game_id, top.name)))
    s = s.dropna(subset=["album"]) if "album" in s else pd.DataFrame()
    if s.empty:
        st.info("No soundtracks found on MusicBrainz for this genre's top games.")
    else:
        st.dataframe(s[["game", "album", "composer", "release_date"]], hide_index=True, width="stretch")
        st.plotly_chart(px.bar(s.composer.value_counts().reset_index(), x="composer", y="count", title="Composers in this genre"),
                        width="stretch")
    st.subheader("Analyse a track (AI)")
    up = st.file_uploader("Audio file you own (mp3, wav, ogg)", type=["mp3", "wav", "ogg"])
    if up:
        with tempfile.NamedTemporaryFile(suffix=os.path.splitext(up.name)[1], delete=False) as f:
            f.write(up.read())
        try:
            feats = ai.music_features(f.name)
            c = st.columns(4)
            for col, (k, v) in zip(c, feats.items()):
                col.metric(k.replace("_", " "), v)
        except ImportError:
            st.warning("The audio library is not installed: add `librosa` to requirements.txt.")
        finally:
            os.unlink(f.name)


def page_ai():
    st.title("🧠 AI Lab")
    tabs = st.tabs(["Opportunity finder", "Market map", "Hidden gems", "Review alerts", "Sales model", "Tag model"])
    with tabs[0]:
        st.caption("Tags with growing interest, many players per game, and few competing games. Higher score = better chance for a new game.")
        op = ai.opportunities(m, live)
        if len(op):
            st.plotly_chart(px.scatter(op, x="games", y="growth_%_per_month", size=op.players_per_game.fillna(0).clip(lower=1),
                                       color="opportunity", hover_name="tag", color_continuous_scale="Viridis",
                                       labels={"games": "competing games (tracked)", "growth_%_per_month": "interest growth % / month"}),
                            width="stretch")
            st.dataframe(op.head(15).round(1), hide_index=True, width="stretch")
    with tabs[1]:
        st.caption("Each dot is a game, placed by its tags (SVD) and grouped by k-means. Close dots = similar games.")
        mm = ai.market_map(m)
        if len(mm):
            mm = mm.merge(live, on="game_id", how="left")
            st.plotly_chart(px.scatter(mm, x="x", y="y", color="cluster", hover_name="name", size=mm.players_now.fillna(0).clip(lower=1) ** 0.5,
                                       height=600).update_xaxes(visible=False).update_yaxes(visible=False), width="stretch")
    with tabs[2]:
        st.caption("90%+ positive, 200+ reviews, but smaller than most tracked games.")
        cards(ai.hidden_gems(g), lambda r: f"⭐ {r['positive_%']}% · {fmt(r.reviews_total)} reviews", n=8)
    with tabs[3]:
        st.caption("Games whose negative reviews in the last 30 days jumped 15+ points above their history.")
        al = ai.review_alerts(m)
        st.dataframe(al, hide_index=True, width="stretch") if len(al) else st.success("No unusual review drops right now.")
    with tabs[4]:
        est, rep = ai.sales_estimates(g)
        if "test" in rep:
            c = st.columns(3)
            c[0].metric("AI model error (median)", f"{rep['model_error_%']}%")
            c[1].metric("Simple rule error", f"{rep['rule_error_%']}%")
            c[2].metric("Test games", rep["test_games"])
            l, r = st.columns(2)
            imp = pd.Series(rep["importance"]).sort_values()
            l.plotly_chart(px.bar(imp, orientation="h", title="What drives sales (feature importance)").update_layout(showlegend=False),
                           width="stretch")
            tt = rep["test"].melt(id_vars=["name", "actual"], value_vars=["model", "rule"], var_name="method", value_name="predicted")
            fig = px.scatter(tt, x="actual", y="predicted", color="method", hover_name="name", log_x=True, log_y=True,
                             title="Predicted vs actual (unseen games)")
            lo, hi = tt[["actual", "predicted"]].min().min(), tt[["actual", "predicted"]].max().max()
            r.plotly_chart(fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="perfect", line={"dash": "dot", "color": "gray"}),
                           width="stretch")
            st.caption("Trained on SteamSpy owner ranges, which are themselves estimates.")
        else:
            st.write(rep["model"])
        st.dataframe(est.sort_values("mid", ascending=False), hide_index=True, width="stretch")
    with tabs[5]:
        st.caption("Can AI guess a game's tags from its store description alone?")
        rep = ai.tag_classifier(m)
        if "model_f1" in rep:
            c = st.columns(3)
            c[0].metric("AI model F1", rep["model_f1"])
            c[1].metric("Baseline F1", rep["baseline_f1"])
            c[2].metric("Tags learned", rep["tags_learned"])
        else:
            st.write(rep["model"])


{"Home": page_home, "Trends": page_trends, "Games": page_games, "Production": page_production,
 "Marketing": page_marketing, "Music": page_music, "AI Lab": page_ai}[page]()
