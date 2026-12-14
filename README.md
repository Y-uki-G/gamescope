# GameScope

A website that reads live Steam data and uses AI to show what players play, which genres and tags are rising in any time window, how games are built, marketed and scored. Nothing is stored on your computer: data is fetched live and kept in memory for a few hours.

## Put it online (free, about 10 minutes)

1. **Make a GitHub account** at github.com.
2. **New repository**: click **+** (top right) → **New repository** → name it `gamescope` → **Public** → **Create repository**.
3. **Upload the files**: on the new repository page click **uploading an existing file**, drag in everything inside this folder (including the `.streamlit` folder), then **Commit changes**.
   - If the `.streamlit` folder does not upload, click **Add file → Create new file**, name it `.streamlit/config.toml` and paste the contents of that file.
4. **Go to share.streamlit.io** and sign in with GitHub.
5. Click **Create app** → **Deploy a public app from GitHub** → pick your `gamescope` repository, branch `main`, main file `app.py`.
6. Open **Advanced settings** and choose Python **3.12**. Click **Deploy**.

After a minute or two you get a link like `https://gamescope-yourname.streamlit.app`. Open it on any device.

The first visit after a quiet period takes about a minute while it loads the live data. After that it is fast. The free plan puts the app to sleep after 12 hours with no visitors; it wakes when someone opens the link.

To change the app later: edit a file on GitHub, commit, and the site updates itself.

## Run it on your own computer (optional)

```
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

## Where the data comes from (all live)

| What | Source |
|---|---|
| Players online now | Steam Web API (refreshed every 10 minutes) |
| Peak players yesterday, average playtime, owner ranges, tags | SteamSpy |
| Name, price, genres, description, images, release date | Steam store |
| Full review history (daily for the last 30 days, weekly/monthly before) | Steam's review graph |
| Studio announcements (marketing timeline) | Steam news |
| Game engine | PCGamingWiki |
| Soundtracks and composers | MusicBrainz |

## The AI parts (AI Lab page and around the app)

1. **Opportunity finder**: scores tags by interest growth (forecast), players per game and number of competing games.
2. **Market map**: places games on a 2D map from their tags (SVD) and groups them (k-means), named by their top tags.
3. **Trend forecast**: fits each genre's or tag's last 12 months and projects the next 3.
4. **Hidden gems**: loved games (90%+ positive) that are still small.
5. **Review alerts**: games whose negative reviews jumped in the last 30 days (possible review bombs).
6. **Sales model**: gradient boosting on reviews, price, age, playtime and players, tested on unseen games against the simple "reviews × 30" rule, with feature importance.
7. **Tag model**: guesses tags from the store description, scored against a baseline.
8. **Similar games**: text similarity of tags and descriptions.
9. **Marketing strategy types**: k-means clustering of announcement timelines.
10. **Track analyser** (Music page): tempo, energy and mood of an audio file you upload. Needs `librosa` added to `requirements.txt`.

## Files

| File | What it does |
|---|---|
| `app.py` | All pages and the look |
| `data.py` | Fetches and joins the live data |
| `sources.py` | One function per data source |
| `ai.py` | The AI parts |
| `.streamlit/config.toml` | Dark theme colours |
| `tests/test_all.py` | Tests everything on a fake Steam: `py -m pytest tests` |

## Limits


##Link
https://gamescope-n3fxsrhxhmqvyrz8td2nzr.streamlit.app/

- Sales are estimates, never official numbers.
- Tracks the most-played games (20–150, slider in the sidebar) plus any game you add by name. More games = slower first load.
- Old time windows use weekly/monthly review buckets, so short windows far in the past are spread evenly over those buckets.
- Steam news starts when a store page goes live, so early marketing is missing.
- Steam can rate-limit shared cloud servers. If data fails to load, wait a minute and press **Refresh data now**.
