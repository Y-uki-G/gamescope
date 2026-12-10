"""Live data sources. Each function returns plain dicts/lists, or None/[] on failure."""
import time

import requests

HEADERS = {"User-Agent": "GameScope/0.2 (student AI project)"}


def get_json(url, params=None, wait=0.3):
    time.sleep(wait)  # be polite: every source rate-limits
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=20)
            if r.status_code == 429:  # rate limited: back off and retry
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as e:
            print(f"  ! {url}: {e}")
            return None
    return None


# --- SteamSpy: game list with owners, playtime, peak players ---
def steamspy_top():
    games = {}
    for req in ("top100in2weeks", "top100forever"):
        for k, v in (get_json("https://steamspy.com/api.php", {"request": req}) or {}).items():
            games.setdefault(int(k), v)
    return games


def steamspy_app(appid):
    return get_json("https://steamspy.com/api.php", {"request": "appdetails", "appid": appid}, wait=1.0) or {}


def parse_owners(text):
    """'1,000,000 .. 2,000,000' -> (1000000, 2000000)"""
    try:
        low, high = (int(x.replace(",", "").strip()) for x in text.split(".."))
        return low, high
    except (AttributeError, ValueError):
        return None, None


# --- Steam ---
def store_details(appid):
    d = get_json("https://store.steampowered.com/api/appdetails", {"appids": appid, "l": "english", "cc": "us"}, wait=1.0)
    entry = (d or {}).get(str(appid)) or {}
    return entry.get("data") if entry.get("success") else None


def store_search(term):
    d = get_json("https://store.steampowered.com/api/storesearch/", {"term": term, "l": "english", "cc": "us"})
    return [{"game_id": i["id"], "name": i["name"]} for i in (d or {}).get("items", [])]


def review_history(appid):
    """Steam's own review graph: up/down votes per month or week, plus daily for the last ~30 days."""
    d = get_json(f"https://store.steampowered.com/appreviewhistogram/{appid}", {"l": "english", "review_score_preference": 0})
    res = (d or {}).get("results") or {}
    return res.get("rollups") or [], res.get("recent") or [], res.get("rollup_type")


def players_now(appid):
    d = get_json("https://api.steampowered.com/ISteamUserStats/GetNumberOfCurrentPlayers/v1/", {"appid": appid}, wait=0)
    return ((d or {}).get("response") or {}).get("player_count")


def news(appid):
    d = get_json("https://api.steampowered.com/ISteamNews/GetNewsForApp/v2/", {"appid": appid, "count": 100, "maxlength": 1})
    items = ((d or {}).get("appnews") or {}).get("newsitems", [])
    return [i for i in items if i.get("feedname") == "steam_community_announcements"]  # studio's own posts only


# --- Extras ---
def pcgw_engine(appid):
    d = get_json("https://www.pcgamingwiki.com/w/api.php",
                 {"action": "cargoquery", "tables": "Infobox_game", "fields": "Infobox_game.Engines",
                  "where": f'Infobox_game.Steam_AppID HOLDS "{appid}"', "format": "json"})
    rows = (d or {}).get("cargoquery") or []
    engines = (rows[0]["title"].get("Engines") or "") if rows else ""
    return engines.replace("Engine:", "").split(",")[0].strip() or None


def musicbrainz_soundtrack(game_name):
    d = get_json("https://musicbrainz.org/ws/2/release-group/",
                 {"query": f'releasegroup:"{game_name}" AND secondarytype:soundtrack', "fmt": "json", "limit": 1}, wait=1.1)
    groups = (d or {}).get("release-groups") or []
    if not groups:
        return None
    g = groups[0]
    composer = ", ".join(a.get("name", "") for a in g.get("artist-credit", []) if isinstance(a, dict))
    return {"album": g.get("title"), "composer": composer, "release_date": g.get("first-release-date")}
