"""Build one readable HTML page from the saved training results: accuracy, data split and maps.

Compares the first set of experiments (1-7) with the improved ones (8 and up), when they exist.
Reads GPS_local/GPS_runs and writes GPS_runs/results_report.html. Nothing is trained, and the
locked test photos are only counted, never scored.

The page contains small copies of our photos and their positions: don't publish it.

Usage:
    python scripts/make_report.py --data /path/to/GPS_local
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geoloc.geo import latlon_to_en  # noqa: E402
from geoloc.gps_fix import correct_positions, first_with_position  # noqa: E402
from geoloc.quality import load_decisions  # noqa: E402

FIRST_NEW = 8  # experiments numbered from here on are the improved version
MAX_GPS_AGE_S = 5  # a position that a phone repeats for longer than this is old, as in the training notebooks
ZONES = {"1 far west": "מערב רחוק", "2 west": "מערב", "3 centre": "מרכז", "4 east": "מזרח", "5 far east": "מזרח רחוק"}
VERSIONS = {"our model alone": "המודל שלנו לבד, ניסוי 15 (המודל שבשימוש)", "small": "יחד עם הגרסה הקטנה", "base": "יחד עם הבינונית", "large": "יחד עם הגדולה",
            "base+small": "יחד עם הבינונית והקטנה", "large+base+small": "יחד עם שלושתן"}
esc = html.escape

CSS = """
:root{--bg:#f9f9f9;--card:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;--c1:#257de0;--c2:#f47230;--c3:#00b894;--good:#006c10;--line:rgba(11,11,11,.1)}
@media(prefers-color-scheme:dark){:root{--bg:#0b0b0b;--card:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--c1:#338ced;--c2:#e76624;--c3:#00a888;--good:#53c556;--line:rgba(255,255,255,.1)}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 system-ui,sans-serif}
main{max-width:1000px;margin:auto;padding:28px 16px 60px}h1{font-size:26px;margin:0}h2{font-size:19px;margin:36px 0 6px}
p,.note{color:var(--ink2);margin:4px 0 12px;max-width:75ch}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin:10px 0;overflow-x:auto}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.tile b{display:block;font-size:27px;font-weight:600;line-height:1.3}.tile span{color:var(--ink2);font-size:13px}.tile .up{color:var(--good)}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:7px 10px;text-align:start;border-bottom:1px solid var(--grid);white-space:nowrap}
th{color:var(--ink2);font-weight:500;font-size:13px}tr.best td{font-weight:600}.key{display:flex;gap:18px;flex-wrap:wrap;color:var(--ink2);font-size:13px;margin-bottom:6px}
.key i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-inline-end:6px;vertical-align:-1px}svg{display:block;width:100%;height:auto;direction:ltr}svg text{fill:var(--ink2);font:12px system-ui,sans-serif}
.photos{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:12px}.photos img{width:100%;border-radius:6px;display:block}.photos figure{margin:0;font-size:12px;color:var(--ink2)}.photos b{color:var(--ink);font-size:14px}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--card);padding:5px 9px;border-radius:6px;font-size:13px;display:none;z-index:9;max-width:300px}[data-t]:hover{opacity:.7}
"""
JS = """
const tip=document.getElementById('tip');
document.addEventListener('mousemove',e=>{const t=e.target.closest('[data-t]');if(!t){tip.style.display='none';return}
tip.textContent=t.dataset.t;tip.style.display='block';tip.style.left=Math.min(e.clientX+12,innerWidth-tip.offsetWidth-8)+'px';tip.style.top=(e.clientY+14)+'px'});
"""


def wrong_positions(photos: pd.DataFrame, by_hand: Path) -> pd.DataFrame:
    """Photos whose recorded position is known to be wrong: the reason, and where they were probably taken (NaN = not known)."""
    en, when = latlon_to_en(photos.lat, photos.lon), pd.to_datetime(photos.time, format="%Y:%m:%d %H:%M:%S").to_numpy()
    age = np.zeros(len(photos))
    for rows in photos.groupby(["phone", "visit"]).indices.values():
        rows = rows[np.argsort(when[rows], kind="stable")]
        new = first_with_position(en[rows])
        age[rows] = (when[rows] - when[rows][np.flatnonzero(new)[np.cumsum(new) - 1]]) / np.timedelta64(1, "s")
    fix = correct_positions(en, when, photos.phone, photos.visit, age > MAX_GPS_AGE_S).set_index(photos.index)
    out = pd.DataFrame({"wrong": np.select([fix.jumped, age > MAX_GPS_AGE_S], ["ה-GPS קפץ", "הטלפון רשם מיקום ישן"], ""),
                        "right_east": fix.east.where(fix.corrected), "right_north": fix.north.where(fix.corrected)}, index=photos.index)
    if by_hand.exists():
        hand = pd.read_csv(by_hand).set_index("name")
        hand = hand[hand.index.isin(out.index)]
        out.loc[hand.index, ["right_east", "right_north"]] = latlon_to_en(hand.lat, hand.lon)
        out.loc[hand.index[out.wrong[hand.index] == ""], "wrong"] = "לפי מה שרואים בתמונה"
    return out


def load_photos(runs: Path) -> pd.DataFrame:
    rows = []
    for z in sorted((runs / "photos").glob("*.zip")):
        with zipfile.ZipFile(z) as f:
            rows += json.loads(f.read("meta.json"))
    meta = pd.DataFrame(rows).drop_duplicates("name").set_index("name")
    split = pd.read_csv(runs / "split.csv").set_index("name")
    meta = meta.join(wrong_positions(meta.join(split[["visit"]], how="inner"), runs.parent / "GPS_DATA" / "positions_by_hand.csv"))
    if "aside" in split:  # photos set aside as blurry are only used for training, never measured
        split = split[~split.aside]
    meta = meta.join(split[["fold", "block", "visit"]], how="inner")
    en = latlon_to_en(meta.lat, meta.lon)
    meta["east"], meta["north"] = en[:, 0], en[:, 1]
    meta["period"] = np.where(meta.visit.str.endswith("night"), "לילה", "יום")
    zone = pd.cut(meta.east, [-1e9, -80, -30, 20, 70, 1e9], labels=list(ZONES))
    meta["zone"] = zone.astype(str).map(ZONES)
    meta["part"] = np.where(meta.fold == "TEST", "Test", np.where(meta.fold == "TRAIN", "Train", "Validation"))
    return meta


def load_results(runs: Path) -> tuple[pd.DataFrame, str]:
    """One row per experiment, seed and validation photo, and the most recent settings.

    An experiment that was not repeated with these settings comes from its own last run, if the validation photos are the same.
    """
    files = sorted((runs / "results").glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        sys.exit(f"No results in {runs / 'results'}. Run scripts/run_training.py first.")
    settings = files[0].stem.split("__")[-1]
    parts = []
    for f in files:
        r = json.loads(f.read_text())
        pred = np.array(r["pred"])
        parts.append(pd.DataFrame({"experiment": r["experiment"], "run": f.stem.split("__")[-1], "seed": r["seed"], "name": r["names"],
                                   "err": r["error_m"], "east": pred[:, 0], "north": pred[:, 1]}))
    rows = pd.concat(parts, ignore_index=True)
    photos = {k: set(g) for k, g in rows.set_index(["experiment", "run"]).name.groupby(level=[0, 1])}
    measured = set().union(*(v for (_, run), v in photos.items() if run == settings))
    keep = {}  # the newest files come first
    for e, run in rows[["experiment", "run"]].drop_duplicates().itertuples(index=False):
        if run == settings or (e not in keep and photos[e, run] == measured):
            keep[e] = run
    return rows[rows.run == rows.experiment.map(keep)].reset_index(drop=True), settings


def number(experiment: str) -> int:
    return int(experiment.split("_")[0])


def summary(rows: pd.DataFrame) -> pd.DataFrame:
    g = rows.groupby("experiment").err
    t = pd.DataFrame({"mean": g.mean(), "median": g.median(), "p90": g.quantile(0.9),
                      **{f"in{k}": g.apply(lambda x, k=k: 100 * (x < k).mean()) for k in (5, 10, 20)}})
    return t.sort_values("mean")


def table(head: list[str], body: list[list], best: int | None = None) -> str:
    rows = "".join(f'<tr class="{"best" if i == best else ""}">' + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
                   for i, r in enumerate(body))
    return "<table><thead><tr>" + "".join(f"<th>{h}</th>" for h in head) + f"</tr></thead><tbody>{rows}</tbody></table>"


def key(items: list[tuple[str, str]]) -> str:
    return '<div class="key">' + "".join(f'<span><i style="background:var({c})"></i><bdi>{esc(t)}</bdi></span>' for c, t in items) + "</div>"


def bars(t: pd.DataFrame) -> str:
    """Mean error of every experiment, as horizontal bars."""
    h, left, width = 30, 210, 900
    scale = (width - left - 70) / t["mean"].max()
    out = [f'<svg viewBox="0 0 {width} {h * len(t) + 6}" role="img" aria-label="Mean error by experiment">']
    for i, (name, r) in enumerate(t.iterrows()):
        color, w, y = "--c2" if number(name) >= FIRST_NEW else "--c1", r["mean"] * scale, i * h + 5
        out.append(f'<text x="{left - 10}" y="{y + 14}" text-anchor="end">{esc(name)}</text>'
                   f'<path d="M{left} {y}h{w - 4:.1f}q4 0 4 4v12q0 4 -4 4h-{w - 4:.1f}z" fill="var({color})" '
                   f'data-t="{esc(name)}: ממוצע {r["mean"]:.1f} מ׳, חציון {r["median"]:.1f} מ׳"/>'
                   f'<text x="{left + w + 8:.1f}" y="{y + 14}">{r["mean"]:.1f} m</text>')
    return "".join(out) + f'<line x1="{left}" y1="0" x2="{left}" y2="{h * len(t)}" stroke="var(--axis)"/></svg>'


def curve(series: list[tuple[str, str, np.ndarray]]) -> str:
    """Share of photos located within x metres."""
    width, height, l, b, top, xmax = 900, 330, 48, 40, 12, 80
    X = lambda v: l + v * (width - l - 16) / xmax  # noqa: E731
    Y = lambda v: height - b - v * (height - b - top) / 100  # noqa: E731
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Share of photos within a distance">']
    for v in range(0, 101, 25):
        out.append(f'<line x1="{l}" x2="{width - 16}" y1="{Y(v)}" y2="{Y(v)}" stroke="var(--grid)"/>'
                   f'<text x="{l - 8}" y="{Y(v) + 4}" text-anchor="end">{v}%</text>')
    for v in range(0, xmax + 1, 10):
        out.append(f'<text x="{X(v)}" y="{height - 18}" text-anchor="middle">{v}</text>')
    out.append(f'<text x="{(l + width) / 2}" y="{height - 2}" text-anchor="middle">error (metres)</text>')
    grid = np.arange(0, xmax + 1)
    for color, _, e in series:
        pts = " ".join(f"{X(g):.1f},{Y(100 * (e <= g).mean()):.1f}" for g in grid)
        out.append(f'<polyline points="{pts}" fill="none" stroke="var({color})" stroke-width="2" stroke-linejoin="round"/>')
    for g in grid[::2]:
        text = f"עד {g} מ׳: " + ", ".join(f"{n} {100 * (e <= g).mean():.0f}%" for _, n, e in series)
        out.append(f'<rect x="{X(g) - 10:.1f}" y="{top}" width="20" height="{height - b - top}" fill="var(--ink)" '
                   f'fill-opacity="0" data-t="{esc(text)}"/>')
    return "".join(out) + "</svg>"


def campus(meta: pd.DataFrame, layers: str) -> tuple[str, callable, callable]:
    e0, e1, n0, n1 = meta.east.min() - 8, meta.east.max() + 8, meta.north.min() - 8, meta.north.max() + 8
    s = 900 / (e1 - e0)
    X, Y = (lambda v: (v - e0) * s), (lambda v: (n1 - v) * s)
    y = (n1 - n0) * s - 10
    bar = (f'<line x1="14" x2="{14 + 50 * s:.0f}" y1="{y:.0f}" y2="{y:.0f}" stroke="var(--ink2)" stroke-width="2"/>'
           f'<text x="14" y="{y - 7:.0f}">50 m, north is up</text>')
    return f'<svg viewBox="0 0 900 {(n1 - n0) * s:.0f}" role="img" aria-label="Campus map">{layers}{bar}</svg>', X, Y


def split_map(meta: pd.DataFrame) -> str:
    _, X, Y = campus(meta, "")
    color = {"Train": "--c1", "Validation": "--c2", "Test": "--c3"}
    dots = "".join(
        f'<circle cx="{X(r.east):.1f}" cy="{Y(r.north):.1f}" r="{"3.5" if r.wrong else "4"}" '
        + (f'fill="var(--card)" stroke="var({color[r.part]})" stroke-width="1.5" ' if r.wrong else f'fill="var({color[r.part]})" stroke="var(--card)" ')
        + f'data-t="{esc(f"{r.Index}: {r.part}, {r.period}, {r.phone}" + (f" (המיקום הרשום שגוי: {r.wrong})" if r.wrong else ""))}"/>'
        for p in ("Train", "Validation", "Test") for r in meta[meta.part == p].itertuples())
    return campus(meta, dots)[0]


def error_map(meta: pd.DataFrame, p: pd.DataFrame) -> str:
    """A line from every recorded position to its predicted position. Dashed, with an empty circle: the recorded position is wrong."""
    full, hollow = 'fill="var(--c1)" stroke="var(--card)"', 'fill="var(--card)" stroke="var(--c1)" stroke-width="1.5"'
    both = pd.concat([meta[["east", "north"]], p[["east", "north"]]])
    _, X, Y = campus(both, "")
    true = meta.loc[p.index]
    lines = "".join(f'<line x1="{X(a):.1f}" y1="{Y(b):.1f}" x2="{X(c):.1f}" y2="{Y(d):.1f}" stroke="var(--axis)"{" stroke-dasharray=\'4 4\'" if w else ""}/>'
                    for a, b, c, d, w in zip(true.east, true.north, p.east, p.north, true.wrong))
    dots = "".join(
        f'<circle cx="{X(c):.1f}" cy="{Y(d):.1f}" r="4" fill="var(--c2)" stroke="var(--card)" data-t="{t}"/>'
        f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="{"3.5" if w else "4"}" {hollow if w else full} data-t="{t}"/>'
        for a, b, c, d, w, t in ((*v, w, esc(f"{n}: טעות של {e:.0f} מ׳" + (f" (המיקום הרשום שגוי: {w})" if w else "")))
                                 for *v, w, n, e in zip(true.east, true.north, p.east, p.north, true.wrong, p.index, p.err)))
    return campus(both, lines + dots)[0]


def thumbnail(runs: Path, name: str) -> str:
    from PIL import Image

    im = None
    for z in (runs / "photos").glob("*.zip"):
        with zipfile.ZipFile(z) as f:
            if f"{name}.jpg" in f.namelist():
                im = Image.open(io.BytesIO(f.read(f"{name}.jpg")))
                break
    if im is None:
        return ""
    im.thumbnail((300, 300))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=75)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def gallery(runs: Path, meta: pd.DataFrame, p: pd.DataFrame) -> str:
    return '<div class="photos">' + "".join(
        f'<figure><img src="{thumbnail(runs, n)}" alt=""><b>{r.err:.0f} מ׳</b><br>{esc(meta.period[n])}, {esc(meta.zone[n])}<br><bdi>{esc(n)}</bdi></figure>'
        for n, r in p.iterrows()) + "</div>"


def real_errors(meta: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Errors from the place where each photo was taken: from the corrected position if the recorded one is known to be wrong.

    A photo with a wrong position is left out if the right one is not known.
    """
    m = meta.loc[predictions.index]
    real = np.hypot(predictions.east - m.right_east, predictions.north - m.right_north)
    return predictions.assign(err=predictions.err.where(m.wrong == "", real)).dropna(subset="err")


def unseen_visits(runs: Path, settings: str) -> str:
    """Errors on visits that were left out of training, if the notebook measured them."""
    path = runs / f"unseen_visit_{settings}.csv"
    if not path.exists():
        return ""
    rows = pd.read_csv(path)
    photos = rows.groupby("visit").name.agg(set)
    for p in sorted(runs.glob("unseen_visit_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True):
        older = pd.read_csv(p)  # experiments that were not repeated with these settings, if the photos are the same
        if all(photos.get(v) == set(g) for v, g in older.groupby("visit").name):
            rows = pd.concat([rows, older[~older.experiment.isin(rows.experiment)]], ignore_index=True)
    names = sorted(rows.experiment.unique(), key=number, reverse=True)  # the newest first: it has to be seen without scrolling
    n = rows.groupby("visit").name.nunique()
    means = rows.pivot_table(index="visit", columns="experiment", values="err")[names]
    body = [[f'<span dir="ltr">{esc(v)}</span>', n[v], *("–" if np.isnan(x) else f"{x:.1f}" for x in r)] for v, r in means.iterrows()]
    same = rows[rows.visit.isin(means.index[means.notna().all(axis=1)])]  # visits that every experiment has measured
    body.append(["כל התמונות" if len(same) == len(rows) else "הסיבובים שנמדדו בכל הניסויים", same.name.nunique(),
                 *(f"{same[same.experiment == e].err.mean():.1f}" for e in names)])
    head = ["הסיבוב שהוצא", "תמונות", *(f'<span dir="ltr" style="white-space:normal">{esc(e).replace("_", "_<wbr>")}</span>' for e in names)]
    return ("<h2>סיבוב צילום שהמודל לא ראה</h2><p>בכל פעם סיבוב שלם (תאריך, יום או לילה) יוצא מהאימון, והשגיאה הממוצעת (במטרים) נמדדת על התמונות שלו. "
            "זה מבחן קשה יותר מה-validation הרגיל, וקרוב יותר לתמונה מיום חדש. תמונות ה-test לא נמדדות.</p>"
            f'<div class="card">{table(head, body, len(body) - 1)}</div>')


def ready_made_option() -> str:
    """The option that was tested and is not in use: our model together with a ready-made model (ready_made/README.md)."""
    from ready_made.evaluate import RESULTS, short_table

    wrap = lambda s: f'<span style="white-space:normal">{s}</span>'  # noqa: E731
    tuning = '<bdi style="white-space:nowrap">fine-tuning</bdi>'
    numbers, body = short_table(), []
    for version, name in VERSIONS.items():
        r = numbers.loc[version]
        errors = ["–" if np.isnan(x) else f"{x:.1f}" for x in r.iloc[:4]]  # our model alone has no "after"
        body.append([wrap(name), *errors, f"{r.seconds_gpu:g}", f"{r.seconds_processor:g}", f"{r.weight_gb:.1f}"])
    rows = pd.read_csv(RESULTS / "ready_made_model.csv").query("ready_made == 'large+base+small' and fine_tuned").set_index("check")
    best = [rows.loc[c] for c in ("validation", "visits")]
    gain = [f"{-r.change_high:.1f} עד {-r.change_low:.1f}" for r in best]
    near, near_ours = ([f"{100 * round(r[k] * r.photos) / r.photos:.0f}%" for r in best] for k in ("within_10m", "within_10m_ours"))
    head = ["", *(f"{c} {w} (מ׳)" for c in ("validation", "סיבוב שלא נראה") for w in ("לפני", "אחרי")),
            "שניות לתמונה, כרטיס מסך", "שניות לתמונה, מעבד בלבד", "משקל (GB)"]
    return ('<h2 id="option">אופציה שנבדקה: המודל שלנו יחד עם מודל מוכן</h2>'
            "<p><b>זה לא המודל הרשמי.</b> המודל שבשימוש נשאר ניסוי 15 לבד, וכל שאר המספרים בדוח הזה הם שלו. "
            "האופציה מתועדת כאן עם התוצאות שלה, ועוד לא הוחלט אם להשתמש בה.</p>"
            '<p>המודל המוכן, <span dir="ltr">Depth Anything 3</span>, לא מכיר את הקמפוס ולא יודע GPS. הוא מקבל את התמונה החדשה יחד עם 9 תמונות האימון שהכי דומות לה, '
            "ואומר איפה עמדה כל מצלמה ביחס לאחרות. המיקומים של תמונות האימון ידועים, ולכן אפשר להניח את התשובה על המפה ולשלב אותה עם המפה של המודל שלנו. "
            f"יש לו שלוש גרסאות, ואת כולן אימנו גם על תמונות האימון שלנו ({tuning}).</p>"
            f"<p>השגיאה הממוצעת במטרים, לפני ואחרי ה-{tuning}:</p>"
            f'<div class="card">{table([wrap(h) for h in head], body, 0)}</div>'
            f"<p>עם שלוש הגרסאות, אחרי ה-{tuning}, השגיאה יורדת ב-{gain[0]} מטר ב-validation וב-{gain[1]} מטר בסיבובים שהמודל לא ראה (טווח של 95%). "
            f"בתוך 10 מטר נמצאות {near[0]} ו-{near[1]} מהתמונות, במקום {near_ours[0]} ו-{near_ours[1]}. "
            "במעבר בין בניינים 33, 34 ו-37 השגיאה דווקא גדלה ב-2 עד 4 מטר. תמונות ה-test לא נמדדו.</p>"
            f"<p>בסיבובים נמדדו כאן רק שלושת הגדולים ({best[1].photos:,} תמונות), כולל הערב של 30.12, ולכן המספר של המודל שלנו לבד שונה מהטבלה הקודמת. "
            'הזמנים נמדדו על כרטיס מסך <span dir="ltr">RTX 4070 Laptop (8 GB)</span> ועל מעבד <span dir="ltr">Intel Core i7-13620H</span>. המשקל הוא של כל הקבצים יחד. '
            'השיטה, הקוד ומה שלא עזר: <span dir="ltr">ready_made/README.md</span> ב-Git.</p>')


def second_check(runs: Path) -> str:
    """The second look for blurry photos: how many were found, and what they change (if it was measured)."""
    split = pd.read_csv(runs / "split.csv").set_index("name")
    decisions = load_decisions()
    if "aside" not in split or not decisions:
        return ""
    made = pd.Series(decisions).reindex(split.index).fillna("fine")
    groups = (("מרוחות או מטושטשות מאוד", "blurry"), ("מטושטשות קצת", "light"), ("תקינות", "fine"))
    body = [[label, *((made[split.aside == a] == k).sum() for a in (False, True)), (made == k).sum()] for label, k in groups]
    out = ("<h2>סינון חוזר לתמונות מטושטשות</h2><p>הסינון הזה נעשה <b>אחרי</b> שנבחר המודל שחזה הכי טוב. הסינון הראשון פספס תמונות לילה מרוחות, "
           "ולכן נבדקו שוב כל התמונות בעין, בלי לראות מה המודל חזה ולאיזה חלק התמונה שייכת. אחר כך כל הניסויים אומנו ונמדדו מחדש. "
           "תמונות שהופרדו לא נמדדות לעולם. ניסויים 13 ו-15 משתמשים בהן, ורק לאימון.</p>"
           f'<div class="card">{table(["מה רואים בתמונה", "בשימוש", "הופרדו", "סך הכול"], body)}</div>')
    if (runs / "blur_check.csv").exists():
        rows = pd.read_csv(runs / "blur_check.csv")
        out += ("<p>מה קורה לשגיאה כשמשנים רק את תמונות האימון (מטרים, ממוצע של 6 אימונים, לפני שהתמונות המרוחות הוצאו מהמדידה):</p>"
                f'<div class="card">{table(list(rows.columns), [[r[0], *(f"{v:.1f}" for v in r[1:])] for r in rows.values.tolist()])}</div>')
    return out


def saved_model(runs: Path, settings: str) -> str:
    """Which model predict_gps uses, and whether it was trained on the same photo list as the results in this report."""
    path = runs / "gps_model.pt"
    if not path.exists():
        return ""
    import torch

    m = torch.load(path, map_location="cpu", weights_only=True)
    fits = "אותן הגדרות ואותה רשימת תמונות כמו בדוח הזה" if m["settings"] == settings else (
        "<b>לא תואם לדוח הזה: הוא אומן על רשימת תמונות או הגדרות אחרות, וצריך לשמור אותו מחדש</b>")
    count = f" אומן על {m['photos']:,} תמונות." if "photos" in m else ""
    return (f'<p>המודל ש-<span dir="ltr">predict_gps</span> משתמש בו: <span dir="ltr">{esc(m["experiment"])}</span> '
            f'(<span dir="ltr">{esc(m["settings"])}</span>), {fits}.{count}</p>')


def build(runs: Path) -> str:
    meta = load_photos(runs)
    rows, settings = load_results(runs)
    older = sorted(rows[rows.run != settings].experiment.unique(), key=number)
    note = f'<p>הניסויים האלה לא אומנו שוב בהרצה האחרונה, והמספרים שלהם הם מהרצה קודמת, על אותן תמונות validation: <span dir="ltr">{esc(", ".join(older))}</span>.</p>' if older else ""
    t = summary(rows)
    old = [e for e in t.index if number(e) < FIRST_NEW]
    new = [e for e in t.index if number(e) >= FIRST_NEW]
    best = {"קודם": old[0]} | ({"חדש": new[0]} if new else {})
    final = best.get("חדש", best["קודם"])
    # Errors are averaged over the seeds; the map shows the predictions of the first seed.
    per_photo = {k: rows[rows.experiment == e].groupby("name").err.mean() for k, e in best.items()}
    a, b = t.loc[best["קודם"]], t.loc[final]
    pct = lambda v: f"{v:.0f}%"  # noqa: E731

    def tile(label, value, before=""):
        return f'<div class="tile"><span>{label}</span><b>{value}</b><span>{before}</span></div>'

    was = (lambda v: f"בקוד הקודם: {v}") if new else (lambda v: "")
    tiles = "".join([
        tile("שגיאה ממוצעת", f"{b['mean']:.1f} מ׳", was(f"{a['mean']:.1f} מ׳")),
        tile("שגיאה חציונית", f"{b['median']:.1f} מ׳", was(f"{a['median']:.1f} מ׳")),
        tile("בתוך 10 מטר", pct(b["in10"]), was(pct(a["in10"]))),
        tile("בתוך 20 מטר", pct(b["in20"]), was(pct(a["in20"])))])

    head = ["ניסוי", "קוד", "ממוצע (מ׳)", "חציון (מ׳)", "אחוזון 90 (מ׳)", "בתוך 5 מ׳", "בתוך 10 מ׳", "בתוך 20 מ׳"]
    body = [[f'<span dir="ltr">{esc(e)}</span>', "חדש" if e in new else "קודם", f"{r['mean']:.1f}", f"{r['median']:.1f}",
             f"{r['p90']:.1f}", pct(r["in5"]), pct(r["in10"]), pct(r["in20"])] for e, r in t.iterrows()]

    val = meta.loc[per_photo["קודם"].index]
    groups = []
    for title, column in (("זמן", "period"), ("אזור", "zone"), ("טלפון", "phone")):
        for g, idx in val.groupby(column).groups.items():
            means = {k: e.loc[idx].mean() for k, e in per_photo.items()}
            line = [title, esc(str(g)), len(idx), *(f"{v:.1f}" for v in means.values())]
            if new:
                line.append(f'<span dir="ltr">{means["חדש"] - means["קודם"]:+.1f}</span>')
            groups.append(line)
    group_head = ["לפי", "קבוצה", "תמונות", *(f"{k} (מ׳)" for k in best), *(["שינוי (מ׳)"] if new else [])]

    order = ["Train", *sorted(f for f in meta.fold.unique() if f.startswith("fold")), "TEST"]
    phones = sorted(meta.phone.unique())
    split = []
    for f in [*order, None]:
        m = meta if f is None else meta[meta.fold == ("TRAIN" if f == "Train" else f)]
        label = {"Train": "Train קבוע", "TEST": "Test (נעול)", None: "סך הכול"}.get(f, f"Validation {f and f[-1]}")
        split.append([label, len(m), f"{100 * len(m) / len(meta):.0f}%", (m.period == "יום").sum(), (m.period == "לילה").sum(),
                      *((m.phone == p).sum() for p in phones)])
    visits = pd.crosstab(meta.visit, meta.phone)
    n_part = meta.part.value_counts()

    first = rows[(rows.experiment == final) & (rows.seed == rows[rows.experiment == final].seed.min())].set_index("name")
    real = real_errors(meta, first).sort_values("err")
    worst, good = real.iloc[::-1][:8], real[:4]
    unknown = len(first) - len(real)
    colors = {"קודם": "--c1", "חדש": "--c2"}
    series = [(colors[k], f"{k}: \u2066{e}\u2069", rows.err[rows.experiment == e].to_numpy()) for k, e in best.items()]
    legend = key([(c, n) for c, n, _ in series])
    kinds = key([("--c1", "קוד קודם (ניסויים 1–7)")] + ([("--c2", f"קוד חדש (ניסוי {FIRST_NEW} ומעלה)")] if new else []))
    test_note = ""
    if (runs / "FINAL_TEST.json").exists():
        s = json.loads((runs / "FINAL_TEST.json").read_text())["summary"]
        test_note = f"<p>ה-test הסופי כבר הורץ: {esc(s['experiment'])}, שגיאה ממוצעת {s['mean']} מ׳ על {s['photos']} תמונות.</p>"

    return f"""<!DOCTYPE html><html lang="he" dir="rtl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>דוח תוצאות: מיקום לפי תמונה</title><style>{CSS}</style></head><body><main>
<h1>דוח תוצאות: מיקום לפי תמונה</h1>
<p>{time.strftime("%d.%m.%Y %H:%M")} · {len(meta):,} תמונות · נמדד על {len(val)} תמונות validation · השיטה הטובה ביותר: <span dir="ltr">{esc(final)}</span></p>
<div class="tiles">{tiles}</div>
<p style="margin-top:10px">השגיאה היא המרחק במטרים בין המיקום שהמודל חזה למיקום שרשום בתמונה. נמוך יותר = טוב יותר. ה-test נעול ולא נמדד כאן.</p>{test_note}{saved_model(runs, settings)}
<h2>כל השיטות</h2>{note}<div class="card">{kinds}{bars(t)}</div><div class="card">{table(head, body, 0)}</div>
<h2>כמה תמונות מאותרות בתוך כל מרחק</h2><p>ככל שהקו עולה מהר יותר, המודל מדויק יותר.</p><div class="card">{legend}{curve(series)}</div>
<h2>איפה המודל חזק וחלש</h2><p>שגיאה ממוצעת של השיטה הטובה ביותר. בקבוצות עם מעט תמונות המספר פחות אמין.</p><div class="card">{table(group_head, groups)}</div>
{unseen_visits(runs, settings)}
{ready_made_option()}
{second_check(runs)}
<h2>איך הנתונים חולקו</h2>
<p>{'שני הקודים משתמשים בדיוק באותה חלוקה, ולכן ההשוואה ביניהם הוגנת. ' if new else ''}תמונות מאותו סיבוב (תאריך + יום/לילה) באותו ריבוע של 15 מטר תמיד נשארות יחד. ארבעת חלקי ה-validation מתחלפים: בכל פעם אחד נמדד, והאחרים מצטרפים ל-train.
תמונות מאותו סיבוב במרחק של פחות מ-5 מטר מהתמונות הנמדדות יוצאות מה-train.
מניסוי 9 והלאה יוצאות מה-train גם תמונות שהטלפון רשם בהן מיקום ישן (יותר מ-5 שניות). בניסוי 15 חלק מהן חוזרות עם מיקום מתוקן, ותמונות שה-GPS שלהן קפץ יוצאות. הוא לומד גם מתמונות מטושטשות שהמיקום שלהן נכון, והן לא מופיעות בטבלאות ובמפה. ב-validation וב-test כולן נשארות, עם המיקום הרשום. במפה, עיגול ריק = ידוע שהמיקום הרשום בתמונה שגוי.</p>
<div class="card">{table(["קבוצה", "תמונות", "אחוז", "יום", "לילה", *map(esc, phones)], split)}</div>
<div class="card">{key([("--c1", f"Train ({n_part.get('Train', 0)})"), ("--c2", f"Validation ({n_part.get('Validation', 0)})"), ("--c3", f"Test ({n_part.get('Test', 0)})")])}{split_map(meta)}</div>
<p>תמונות לפי סיבוב צילום וטלפון:</p>
<div class="card">{table(["סיבוב", *map(esc, phones)], [[f'<span dir="ltr">{esc(v)}</span>', *r] for v, r in zip(visits.index, visits.values.tolist())])}</div>
<h2>מיקום רשום מול מיקום חזוי</h2><p>כל קו מחבר תמונת validation אחת למקום שהמודל חזה. קו ארוך = טעות גדולה. קו מקווקו ועיגול ריק = ידוע שהמיקום הרשום בתמונה שגוי.</p>
<div class="card">{key([("--c1", "מיקום רשום"), ("--c2", "מיקום חזוי")])}{error_map(meta, first)}</div>
<h2>הטעויות הגדולות ביותר</h2>
<p>אם המיקום הרשום בתמונה שגוי, המרחק נמדד מהמיקום המתוקן.{f" {unknown} תמונות שהמיקום הנכון שלהן לא ידוע לא מופיעות כאן." if unknown else ""}</p>
<div class="card">{gallery(runs, meta, worst)}</div>
<h2>התחזיות המדויקות ביותר</h2><div class="card">{gallery(runs, meta, good)}</div>
<p>הגדרות ההרצה: <span dir="ltr">{esc(settings)}</span>. הדוח כולל תמונות ומיקומים של הצוות, ולכן אין לפרסם אותו.</p>
</main><div id="tip"></div><script>{JS}</script></body></html>"""


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path(os.environ.get("GPS_LOCAL", Path.home() / "GPS_local")),
                    help="folder that holds GPS_runs")
    runs = ap.parse_args(argv).data.resolve() / "GPS_runs"
    out = runs / "results_report.html"
    out.write_text(build(runs), encoding="utf-8")
    print("Report:", out)


if __name__ == "__main__":
    main()
