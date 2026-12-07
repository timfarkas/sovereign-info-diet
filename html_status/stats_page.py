#!/usr/bin/env python3
"""Turns the run history in `stats_store` into two static HTML status pages.

Rendering is opt-in -- see `enabled()` below. On a box with HTML_SERVE_DIR set
to /home/kyro/html_serve, that means e.g.:

    https://kyro.tail97c84e.ts.net:8080/ai-digest/       -- the nightly digest
    https://kyro.tail97c84e.ts.net:8080/recommender/     -- the shortlist recommender

Every rendered number comes out of the recorded rows, so the page can be
rebuilt from history at any time without running either job:

    .venv-rec/bin/python -m html_status.stats_page

Design notes worth keeping:

* **Dark only, on purpose.** One reader, on a VPN, who likes dark. The three
  series colours (`#3987e5 #d95926 #199e70`) are the reference palette's first
  three dark steps and were run through the skill's validator against this
  surface at `--pairs all`: every check passes, worst CVD dE 9.4, worst
  normal-vision dE 20.9. Do not add a fourth series without re-validating --
  slot four is yellow and it collides with orange.
* **No JavaScript, no CDN.** Hover detail rides on SVG `<title>`, which every
  browser renders natively, so the page works from a cold cache on a VPN with
  no egress. Every chart is also backed by a `<details>` table, which is both
  the accessibility fallback and the thing you actually want when a number
  looks wrong.
* **Missing is not zero.** A metric a run did not record renders as a dash. A
  status page that silently prints 0 for "we never measured this" is worse
  than no status page.
"""

import html
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import config, stats_store

# -- palette (validated dark steps -- see module docstring) -------------------
SURFACE = "#1a1a19"
SURFACE_2 = "#232322"
LINE = "#3a3a37"
TEXT = "#ffffff"
TEXT_2 = "#c3c2b7"
TEXT_3 = "#8a897f"
SERIES = ["#3987e5", "#d95926", "#199e70"]
GOOD, WARN, BAD = "#199e70", "#c98500", "#e66767"

CSS = f"""
:root {{ color-scheme: dark; }}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; padding: 2rem 1.5rem 5rem; background: {SURFACE}; color: {TEXT};
  font: 15px/1.55 ui-monospace, "SF Mono", "JetBrains Mono", Menlo, monospace;
}}
.wrap {{ max-width: 1040px; margin: 0 auto; }}
a {{ color: {SERIES[0]}; text-decoration: none; }}
a:hover {{ text-decoration: underline; }}
h1 {{ font-size: 1.5rem; margin: 0 0 .2rem; letter-spacing: -.01em; }}
h2 {{
  font-size: .8rem; text-transform: uppercase; letter-spacing: .14em;
  color: {TEXT_3}; margin: 2.6rem 0 .9rem; font-weight: 600;
}}
h3 {{ font-size: .95rem; margin: 0 0 .15rem; font-weight: 600; }}
.sub {{ color: {TEXT_3}; font-size: .8rem; margin: 0 0 .3rem; }}
.head {{ display: flex; flex-wrap: wrap; gap: .8rem; align-items: baseline;
        justify-content: space-between; border-bottom: 1px solid {LINE};
        padding-bottom: 1rem; }}
.pill {{ display: inline-block; padding: .18rem .6rem; border-radius: 999px;
        font-size: .72rem; letter-spacing: .08em; text-transform: uppercase;
        border: 1px solid currentColor; }}
.tiles {{ display: grid; gap: .7rem; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); }}
.tile {{ background: {SURFACE_2}; border: 1px solid {LINE}; border-radius: 6px; padding: .8rem .9rem; }}
.tile .k {{ font-size: .7rem; text-transform: uppercase; letter-spacing: .1em; color: {TEXT_3}; }}
.tile .v {{ font-size: 1.7rem; line-height: 1.15; margin-top: .25rem; font-variant-numeric: tabular-nums; }}
.tile .n {{ font-size: .75rem; color: {TEXT_2}; margin-top: .2rem; }}
.card {{ background: {SURFACE_2}; border: 1px solid {LINE}; border-radius: 6px;
        padding: 1rem 1.1rem; margin-bottom: .8rem; }}
table {{ width: 100%; border-collapse: collapse; font-size: .82rem; }}
th, td {{ text-align: left; padding: .4rem .55rem; border-bottom: 1px solid {LINE};
         vertical-align: top; }}
th {{ color: {TEXT_3}; font-weight: 600; font-size: .7rem; text-transform: uppercase;
     letter-spacing: .08em; }}
td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
tr:last-child td {{ border-bottom: none; }}
details {{ margin-top: .7rem; }}
summary {{ cursor: pointer; color: {TEXT_3}; font-size: .75rem; letter-spacing: .06em;
          text-transform: uppercase; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 1rem; font-size: .78rem;
          color: {TEXT_2}; margin: .1rem 0 .5rem; }}
.swatch {{ display: inline-block; width: 10px; height: 10px; border-radius: 2px;
          margin-right: .35rem; vertical-align: baseline; }}
.muted {{ color: {TEXT_3}; }}
.why {{ color: {TEXT_2}; font-size: .78rem; }}
.warnbox {{ border-left: 3px solid {WARN}; padding: .6rem .9rem; background: {SURFACE_2};
           border-radius: 0 6px 6px 0; margin-bottom: .8rem; font-size: .85rem; }}
footer {{ margin-top: 3rem; padding-top: 1rem; border-top: 1px solid {LINE};
         color: {TEXT_3}; font-size: .75rem; }}
svg {{ display: block; width: 100%; height: auto; overflow: visible; }}
.post {{ border-left: 2px solid {LINE}; padding: .35rem 0 .35rem .7rem;
        margin: .5rem 0; font-size: .82rem; }}
.post .why {{ font-size: .75rem; }}
.promptblock {{ white-space: pre-wrap; word-break: break-word; font-size: .78rem;
               color: {TEXT_2}; max-height: 440px; overflow-y: auto; margin: .5rem 0 0;
               border-top: 1px solid {LINE}; padding-top: .6rem; }}
"""


# -- formatting ---------------------------------------------------------------

DASH = '<span class="muted">--</span>'


def esc(value):
    return html.escape(str(value), quote=True)


def num(value, digits=0, suffix=""):
    """Numbers render as numbers; a missing measurement renders as a dash."""
    if value is None:
        return DASH
    return f"{value:,.{digits}f}{suffix}"


def pct(value, digits=1):
    return DASH if value is None else f"{value * 100:.{digits}f}%"


def parse_time(stamp):
    if not stamp:
        return None
    try:
        parsed = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def ago(stamp, now=None):
    when = parse_time(stamp)
    if not when:
        return "never"
    delta = (now or datetime.now(timezone.utc)) - when
    hours = delta.total_seconds() / 3600
    if hours < 1:
        return f"{delta.total_seconds() / 60:.0f} min ago"
    if hours < 48:
        return f"{hours:.1f} h ago"
    return f"{hours / 24:.1f} days ago"


def day(stamp):
    when = parse_time(stamp)
    return when.strftime("%m-%d") if when else "?"


def get(row, *path, default=None):
    """Nested lookup that tolerates rows written by an older version."""
    node = row
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node if node is not None else default


# -- components ---------------------------------------------------------------

def pill(text, color):
    return f'<span class="pill" style="color:{color}">{esc(text)}</span>'


def tile(key, value, note=""):
    note_html = f'<div class="n">{note}</div>' if note else ""
    return (f'<div class="tile"><div class="k">{esc(key)}</div>'
            f'<div class="v">{value}</div>{note_html}</div>')


def tiles(items):
    return '<div class="tiles">' + "".join(items) + "</div>"


def table(headers, rows, aligns=None):
    """headers: [str]; rows: [[html, ...]]; aligns: 'l'/'n' per column."""
    if not rows:
        return '<p class="muted">nothing recorded yet.</p>'
    aligns = aligns or ["l"] * len(headers)
    # a key/value table has no headers worth showing; an empty header row is
    # just a stray rule across the card
    head = "" if not any(headers) else "<thead><tr>" + "".join(
        f'<th class="{"num" if a == "n" else ""}">{esc(h)}</th>'
        for h, a in zip(headers, aligns)
    ) + "</tr></thead>"
    body = ""
    for row in rows:
        body += "<tr>" + "".join(
            f'<td class="{"num" if a == "n" else ""}">{cell}</td>'
            for cell, a in zip(row, aligns)
        ) + "</tr>"
    return f"<table>{head}<tbody>{body}</tbody></table>"


def details(label, body):
    return f"<details><summary>{esc(label)}</summary>{body}</details>"


def legend(names):
    if len(names) < 2:      # one series needs no legend -- the title names it
        return ""
    return '<div class="legend">' + "".join(
        f'<span><span class="swatch" style="background:{SERIES[i % len(SERIES)]}"></span>'
        f'{esc(n)}</span>' for i, n in enumerate(names)
    ) + "</div>"


def line_chart(labels, series, fmt=lambda v: f"{v:,.2f}", height=190):
    """Multi-series line chart. series: [(name, [value|None, ...])].

    Values are plotted against run index, not against calendar time -- these
    are nightly jobs, and a missed night should show as a gap in the sequence
    of runs rather than being silently interpolated over.
    """
    series = [s for s in series if any(v is not None for v in s[1])]
    if not labels or not series:
        return '<p class="muted">not enough runs yet to plot.</p>'
    flat = [v for _, values in series for v in values if v is not None]
    lo, hi = min(flat), max(flat)
    if hi == lo:
        lo, hi = lo - max(abs(lo) * 0.1, 0.5), hi + max(abs(hi) * 0.1, 0.5)
    pad = (hi - lo) * 0.12
    lo, hi = lo - pad, hi + pad
    w, h, ml, mr, mt, mb = 760, height, 52, 58, 12, 26
    plot_w, plot_h = w - ml - mr, h - mt - mb

    def x_at(i):
        return ml + (plot_w if len(labels) == 1 else plot_w * i / (len(labels) - 1))

    def y_at(v):
        return mt + plot_h * (1 - (v - lo) / (hi - lo))

    out = [f'<svg viewBox="0 0 {w} {h}" role="img">']
    for frac in (0, 0.25, 0.5, 0.75, 1):
        value = hi - (hi - lo) * frac
        y = mt + plot_h * frac
        out.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml + plot_w}" y2="{y:.1f}" '
                   f'stroke="{LINE}" stroke-width="1"/>')
        out.append(f'<text x="{ml - 8}" y="{y + 4:.1f}" text-anchor="end" '
                   f'font-size="10" fill="{TEXT_3}">{esc(fmt(value))}</text>')
    step = max(1, len(labels) // 9)
    for i, label in enumerate(labels):
        if i % step == 0 or i == len(labels) - 1:
            out.append(f'<text x="{x_at(i):.1f}" y="{h - 8}" text-anchor="middle" '
                       f'font-size="10" fill="{TEXT_3}">{esc(label)}</text>')

    for si, (name, values) in enumerate(series):
        color = SERIES[si % len(SERIES)]
        run, runs = [], []
        for i, v in enumerate(values):
            if v is None:
                if run:
                    runs.append(run)
                run = []
            else:
                run.append((x_at(i), y_at(v)))
        if run:
            runs.append(run)
        for segment in runs:
            if len(segment) > 1:
                path = " ".join(f"{'M' if k == 0 else 'L'}{x:.1f},{y:.1f}"
                                for k, (x, y) in enumerate(segment))
                out.append(f'<path d="{path}" fill="none" stroke="{color}" '
                           f'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
            elif segment:
                x, y = segment[0]
                out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color}"/>')
        # generous invisible hit targets: this is the hover layer, no JS needed
        for i, v in enumerate(values):
            if v is None:
                continue
            out.append(
                f'<circle cx="{x_at(i):.1f}" cy="{y_at(v):.1f}" r="9" fill="transparent">'
                f'<title>{esc(name)} - {esc(labels[i])}: {esc(fmt(v))}</title></circle>'
            )
        last = next((i for i in range(len(values) - 1, -1, -1) if values[i] is not None), None)
        if last is not None and len(series) <= 3:   # direct label, not a number on every point
            out.append(f'<text x="{x_at(last) + 8:.1f}" y="{y_at(values[last]) + 4:.1f}" '
                       f'font-size="10" fill="{TEXT_2}">{esc(fmt(values[last]))}</text>')
    out.append("</svg>")

    rows = [[esc(labels[i])] + [num_or_dash(values[i], fmt) for _, values in series]
            for i in range(len(labels))]
    grid = table(["run"] + [n for n, _ in series], rows, ["l"] + ["n"] * len(series))
    return legend([n for n, _ in series]) + "".join(out) + details("data", grid)


def num_or_dash(value, fmt):
    return DASH if value is None else esc(fmt(value))


def bar_chart(items, total_label="", fmt=lambda v: f"{v:,.0f}", log=False,
              bodies=None):
    """Horizontal bars for one categorical series. items: [(label, value)].

    `log=True` scales bar length by log10(1+v). Use it only where the series
    really does span orders of magnitude -- a long tail of accounts with one
    post each against a head with forty. The number printed at the end of every
    bar is always the true value, and the table view carries them all, so the
    scale changes the picture and never the figures.

    `bodies` is {label: html}; when given, each row becomes expandable and that
    html is what you get when you open it.
    """
    items = [(k, v) for k, v in items if v is not None]
    if not items:
        return '<p class="muted">nothing recorded.</p>'
    scale = (lambda v: math.log10(1 + max(v, 0))) if log else (lambda v: max(v, 0))
    top = max(scale(v) for _, v in items) or 1
    row_h, label_w, bar_w = 22, 210, 470
    h = row_h * len(items) + 6
    out = [f'<svg viewBox="0 0 {label_w + bar_w + 60} {h}" role="img">']
    for i, (label, value) in enumerate(items):
        y = i * row_h + 4
        width = max(2.0, bar_w * scale(value) / top)
        out.append(f'<text x="0" y="{y + 12}" font-size="11" fill="{TEXT_2}">'
                   f'{esc(label[:34])}</text>')
        out.append(f'<rect x="{label_w}" y="{y + 3}" width="{width:.1f}" height="13" '
                   f'rx="4" fill="{SERIES[0]}">'
                   f'<title>{esc(label)}: {esc(fmt(value))}{esc(total_label)}</title></rect>')
        out.append(f'<text x="{label_w + width + 8:.1f}" y="{y + 14}" font-size="11" '
                   f'fill="{TEXT_2}">{esc(fmt(value))}</text>')
    out.append("</svg>")
    grid = table(["item", "n"], [[esc(k), esc(fmt(v))] for k, v in items], ["l", "n"])
    note = ('<p class="sub">bar length is log10(1+n); the number on each bar is '
            'the real count</p>' if log else "")
    drill = ""
    if bodies:
        drill = "".join(
            details(f"{label} ({fmt(value)})", bodies[label])
            for label, value in items if bodies.get(label)
        )
    return note + "".join(out) + drill + details("data", grid)


def contribution_chart(contributions, labels=None):
    """Diverging bars: what pushed this document's log-odds up or down.

    Blue right / red left with a neutral zero line -- the documented diverging
    pair. Units are log-odds against the average document, and because the model
    is linear they are exact rather than indicative: they sum to the score.
    """
    items = [(k, v) for k, v in contributions.items() if v is not None]
    if not items:
        return ""
    labels = labels or {}
    span = max(abs(v) for _, v in items) or 1.0
    row_h, label_w, half = 24, 150, 190
    w, h = label_w + 2 * half + 70, row_h * len(items) + 8
    mid = label_w + half
    out = [f'<svg viewBox="0 0 {w} {h}" role="img">']
    out.append(f'<line x1="{mid}" y1="0" x2="{mid}" y2="{h - 6}" '
               f'stroke="{TEXT_3}" stroke-width="1"/>')
    for i, (key, value) in enumerate(items):
        y = i * row_h + 5
        length = max(2.0, half * abs(value) / span)
        x = mid if value >= 0 else mid - length
        colour = SERIES[0] if value >= 0 else BAD
        out.append(f'<text x="0" y="{y + 12}" font-size="11" fill="{TEXT_2}">'
                   f'{esc(labels.get(key, key))}</text>')
        out.append(f'<rect x="{x:.1f}" y="{y + 3}" width="{length:.1f}" height="13" '
                   f'rx="4" fill="{colour}">'
                   f'<title>{esc(key)}: {value:+.3f} log-odds</title></rect>')
        anchor_x = mid + length + 8 if value >= 0 else mid - length - 8
        align = "start" if value >= 0 else "end"
        out.append(f'<text x="{anchor_x:.1f}" y="{y + 14}" font-size="11" '
                   f'text-anchor="{align}" fill="{TEXT_2}">{value:+.2f}</text>')
    out.append("</svg>")
    return "".join(out)


CONTRIBUTION_LABELS = {
    "topic": "topic (what it is about)",
    "length": "length (log words)",
    "format": "format (article/rss/email/...)",
    "publication": "publication",
    "age": "age (days since it arrived)",
}

EVIDENCE_LABELS = {
    "rated": "you rated it", "favorited": "you favourited it",
    "read": "you read it", "opened": "you opened it",
    "passed": "shown and skipped", "ignored": "went stale unopened",
    "rated_good": "you rated it good", "rated_bad": "you rated it bad",
    "saved": "you saved it", "bounced": "opened, not read",
}


def why_this_score(attr):
    """The expandable explanation behind one pick's score."""
    if not attr:
        return ""
    contributions = attr.get("contributions") or {}
    base_p = attr.get("baseline_probability")
    final_p = attr.get("probability")
    labels = dict(CONTRIBUTION_LABELS)
    if "publication" in contributions:
        labels["publication"] = f'publication ({attr.get("publication") or "other"})'
    body = (
        f'<p class="why">The average document in your library scores '
        f'<strong>{pct(base_p, 2)}</strong>. These {len(contributions)} terms take it to '
        f'<strong>{pct(final_p, 2)}</strong>. Bars are log-odds and they add up '
        f'exactly -- the model is linear, so this is the score, not an '
        f'approximation of it.</p>'
        + contribution_chart(contributions, labels)
    )
    for side, heading in (("like", "closest things you engaged with"),
                          ("unlike", "closest things you did not")):
        hits = attr.get(side) or []
        if not hits:
            continue
        body += f'<p class="sub" style="margin-top:.7rem">{heading}</p>'
        body += table(["", "cos", "why it is labelled that way"], [
            [esc(h.get("title") or h.get("id")), num(h.get("similarity"), 2),
             esc(EVIDENCE_LABELS.get(h.get("reason"), h.get("reason") or "?"))]
            for h in hits], ["l", "n", "l"])
    body += ('<p class="why" style="margin-top:.7rem">The topic term is a single '
             'number because the encoder is frozen and its 384 dimensions have no '
             'individual meaning -- a bar per dimension would be 384 bars of noise. '
             'The nearest-neighbour lists above are the readable form of that term: '
             'what this looks like among things you have already judged.</p>')
    fmt = (contributions.get("format") or 0)
    if abs(fmt) > abs(contributions.get("topic") or 0):
        body += ('<p class="why"><strong>Format is outweighing topic on this one.</strong> '
                 'The category one-hots track where a document lives -- the fresh feed '
                 'is mostly <code>rss</code>, the backlog mostly <code>article</code> -- '
                 'and location correlates with the label, so a large format term means '
                 'the score is being driven by what kind of thing it is rather than what '
                 'it is about. That is the known reason scores do not compare across '
                 'the two pools.</p>')
    if base_p is not None and base_p > 0.4:
        body += (f'<p class="why">The {pct(base_p, 1)} baseline is not the real base '
                 'rate -- roughly one document in eight is a positive. The head is '
                 'fitted with <code>class_weight="balanced"</code>, so its probabilities '
                 'are calibrated to a balanced prior. Compare scores to each other, '
                 'never read one as a probability that you will read the thing.</p>')
    return details("why this score", body)


# -- drill-down: the posts themselves -----------------------------------------
#
# Rendered straight off the dumps each run already writes to extracts/, whose
# paths the run row records. That keeps the history rows small -- 2,230 tweets
# in every row would be ~90 MB of jsonl after six months -- and means the page
# and the digest are reading literally the same bytes.

def load_dump(path):
    """A recorded source dump, or None if it has been cleaned up since.

    `path` is expected absolute -- the caller (digest/llm_summarizer.py) runs
    with cwd=digest/ and resolves it before recording, since html_status/ lives
    a level up and has no way to know which job's folder a relative path was
    written from. A relative path is still accepted, resolved against the
    current process's cwd, purely as a defensive fallback.
    """
    if not path:
        return None
    f = Path(path)
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


BARE_URL = re.compile(r'https?://\S+')


def scrub_platform_urls(text):
    """Drop bare x.com/t.co/reddit links out of quoted post text.

    They are unclickable here, but they are still a dead address on his devices
    and still a nudge back toward the platform. The expanded destinations are
    carried separately in each post's external links, so nothing is lost.
    """
    return BARE_URL.sub(lambda m: "" if _is_blocked_link(m.group(0)) else m.group(0),
                        text or "")


def clip(text, limit):
    text = scrub_platform_urls(text).strip()
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text if len(text) <= limit else text[:limit].rstrip() + "..."


# Duplicated from digest/x_scraper.py's is_blocked_link/BLOCKED_LINK_DOMAINS
# rather than imported: html_status/ is shared by both jobs and deliberately
# has no path into either one's folder, and this is small and dependency-free
# enough that keeping two copies in sync beats reaching across the boundary.
_BLOCKED_LINK_DOMAINS = (
    "x.com", "twitter.com", "t.co", "mobile.twitter.com",
    "reddit.com", "redd.it", "redditmedia.com",
)


def _is_blocked_link(url):
    if not url:
        return True
    host = url.split("//", 1)[-1].split("/", 1)[0].split("@")[-1].split(":")[0].lower()
    host = host[4:] if host.startswith("www.") else host
    return any(host == d or host.endswith("." + d) for d in _BLOCKED_LINK_DOMAINS)


def external_links(urls):
    """Only links that leave the walled platforms -- the rest are dead to him."""
    keep = [u for u in (urls or []) if not _is_blocked_link(u)]
    if not keep:
        return ""
    return " ".join(f'<a href="{esc(u)}">{esc(u.split("//")[-1][:60])}</a>'
                    for u in keep[:3])


def tweet_bodies(tweets):
    """{handle: html} -- every post that account contributed, busiest first."""
    by_handle = {}
    for tweet in tweets or []:
        by_handle.setdefault(tweet.get("handle"), []).append(tweet)
    bodies = {}
    for handle, items in by_handle.items():
        items.sort(key=lambda t: (t.get("likes") or 0) + (t.get("retweets") or 0),
                   reverse=True)
        rows = ""
        for t in items:
            links = external_links(t.get("external_links"))
            quoted = (f'<div class="why">quoting: {esc(clip(t.get("quoted_text"), 220))}</div>'
                      if t.get("quoted_text") else "")
            rows += (
                f'<div class="post"><div class="why">'
                f'{num(t.get("likes"))} likes &middot; {num(t.get("retweets"))} RT '
                f'&middot; {esc(str(t.get("created_at") or "")[:16])}</div>'
                f'<div>{esc(clip(t.get("text"), 800))}</div>{quoted}'
                + (f'<div class="why">{links}</div>' if links else "")
                + '</div>'
            )
        bodies[handle] = rows
    return bodies


def reddit_bodies(posts):
    """{subreddit: html} -- the posts, their scores and their top comment."""
    by_sub = {}
    for post in posts or []:
        by_sub.setdefault(post.get("subreddit"), []).append(post)
    bodies = {}
    for sub, items in by_sub.items():
        items.sort(key=lambda p: -(p.get("score") or 0))
        rows = ""
        for p in items:
            link = external_links([p["url"]] if p.get("url") else [])
            comments = p.get("comments") or []
            top = max(comments, key=lambda c: c.get("score") or 0) if comments else None
            rows += (
                f'<div class="post"><div><strong>{esc(clip(p.get("title"), 200))}</strong></div>'
                f'<div class="why">{num(p.get("score"))} pts &middot; '
                f'{len(comments)} top-level comments</div>'
                + (f'<div class="why">{link}</div>' if link else "")
                + (f'<div class="why">{esc(clip(p.get("selftext"), 600))}</div>'
                   if p.get("selftext") else "")
                + (f'<div class="why">top comment [{num(top.get("score"))}]: '
                   f'{esc(clip(top.get("body"), 300))}</div>' if top else "")
                + '</div>'
            )
        bodies[sub] = rows
    return bodies


def page(title, subtitle, status, body, other):
    """Shell shared by every page.

    `other` is (href, label) or a list of them -- there used to be exactly two
    pages that pointed at each other, and there are now one per digest topic
    plus the recommender.
    """
    if other and isinstance(other[0], str):
        other = [other]
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!DOCTYPE html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title>
<style>{CSS}</style>
</head><body><div class="wrap">
<div class="head">
  <div><h1>{esc(title)}</h1><p class="sub">{subtitle}</p></div>
  <div>{status}</div>
</div>
{body}
<footer>
  rendered {esc(generated)} &middot; {" &middot; ".join(
      f'<a href="{esc(href)}">{esc(label)}</a>' for href, label in other)}
  &middot; <a href="../">all pages</a><br>
  source: <code>html_status/stats_page.py</code>, history in
  <code>data/run_stats/*.jsonl</code>. Rebuild any time with
  <code>python -m html_status.stats_page</code>.
</footer>
</div></body></html>
"""


# -- digest page --------------------------------------------------------------

def digest_nav(topic_key):
    """Links to every OTHER digest page, plus the recommender.

    Built from what has history on disk, so a page added tonight is linked from
    the others the next time they render.
    """
    links = []
    for key in config.digest_topic_keys():
        if key == topic_key:
            continue
        label = "AI digest" if key == "ai" else f"{key} digest"
        links.append((f"../{config.digest_page(key)}/", label))
    links.append(("../recommender/", "recommender status"))
    return links


def digest_title(rows, topic_key):
    """Page title. Taken from the last row's own topic block where there is one.

    Rows written before topics existed have no `topic` key at all, and they are
    all AI-digest rows -- hence the fallback.
    """
    name = get(rows[-1] if rows else {}, "topic", "name")
    if topic_key == "ai":
        return "AI digest"
    return f"{name} digest" if name else f"{topic_key} digest"

def render_digest(rows, topic_key="ai"):
    if not rows:
        return page(digest_title(rows, topic_key), "no run recorded yet",
                    pill("unknown", TEXT_3),
                    '<p class="muted">The pipeline has not written a stats row yet. '
                    'It will after its next 01:00 UTC run.</p>',
                    digest_nav(topic_key))
    last = rows[-1]
    recent = rows[-30:]
    labels = [day(r.get("run_at") or r.get("recorded_at")) for r in recent]

    reddit_n = get(last, "reddit", "total")
    x_n = get(last, "x", "total")
    cost = get(last, "llm", "cost_usd")
    ceiling = get(last, "llm", "ceiling")
    read_pages = get(last, "links", "read")
    walled = get(last, "links", "walled")

    problems = list(get(last, "problems", default=[]))
    if not last.get("ok", True):
        problems.append("the summarizer leg did not produce a digest")
    status = (pill("healthy", GOOD) if not problems
              else pill("needs a look", WARN))

    warn_html = ""
    if problems:
        warn_html = ('<div class="warnbox"><strong>Flagged this run</strong><ul>'
                     + "".join(f"<li>{esc(p)}</li>" for p in problems) + "</ul></div>")

    over = cost is not None and ceiling is not None and cost > ceiling
    spend = get(last, "x", "spend", default={}) or {}
    x_usd = spend.get("usd")
    total_usd = None if cost is None and x_usd is None else (cost or 0) + (x_usd or 0)
    head_tiles = tiles([
        tile("posts analyzed",
             num((reddit_n or 0) + (x_n or 0) + (get(last, "feeds", "total") or 0)),
             (f'{num(get(last, "feeds", "total"))} feed &middot; ' if last.get("feeds")
              else "") + f"{num(x_n)} X &middot; {num(reddit_n)} reddit"),
        tile("cost per digest", DASH if total_usd is None else f"${total_usd:.4f}",
             (f'{"$%.4f" % cost if cost is not None else "?"} llm + '
              f'{"$%.4f" % x_usd if x_usd is not None else "?"} twitterapi')),
        tile("pages read", num(read_pages),
             f"{num(walled)} walled but linked"),
        tile("prompt", num(get(last, "llm", "prompt_chars"), suffix=" ch"),
             f'{num(get(last, "llm", "input_tokens"))} input tokens'),
        tile("last run", esc(ago(last.get("run_at"))),
             esc((last.get("run_at") or "")[:16].replace("T", " "))),
    ])

    # -- prompt and cross-run memory, exactly as they stood after the last run
    # Read off the recorded row, not by importing digest/prompts.py or
    # digest/state_notes.py -- html_status/ is deliberately independent of
    # digest/'s own modules, environment and dependencies (see this package's
    # config.py), so the job records its current prompt/state into the row
    # itself rather than this renderer reaching across the package boundary.
    # Absent (None) means an older row that predates this field; the empty-state
    # placeholder strings state_notes.py itself returns are a real answer, not
    # missing data, so they still render.
    prompt_text = get(last, "topic", "prompt")
    notes_text = get(last, "topic", "state_notes")
    longrunning_text = get(last, "topic", "longrunning")
    memory = ""
    if prompt_text is not None or notes_text is not None or longrunning_text is not None:
        memory = (
            '<h2>prompt &amp; memory</h2><div class="card">'
            '<p class="sub">Read-only. The prompt is tested, git-reviewed source in '
            '<code>digest/prompts.py</code> -- change it there, through a PR, same as '
            'any other code. The notes and board below are freeform runtime state the '
            'pipeline writes to itself every run; editing those carries no such review '
            'requirement.</p>'
        )
        if prompt_text is not None:
            memory += details("current prompt for this topic",
                              f'<pre class="promptblock">{esc(prompt_text)}</pre>')
        if notes_text is not None:
            memory += details("rolling notes (last 5 runs, oldest first)",
                              f'<pre class="promptblock">{esc(notes_text)}</pre>')
        if longrunning_text is not None:
            memory += details("long-running observations board",
                              f'<pre class="promptblock">{esc(longrunning_text)}</pre>')
        memory += '</div>'

    # -- subscribed feeds and newsletters
    # Absent entirely on rows written before the feed leg existed, and on the AI
    # topic which deliberately takes no feed items. Absent is not zero, so the
    # whole section disappears rather than rendering an empty one.
    feed_block = last.get("feeds")
    feeds = ""
    if feed_block:
        fh = feed_block.get("health") or {}
        rw = fh.get("readwise") or {}
        direct = fh.get("direct") or {}
        dropped = fh.get("dropped") or {}
        failed = direct.get("feeds_failed") or {}
        by_feed = sorted((feed_block.get("by_feed") or {}).items(),
                         key=lambda kv: -kv[1])[:40]
        by_source = feed_block.get("by_source") or {}
        feeds = (
            '<h2>subscribed feeds</h2><div class="card">'
            f'<p class="sub">{num(feed_block.get("total"))} articles reached the '
            f'model, {num(feed_block.get("with_link"))} of them with a fetchable '
            f'link. Two independent paths feed this: Readwise Reader for what he '
            f'subscribes to, and a direct RSS fetch for the per-topic feeds in '
            f'<code>digest/topics.py</code>. Neither is a fallback for the other.</p>'
            + table(["path", "status", "items"], [
                ["readwise reader", esc(str(rw.get("status", "?"))),
                 num(rw.get("items"))],
                ["direct rss", esc(str(direct.get("status", "?")))
                 + (f' <span style="color:{WARN}">({len(failed)} of '
                    f'{num(direct.get("feeds_configured"))} feeds failed)</span>'
                    if failed else ""),
                 num(direct.get("items"))],
                ["<strong>reaching this topic</strong>", "",
                 f'<strong>{num(feed_block.get("total"))}</strong>'],
            ], ["l", "l", "n"])
            + (f'<p class="why">Dropped at ingest: '
               f'{num(dropped.get("self_digests"))} of our own digests forwarded '
               f'back into the feed, {num(dropped.get("out_of_window"))} outside '
               f'the window, {num(dropped.get("duplicates"))} duplicates across '
               f'the two paths.</p>' if dropped else "")
            + (f'<p class="why">Reached here as: '
               + ", ".join(f"{num(v)} via {esc(k)}" for k, v in by_source.items())
               + ".</p>" if by_source else "")
            + ('<p class="sub" style="margin-top:.8rem">publications contributing '
               f'to this run -- top {len(by_feed)} of '
               f'{len(feed_block.get("by_feed") or {})}.</p>'
               + bar_chart(by_feed, " articles", log=True) if by_feed else "")
            + ('<div class="warnbox" style="margin-top:.8rem"><strong>feeds that '
               'failed to fetch</strong><ul>'
               + "".join(f"<li>{esc(u)} &mdash; {esc(e)}</li>"
                         for u, e in failed.items())
               + '</ul></div>' if failed else "")
            + '</div>'
        )

    # -- per source, this run
    by_sub = get(last, "reddit", "by_subreddit", default={}) or {}
    by_acct = get(last, "x", "by_account", default={}) or {}
    configured = get(last, "reddit", "configured", default=list(by_sub)) or []
    sub_items = sorted(
        [(s, by_sub.get(s, 0)) for s in dict.fromkeys(list(configured) + list(by_sub))],
        key=lambda kv: -kv[1],
    )
    acct_items = sorted(by_acct.items(), key=lambda kv: -kv[1])[:40]

    health = get(last, "x", "health", default={}) or {}
    x_rows = [
        ["status", esc(health.get("status", "?"))],
        ["accounts followed", num(health.get("accounts"))],
        ["search batches", f'{num(health.get("batches_attempted"))} attempted, '
                           f'{num(health.get("batches_failed"))} failed'],
        ["api calls", num(health.get("api_calls"))],
        ["new tweets fetched", num(health.get("tweets_new"))],
        ["reached the model", f'{num(x_n)}'
         + (f' <span style="color:{WARN}">({num(get(last, "llm", "tweets_dropped"))} '
            f'dropped to fit the budget)</span>'
            if get(last, "llm", "tweets_dropped") else "")],
        ["per-run cap hit", "yes" if health.get("tweet_cap_hit") else "no"],
    ]
    if health.get("errors"):
        x_rows.append(["last error", f'<span class="why">{esc(str(health["errors"][-1])[:300])}</span>'])

    posts = load_dump(get(last, "reddit", "file"))
    tweets = load_dump(get(last, "x", "file"))
    sub_bodies = reddit_bodies(posts) if posts else None
    acct_bodies = tweet_bodies(tweets) if tweets else None
    missing = ('<p class="sub">The source dump for this run is no longer on disk, '
               'so the posts themselves cannot be shown.</p>')

    sources = (
        '<h2>sources, this run</h2>'
        f'<div class="card"><h3>reddit</h3>'
        f'<p class="sub">{num(reddit_n)} posts across {len(sub_items)} subreddits, '
        f'{num(get(last, "reddit", "comments"))} comments pulled in. '
        f'Window {num(last.get("window_days"))} days, sorted by '
        f'{esc(get(last, "reddit", "sort_by", default="?"))}. '
        f'Open a subreddit to read what it actually contributed.</p>'
        + bar_chart(sub_items, " posts", log=True, bodies=sub_bodies)
        + ("" if sub_bodies or not reddit_n else missing) + '</div>'
        f'<div class="card"><h3>X / twitter</h3>'
        + table(["", ""], x_rows)
        + ('<p class="sub" style="margin-top:.8rem">busiest accounts this run '
           f'-- top {len(acct_items)} of {len(by_acct)}. Open one to read its posts.</p>'
           + bar_chart(acct_items, " posts", log=True, bodies=acct_bodies)
           + ("" if acct_bodies else missing) if acct_items else "")
        + '</div>'
    )

    # -- summarization
    llm = last.get("llm") or {}
    summarization = (
        '<h2>summarization</h2><div class="card">'
        + table(["", ""], [
            ["model", f'{esc(llm.get("model", "?"))} '
                      f'<span class="muted">({esc(llm.get("tier", "?"))} tier)</span>'],
            ["prompt", f'{num(llm.get("prompt_chars"))} chars -> '
                       f'{num(llm.get("input_tokens"))} input tokens '
                       f'({num(llm.get("cached_tokens"))} cached)'],
            ["output", f'{num(llm.get("output_tokens"))} tokens '
                       f'({num(llm.get("reasoning_tokens"))} of them reasoning), '
                       f'{num(llm.get("summary_chars"))} chars of html'],
            ["compression", (f'{llm["prompt_chars"] / llm["summary_chars"]:.0f}x'
                             if llm.get("prompt_chars") and llm.get("summary_chars")
                             else DASH)],
            ["cost", (f'${llm["cost_usd"]:.4f}' if llm.get("cost_usd") is not None else DASH)
                     + (f' &middot; ${llm["cost_usd"] * 365:.2f}/yr at this rate'
                        if llm.get("cost_usd") else "")],
            ["cost per post", (f'${llm["cost_usd"] / ((reddit_n or 0) + (x_n or 0)) * 1000:.3f}'
                               ' per 1000 posts'
                               if llm.get("cost_usd") and (reddit_n or x_n) else DASH)],
            ["corpus trimmed", (f'{num(llm.get("tweets_dropped"))} lowest-engagement '
                                f'X posts dropped to fit the budget'
                                if llm.get("tweets_dropped") else "no")],
        ]) + '</div>'
    )

    # -- what the night cost, both vendors
    remaining = spend.get("credits_remaining")
    used = spend.get("credits_used")
    rate = spend.get("credits_per_usd")
    runs_left = (remaining / used) if (remaining and used) else None
    money = (
        '<h2>what it cost</h2><div class="card">'
        + table(["vendor", "unit", "usd"], [
            [f'openai <span class="muted">{esc(get(last, "llm", "model", default="?"))}</span>',
             f'{num(get(last, "llm", "input_tokens"))} in / '
             f'{num(get(last, "llm", "output_tokens"))} out tokens',
             DASH if cost is None else f"${cost:.4f}"],
            ["twitterapi.io",
             f'{num(used)} credits'
             + (f' of {num(remaining)} left' if remaining is not None else ""),
             DASH if x_usd is None else f"${x_usd:.4f}"],
            ["<strong>total</strong>", "",
             DASH if total_usd is None else f"<strong>${total_usd:.4f}</strong>"],
        ], ["l", "l", "n"])
        + (f'<p class="why" style="margin-top:.8rem">At this burn rate the '
           f'twitterapi.io balance is good for about <strong>{runs_left:,.0f} more '
           f'runs</strong>.</p>' if runs_left else "")
        + (f'<p class="why">The credit count is measured -- balance before minus '
           f'balance after, with a {num(spend.get("settle_seconds"))}s settle '
           f'wait because the debit lands late. The dollar figure is a conversion at '
           f'{rate:,.0f} credits per dollar from <code>digest/config.py</code>, and '
           f'that rate is <strong>unverified</strong> -- check it against a '
           f'twitterapi.io invoice and fix the constant if it is wrong.</p>'
           if rate and x_usd is not None
           else '<p class="why">twitterapi.io spend is not recorded for this run. '
                'It is measured from the balance before and after the scrape, so it '
                'appears from the first run after that instrumentation landed.</p>')
        + (f'<p class="why">The OpenAI ceiling is ${ceiling:.2f} per digest and '
           f'applies to the model call only; twitterapi.io is outside it.</p>'
           if ceiling else "")
        + '</div>'
    )

    # -- links
    by_status = get(last, "links", "by_status", default={}) or {}
    links = (
        '<h2>link enrichment</h2><div class="card">'
        f'<p class="sub">{num(get(last, "links", "attempted"))} links followed, '
        f'{num(read_pages)} readable, {num(walled)} behind a wall (those get listed '
        f'in the digest so you can open them yourself), '
        f'{num(get(last, "links", "cache_hits"))} served from cache.</p>'
        + bar_chart(sorted(by_status.items(), key=lambda kv: -kv[1]), " links")
        + '</div>'
    )

    # -- over time
    trends = (
        '<h2>over time</h2>'
        '<div class="card"><h3>posts reaching the model</h3>'
        '<p class="sub">Per nightly run. A flat zero on one series is a dead leg, '
        'not a quiet news day.</p>'
        + line_chart(labels,
            ([("feed articles", [get(r, "feeds", "total") for r in recent])]
             if any(r.get("feeds") for r in recent) else [])
            + [
            ("X posts", [get(r, "x", "total") for r in recent]),
            ("reddit posts", [get(r, "reddit", "total") for r in recent]),
            ("pages read", [get(r, "links", "read") for r in recent]),
        ], fmt=lambda v: f"{v:,.0f}") + '</div>'
        '<div class="card"><h3>cost per digest</h3>'
        + (f'<p class="sub">Ceiling is ${ceiling:.2f} per digest.</p>' if ceiling else "")
        + line_chart(labels, [("usd", [get(r, "llm", "cost_usd") for r in recent])],
                     fmt=lambda v: f"${v:.3f}")
        + '</div>'
    )

    history = '<h2>run history</h2><div class="card">' + table(
        ["run", "X", "reddit", "pages", "in tok", "out tok", "cost", "ok"],
        [[esc((r.get("run_at") or "")[:16].replace("T", " ")),
          num(get(r, "x", "total")), num(get(r, "reddit", "total")),
          num(get(r, "links", "read")),
          num(get(r, "llm", "input_tokens")), num(get(r, "llm", "output_tokens")),
          (f'${get(r, "llm", "cost_usd"):.4f}' if get(r, "llm", "cost_usd") is not None else DASH),
          ("ok" if r.get("ok", True) else f'<span style="color:{BAD}">failed</span>')]
         for r in reversed(rows[-14:])],
        ["l", "n", "n", "n", "n", "n", "n", "l"],
    ) + '</div>'

    every = get(last, "topic", "every_n_days", default=1) or 1
    cadence = ("01:00 UTC nightly" if every <= 1
               else f"every {every} days, 01:00 UTC")
    priorities = get(last, "topic", "priorities")
    subtitle = (f'{len(rows)} run{"" if len(rows) == 1 else "s"} recorded &middot; '
                f'last {esc(ago(last.get("run_at")))} &middot; {cadence}'
                + (f' &middot; {esc(priorities)}' if priorities else ""))
    return page(digest_title(rows, topic_key), subtitle, status,
                warn_html + head_tiles + memory + feeds + sources + money
                + summarization + links + trends + history,
                digest_nav(topic_key))


# -- recommender page ---------------------------------------------------------

SLOT_NAMES = {
    "feed": "ranked, fresh feed",
    "feed-cand": "candidate ranker, fresh feed",
    "feed-random": "random control, fresh feed",
    "later": "ranked, resurfaced backlog",
    "later-cand": "candidate ranker, backlog",
    "later-random": "random control, backlog",
}

SUBPAGES = [("refinement/", "recommendation refinement"),
            ("summaries/", "summary spot-check")]


def render_recommender(rows):
    if not rows:
        return page("Shortlist recommender", "no run recorded yet", pill("unknown", TEXT_3),
                    '<p class="muted">The nightly cycle has not written a stats row yet. '
                    'It will after its next 02:00 UTC run.</p>',
                    ("../ai-digest/", "digest status"))
    last = rows[-1]
    recent = rows[-30:]
    labels = [day(r.get("run_at") or r.get("recorded_at")) for r in recent]

    holdout = last.get("holdout") or {}
    auc = holdout.get("auc")
    corpus = last.get("corpus") or {}
    lab = last.get("labels") or {}
    picks = last.get("picks") or []

    problems = list(last.get("problems") or [])
    status = (pill("healthy", GOOD) if last.get("ok", True) and not problems
              else pill("needs a look", WARN if last.get("ok", True) else BAD))
    warn_html = ""
    if problems:
        warn_html = ('<div class="warnbox"><strong>Flagged this run</strong><ul>'
                     + "".join(f"<li>{esc(p)}</li>" for p in problems) + "</ul></div>")
    if last.get("dry_run"):
        warn_html += ('<div class="warnbox">This was a <strong>dry run</strong> -- '
                      'decisions were made, no tags were written.</div>')
    stale = bool(get(last, "sync", "skipped"))
    stale_note = ('<p class="why" style="margin-top:.8rem"><strong>This run skipped '
                  'the sync</strong>, so every reading state below is frozen at the '
                  'last real sync. Anything opened, finished or rated since then is '
                  'not in the local store yet and will read as untouched. The 02:00 '
                  'cycle always syncs first, so this only ever affects a hand-run '
                  '<code>--skip-sync</code>.</p>' if stale else "")
    if stale:
        warn_html += ('<div class="warnbox">Sync was skipped -- reading states are '
                      'as of the previous sync, not as of now.</div>')

    head_tiles = tiles([
        tile("holdout auc", num(auc, 3),
             (f'vs {holdout["auc_random"]:.3f} random'
              if holdout.get("auc_random") is not None else "not enough signal yet")),
        tile("shortlisted", num(len(picks)),
             f'{sum(1 for p in picks if not str(p.get("slot", "")).endswith("-random"))} ranked, '
             f'{sum(1 for p in picks if str(p.get("slot", "")).endswith("-random"))} random'),
        tile("labels", num(lab.get("usable")),
             f'{num(lab.get("positives"))} positive'),
        tile("corpus", num(corpus.get("total")),
             f'{num(corpus.get("embedded"))} embedded'),
        tile("last run", esc(ago(last.get("run_at"))),
             esc(str(last.get("cycle") or "")[:10])),
    ])

    # -- retraining performance over time
    perf = (
        '<h2>retraining performance</h2>'
        '<div class="card"><h3>held-out AUC, run by run</h3>'
        '<p class="sub">Model against its two baselines, on documents saved in the '
        'last 30 days and excluded from that night\'s fit. 0.5 is a coin flip.</p>'
        + line_chart(labels, [
            ("model", [get(r, "holdout", "auc") for r in recent]),
            ("word-count baseline", [get(r, "holdout", "auc_word_count") for r in recent]),
            ("random baseline", [get(r, "holdout", "auc_random") for r in recent]),
        ], fmt=lambda v: f"{v:.3f}")
        + '<p class="why" style="margin-top:.8rem"><strong>Read this as a smoke '
          'test, not as performance.</strong> The labels are derived from the corpus '
          '<em>as it stands tonight</em>, so something read yesterday counts as a '
          'positive inside the training half of an older split. The honest number is '
          'the ranked-vs-random comparison further down; this one catches a model '
          'that has fallen over, nothing finer.</p>'
        '</div>'
        '<div class="card"><h3>training set growth</h3>'
        + line_chart(labels, [
            ("usable labels", [get(r, "labels", "usable") for r in recent]),
            ("positives", [get(r, "labels", "positives") for r in recent]),
        ], fmt=lambda v: f"{v:,.0f}") + '</div>'
    )

    if holdout:
        k = next((key.split("_at_")[1] for key in holdout
                  if key.startswith("precision_at_") and key.count("_") == 2), "10")
        perf += '<div class="card"><h3>tonight\'s fit, in full</h3>' + table(
            ["", "model", "word count", "random"],
            [["AUC", num(holdout.get("auc"), 3), num(holdout.get("auc_word_count"), 3),
              num(holdout.get("auc_random"), 3)],
             [f"precision@{k}", num(holdout.get(f"precision_at_{k}"), 3),
              num(holdout.get(f"precision_at_{k}_word_count"), 3),
              num(holdout.get(f"precision_at_{k}_random"), 3)]],
            ["l", "n", "n", "n"],
        ) + table(["", ""], [
            ["trained on", f'{num(holdout.get("train_n"))} documents'],
            ["held out", f'{num(holdout.get("test_n"))} documents, '
                         f'{pct(holdout.get("test_positive_rate"))} of them positive'],
            ["features", num(last.get("features"))],
        ]) + '</div>'

    # -- tonight's shortlist
    pick_rows = []
    for p in sorted(picks, key=lambda p: (str(p.get("slot", "")), -(p.get("score") or 0))):
        title = esc(p.get("title") or "(untitled)")
        link = p.get("url")
        title_html = f'<a href="{esc(link)}">{title}</a>' if link else title
        meta = " &middot; ".join(filter(None, [
            esc(p.get("site_name") or ""), esc(p.get("author") or ""),
            f'{p["word_count"]:,} words' if p.get("word_count") else "",
        ]))
        pick_rows.append([
            f'{title_html}<div class="why">{meta}</div>'
            f'<div class="why">{esc(p.get("reason") or "")}</div>'
            + (f'<div class="why">nearest thing you have read: '
               f'{esc(p["nearest"]["title"])} (cos {p["nearest"]["similarity"]:.2f})</div>'
               if p.get("nearest") else "")
            + why_this_score(p.get("attribution")),
            esc(SLOT_NAMES.get(p.get("slot"), p.get("slot") or "?")),
            num(p.get("score"), 3) if p.get("score") is not None else DASH,
        ])
    pools = last.get("pools") or {}
    shortlist = (
        '<h2>tonight\'s shortlist</h2>'
        f'<div class="card"><p class="sub">Ranked '
        f'{num(pools.get("feed_candidates"))} eligible fresh feed items and '
        f'{num(pools.get("backlog_sampled"))} sampled out of '
        f'{num(pools.get("later_candidates"))} eligible backlog items; '
        f'{len(picks)} made the cut. Titles link into Readwise Reader.</p>'
        + table(["document", "slot", "score"], pick_rows, ["l", "l", "n"])
        + '<p class="why" style="margin-top:.8rem">Scores are not comparable across '
          'the two pools -- backlog items score near 1.0 because location correlates '
          'with the label. Compare within a slot, never between.</p></div>'
    )

    # -- what happened to the last batch
    evicted = last.get("evicted") or []
    verdict_html = {"good": f'<span style="color:{GOOD}">rated good</span>',
                    "bad": f'<span style="color:{BAD}">rated bad</span>'}
    ev_rows = [[esc(e.get("title") or e.get("id") or "?"),
                esc(SLOT_NAMES.get(e.get("slot"), e.get("slot") or "?")),
                esc(e.get("outcome") or "?"),
                verdict_html.get(e.get("rating"), DASH),
                pct(e.get("progress")) if e.get("progress") is not None else DASH]
               for e in evicted]
    evictions = (
        '<h2>the outgoing batch</h2><div class="card">'
        f'<p class="sub">{len(evicted)} documents came off the shortlist to make room. '
        'What became of them is the feedback that trains tomorrow\'s model.</p>'
        + table(["document", "slot it came from", "outcome", "your verdict",
                 "progress"], ev_rows, ["l", "l", "l", "l", "n"])
        + stale_note
        + '<p class="why" style="margin-top:.8rem">A "passed" here is not '
          'automatically a negative label. A document evicted on the same day it '
          'was added was never really offered, so it is excluded from training -- '
          'otherwise the job would manufacture negatives out of its own '
          'scheduling.</p></div>'
    )

    # -- live arms: the honest metric
    arms = last.get("arms") or {}
    arm_rows = []
    for slot in SLOT_NAMES:
        a = arms.get(slot) or {}
        arm_rows.append([
            esc(SLOT_NAMES.get(slot, slot)),
            num(a.get("shown")), num(a.get("opened")), pct(a.get("open_rate")),
            num(a.get("read")), pct(a.get("read_rate")),
            num(a.get("rated_good")), num(a.get("rated_bad")),
        ])
    shown_total = sum((arms.get(s) or {}).get("shown") or 0 for s in SLOT_NAMES)
    live = (
        '<h2>ranked vs random, live</h2><div class="card">'
        '<p class="sub">Every document ever shortlisted, by the arm that chose it, '
        'scored on what you actually did with it. Each random arm is drawn from the '
        'same pool as the ranked picks on the line above it, so the two rows are '
        'directly comparable. Since 2026-10-09 the fresh-feed draw is damped against '
        'floods (a site with n posts in the pool draws as if it had log(1+n)), so that row '
        'is the floor of a de-spammed feed.</p>'
        + table(["arm", "shown", "opened", "open rate", "read", "read rate",
                 "rated good", "rated bad"], arm_rows,
                ["l", "n", "n", "n", "n", "n", "n", "n"])
        + '<p class="why" style="margin-top:.8rem">Read rate is behavioural and '
          'says nothing about whether it was worth reading -- a document he '
          'finished and then tagged <code>rate:bad</code> counts in both the read '
          'column and the rated-bad column. That is deliberate: collapsing them '
          'would let the ranked arm bank a rejection as a win.</p>' 
        + f'<p class="why" style="margin-top:.8rem">{shown_total} shortlisted documents '
          'total so far. At 12 a night with 4 of them random, this table needs '
          'months before the gap between a ranked row and its control means anything. '
          'It is the metric that will eventually be trustworthy, not the one that is '
          'trustworthy today.</p>' + stale_note + '</div>'
    )

    # -- overnight signals
    signals = last.get("overnight")
    measured = signals is not None
    signals = signals or {}
    sig_rows = [
        ["documents Readwise touched", num(signals.get("updated"))],
        ["newly rated <code>rate:good</code>", num(signals.get("rated_good"))],
        ["newly rated <code>rate:bad</code>", num(signals.get("rated_bad"))],
        ["newly opened", num(signals.get("opened"))],
        ["newly read past the threshold", num(signals.get("read"))],
        ["newly archived", num(signals.get("archived"))],
        ["new arrivals in the feed", num(signals.get("new_docs"))],
    ]
    reasons = (lab.get("by_reason") or {})
    overnight = (
        '<h2>signals captured overnight</h2><div class="card">'
        + (f'<p class="sub">Since the previous sync at '
           f'{esc(str((last.get("sync") or {}).get("since") or "?")[:16].replace("T", " "))}. '
           'These are what tonight\'s retrain saw that last night\'s did not.</p>'
           if measured else
           '<p class="sub">Not measured this run -- the sync was skipped, so the '
           'store was never asked what changed. Zero here would have been a lie.</p>')
        + (table(["", ""], sig_rows) if measured else "")
        + '<p class="sub" style="margin-top:1rem">the whole label set, by where it '
          'came from</p>'
        + bar_chart(sorted(reasons.items(), key=lambda kv: -kv[1]), " labels")
        + '<p class="why" style="margin-top:.8rem">Weakest evidence first: an '
          '"ignored" label just means a feed item went stale unopened, which is why '
          'those carry a 0.3 weight against 3.0 for an explicit rating. Rating things '
          '<code>rate:good</code> / <code>rate:bad</code> in Reader is the highest-value '
          'thing you can do for this system.</p></div>'
    )

    # -- pipeline mechanics
    sync = last.get("sync") or {}
    embed = last.get("embed") or {}
    ft = embed.get("fulltext") or {}
    mechanics = (
        '<h2>pipeline</h2><div class="card">' + table(
            ["stage", "did", "took"],
            [["sync", f'{num(sync.get("documents"))} documents from Readwise'
                      + (" (full backfill)" if sync.get("full") else ""),
              num(sync.get("duration_s"), 1, " s")],
             ["embed: bge-small", f'{num(embed.get("embedded"))} new vectors'
                       + (f', {num(embed.get("dropped_superseded"))} dropped from a '
                          f'superseded recipe' if embed.get("dropped_superseded") else ""),
              num(embed.get("bge_duration_s"), 1, " s")],
             *([["embed: mistral full text",
                 f'{num(ft.get("embedded"))} new vectors ({num(ft.get("words"))} words)',
                 num(ft.get("duration_s"), 1, " s")]] if ft else []),
             ["embed total", "both of the above", num(embed.get("duration_s"), 1, " s")],
             ["train", ("logistic regression on "
                        f'{num(lab.get("usable"))} labels'
                        if last.get("trained") else
                        "below the label threshold -- ranked by taste vector instead"),
              num(last.get("train_duration_s"), 1, " s")],
             ["select + write", f'{len(picks)} added, {len(evicted)} evicted',
              num(last.get("duration_s"), 1, " s")]],
            ["l", "l", "n"],
        )
        + table(["", ""], [
            ["vectors per ranker", " &middot; ".join(
                f'{esc(name)}: {esc(spec.get("embedding") or last.get("embed_key") or "?")}'
                for name, spec in (last.get("rankers") or {}).items()) or DASH],
            ["dedup + taste vector", esc(last.get("embed_key") or "?")],
            ["corpus by location", " &middot; ".join(
                f"{esc(k or 'none')} {v:,}"
                for k, v in sorted((corpus.get("by_location") or {}).items(),
                                   key=lambda kv: -kv[1]))or DASH],
        ]) + '</div>'
    )

    history = '<h2>run history</h2><div class="card">' + table(
        ["run", "auc", "labels", "pos", "synced", "embedded", "added", "evicted"],
        [[esc((r.get("run_at") or "")[:16].replace("T", " ")),
          num(get(r, "holdout", "auc"), 3),
          num(get(r, "labels", "usable")), num(get(r, "labels", "positives")),
          num(get(r, "sync", "documents")), num(get(r, "embed", "embedded")),
          num(len(r.get("picks") or [])), num(len(r.get("evicted") or []))]
         for r in reversed(rows[-14:])],
        ["l", "n", "n", "n", "n", "n", "n", "n"],
    ) + '</div>'

    subtitle = (f'{len(rows)} run{"" if len(rows) == 1 else "s"} recorded &middot; '
                f'last {esc(ago(last.get("run_at")))} &middot; 02:00 UTC nightly &middot; '
                + " &middot; ".join(f'<a href="{href}">{esc(label)}</a>'
                                    for href, label in SUBPAGES))
    return page("Shortlist recommender", subtitle, status,
                warn_html + head_tiles + perf + shortlist + evictions + live
                + overnight + mechanics + history,
                [(href, label) for href, label in SUBPAGES]
                + [("../ai-digest/", "digest status")])


# -- recommender subpages ----------------------------------------------------

def _auc_cell(a):
    if not a:
        return DASH
    return (f'{a["auc"]:.3f} <span class="muted">[{a["low"]:.3f}&ndash;{a["high"]:.3f}]'
            f' n={a["n"]:,}, {a["positives"]:,} pos</span>')


def _arm_totals(arms, slots):
    total = {"shown": 0, "opened": 0, "read": 0, "rated_good": 0, "rated_bad": 0}
    for slot in slots:
        for key in total:
            total[key] += (arms.get(slot) or {}).get(key) or 0
    shown = total["shown"]
    total["open_rate"] = total["opened"] / shown if shown else None
    total["read_rate"] = total["read"] / shown if shown else None
    return total


def render_refinement(rows):
    """Control vs candidate ranker: live interleaved arms, then the offline sets."""
    back = [("../", "recommender status"), ("../summaries/", "summary spot-check")]
    last = rows[-1] if rows else {}
    rankers = last.get("rankers")
    if not rankers:
        return page("Recommendation refinement", "no interleaved run recorded yet",
                    pill("unknown", TEXT_3),
                    '<p class="muted">Appears after the first nightly run that trains '
                    'both a control and a candidate ranker.</p>', back)

    spec = lambda r: " + ".join(  # noqa: E731
        [f'labels: {r.get("scheme")}'] + (["publication one-hot"] if r.get("publications") else [])
        + [f'vectors: {r.get("embedding") or "bge-small, title + summary"}'])
    who = table(["ranker", "what it is"],
                [[esc(name), esc(spec(r))] for name, r in rankers.items()])

    arms = last.get("arms_ab") or {}
    since = last.get("arms_ab_since")
    arm_rows = []
    for name, slots in (("control", ("feed", "later")), ("candidate", ("feed-cand", "later-cand")),
                        ("random", ("feed-random", "later-random"))):
        a = _arm_totals(arms, slots)
        arm_rows.append([esc(name), num(a["shown"]), num(a["opened"]), pct(a["open_rate"]),
                         num(a["read"]), pct(a["read_rate"]), num(a["rated_good"]),
                         num(a["rated_bad"])])
    online = (
        '<h2>live, interleaved</h2><div class="card">'
        f'<p class="sub">Every shortlist pick since {esc(since or "--")}, by the ranker that '
        'drafted it. Each night the ranked slots of both pools are split between the two '
        'rankers by team draft -- same pool, same night, same mood -- so this is the '
        'comparison that decides it. Random is the floor both should clear.</p>'
        + table(["arm", "shown", "opened", "open rate", "read", "read rate",
                 "rated good", "rated bad"], arm_rows, ["l"] + ["n"] * 7)
        + '<p class="why" style="margin-top:.8rem">Four ranked picks per ranker a night, so '
          'about 60 each after two weeks. At a ~40% read rate each arm\'s rate is then '
          'uncertain by ~6 points, so the gap between two arms by ~9: a gap under ~18 '
          'points (2 of those) is noise. Ratings are the tiebreaker that counts: one <code>rate:bad</code> outweighs '
          'a click.</p></div>')

    refine = last.get("refine") or {}
    res = refine.get("rankers") or {}
    base = refine.get("word_count_baseline") or {}
    off_rows = [[esc(name), _auc_cell(r.get("shown")), _auc_cell(r.get("triage")),
                 f'{num(r.get("train_n"))} <span class="muted">({num(r.get("train_positives"))} pos)</span>']
                for name, r in res.items()]
    off_rows.append(["word count alone", _auc_cell(base.get("shown")),
                     _auc_cell(base.get("triage")), DASH])
    offline = (
        '<h2>offline, common held-out sets</h2><div class="card">'
        + (table(["ranker", "shown set auc", "triage set auc", "trained on"], off_rows,
                 ["l", "n", "n", "n"]) if res else
           '<p class="muted">Not measured this run.</p>')
        + '<p class="why" style="margin-top:.8rem">Both sets are kept out of both rankers\' '
          'training and labelled by one neutral rule (read &ge;100 words, rated good or '
          'favourited = positive). <strong>shown</strong>: shortlist picks with a known '
          'outcome -- he certainly saw these, but they are few and already pre-filtered by a '
          'ranker. <strong>triage</strong>: every 5th arrival block in which he opened at least '
          'half the feed on his own, minus everything bulk-cleared (&ge;20 "mark seen" in one '
          'minute -- a blind clear is not a no). Caveat: "triage" is built on the same '
          'exposure idea both live rankers\' labels use, and its &ge;100-words bar is their '
          'read bar, so it is a home game for them against the retired control. The nightly '
          '"holdout auc" on the main page is NOT comparable across rankers -- each labelling '
          'scheme defines its own holdout. Brackets are 90% bootstrap intervals. Since 2026-10-09 the control '
          'is fitted on mistral-embed vectors of each document\'s whole text (footer cut, '
          '~1,500-word chunks averaged) and the candidate on bge-small over title + summary; '
          'otherwise they are the same ranker. The <strong>retired control</strong> row is the '
          'pre-KYRO-30 ranker, kept for reference.</p></div>')

    tops = refine.get("top_fresh") or {}
    side = ""
    if tops:
        side = '<h2>tonight\'s top 10 of the fresh feed, side by side</h2>'
        for name, top in tops.items():
            side += (f'<div class="card"><h3>{esc(name)}</h3>' + table(
                ["", "site", "words", "score"],
                [[f'<a href="{esc(t.get("url") or "")}">{esc(t.get("title"))}</a>',
                  esc(t.get("site_name") or "?"), num(t.get("word_count")),
                  num(t.get("score"), 3)] for t in top], ["l", "l", "n", "n"]) + '</div>')
        side += ('<p class="why">Before cooldown and dedup, so a story can appear twice. '
                 'Scores are each ranker\'s own and do not compare across the two.</p>')

    history = [r for r in rows if r.get("refine")][-14:]
    trend = ""
    if history:
        trend = '<h2>offline history</h2><div class="card">' + table(
            ["run"] + [f"{n} {s}" for n in res for s in ("shown", "triage")],
            [[esc((r.get("run_at") or "")[:10])]
             + [num(get(r, "refine", "rankers", n, s, "auc"), 3) for n in res
                for s in ("shown", "triage")] for r in reversed(history)],
            ["l"] + ["n"] * (2 * len(res))) + '</div>'

    subtitle = (f'control vs candidate &middot; last run {esc(ago(last.get("run_at")))} &middot; '
                'edit <code>RANKERS</code> in recommender/config.py to try something new, '
                'check it offline with <code>python recommender_refine.py</code>')
    return page("Recommendation refinement", subtitle, pill("a/b", SERIES[0]),
                who + online + offline + side + trend, back)


def render_spotcheck(rows):
    """Exactly what the encoder reads, for 10 shortlist picks and 10 random feed docs."""
    back = [("../", "recommender status"), ("../refinement/", "recommendation refinement")]
    spot = (rows[-1] if rows else {}).get("spotcheck")
    if not spot:
        return page("Summary spot-check", "no run recorded with a spot-check yet",
                    pill("unknown", TEXT_3), '<p class="muted">Appears after the next run.</p>',
                    back)

    def entries(items):
        out = ""
        for e in items:
            out += (f'<div class="card"><h3><a href="{esc(e.get("url") or "")}">'
                    f'{esc(e.get("title") or e.get("id"))}</a></h3>'
                    f'<p class="sub">{esc(e.get("site_name") or "?")} &middot; '
                    f'{num(e.get("word_count"))} words &middot; {esc(e.get("slot"))}</p>'
                    f'<div class="promptblock">{esc(scrub_platform_urls(e.get("embedded_text")))}'
                    '</div></div>')
        return out

    body = ('<p class="why">Each block below is the literal string that goes into the encoder '
            '(title, author, site, then the first 1,000 characters of Readwise\'s summary). '
            'Nothing else about the document reaches the model -- no body text. If these read '
            'as vague, the ranker is capped by them, whatever the head does.</p>'
            '<h2>tonight\'s shortlist (first 10)</h2>' + entries(spot.get("shortlist") or [])
            + '<h2>10 random documents from the feed</h2>' + entries(spot.get("random_feed") or []))
    return page("Summary spot-check", f'from the run {esc(ago((rows[-1]).get("run_at")))}',
                pill("diagnostic", SERIES[0]), body, back)


# -- writing ------------------------------------------------------------------

def enabled():
    """Whether the status pages are turned on: HTML_SERVE_DIR set in .env.

    No default here is deliberate -- a fallback path would make the feature
    silently on for anyone who clones the repo, which is the opposite of
    opt-in. Recording to stats_store is unconditional and unaffected by this;
    only writing an actual page is gated.
    """
    return bool(config.HTML_SERVE_DIR)


def write_page(name, markup):
    target = Path(config.HTML_SERVE_DIR) / name
    target.mkdir(parents=True, exist_ok=True)
    path = target / "index.html"
    path.write_text(markup, encoding="utf-8")
    return path


def render_digest_page(topic_key="ai"):
    """Write one topic's digest page, or None if the status pages are disabled.

    Every digest page is re-rendered, not just this topic's: the pages link to
    each other and carry each other's names in the nav, so a topic that runs
    tonight has to appear in the nav of the pages that ran last night. Rendering
    is cheap (read a jsonl, write a file) and this runs a handful of times a
    night at most.
    """
    if not enabled():
        return None
    keys = config.digest_topic_keys()
    if topic_key not in keys:
        keys.append(topic_key)      # first run of a brand-new topic
    written = None
    for key in keys:
        rows = stats_store.load(config.digest_stats_kind(key))
        path = write_page(config.digest_page(key), render_digest(rows, key))
        if key == topic_key:
            written = path
    return written


def render_recommender_page():
    """Write the recommender page, or None if the status pages are disabled."""
    if not enabled():
        return None
    rows = stats_store.load("shortlist")
    write_page(f"{config.RECOMMENDER_PAGE}/refinement", render_refinement(rows))
    write_page(f"{config.RECOMMENDER_PAGE}/summaries", render_spotcheck(rows))
    return write_page(config.RECOMMENDER_PAGE, render_recommender(rows))


def render_all():
    if not enabled():
        return []
    out = [write_page(config.digest_page(k),
                      render_digest(stats_store.load(config.digest_stats_kind(k)), k))
           for k in config.digest_topic_keys()]
    return out + [render_recommender_page()]


if __name__ == "__main__":
    if not enabled():
        print("[stats] HTML_SERVE_DIR is not set in .env -- status pages are "
              "disabled. Set it (e.g. HTML_SERVE_DIR=/home/kyro/html_serve) "
              "to turn them on.")
        sys.exit(0)
    for written in render_all():
        print(f"[stats] wrote {written}")
    sys.exit(0)
