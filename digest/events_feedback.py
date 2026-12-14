#!/usr/bin/env python3
"""Feedback on the events digest: the backlink behind every event's
"more of this / less of this / feedback" links (Tim, KYRO-59).

A tiny stdlib web server, tailnet-only (binds 127.0.0.1; `tailscale serve`
exposes it). It only RECORDS: one JSON line per vote or comment in
FEEDBACK_PATH. events_digest.py reads that file on its next run, distils it
into the learned notes (LEARNED_PATH) and feeds both into the scorer and the
search prompts. No model is called from here.

    GET  /                          all feedback so far, the learned notes, a general comment box
    GET  /e/<digest>/<id>?v=more    record "more of this" (or v=less), then offer a comment box
    GET  /e/<digest>/<id>           just the comment box for that event
    POST /e/<digest>/<id>           record the comment (form field `comment`)
    POST /                          a general comment, not about one event

A vote is recorded on a plain GET, so one click in the mail is enough. That is
safe only because the URL is unreachable from outside the tailnet: no mail
provider's link scanner can prefetch it and cast a vote.

<digest> is the run's key (YYYYMMDDHHMMSS, unique per run), naming the
extracts/summaries/events_<digest>.json that run saved; <id> indexes its events.

    python events_feedback.py        # serves on 127.0.0.1:EVENTS_FEEDBACK_PORT
"""

import html
import json
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import parse_qs, urlsplit

import config

FEEDBACK_PATH = Path("extracts/events_feedback.jsonl")
LEARNED_PATH = Path("extracts/events_learned.json")
SUMMARIES = Path("extracts/summaries")
KINDS = {"more": "more of this", "less": "less of this", "comment": "comment"}
# What a feedback row keeps of its event, so learning never needs the old run file.
EVENT_FIELDS = ("title", "start", "venue", "organizer", "category", "description",
                "url", "score", "why")


# =============================================================================
# storage -- shared with events_digest.py
# =============================================================================

def find_event(digest: str, event_id: int) -> Dict:
    """The event as that run saved it. KeyError if the run or id is unknown."""
    path = SUMMARIES / f"events_{digest}.json"
    if not (digest.isdigit() and path.exists()):
        raise KeyError(f"no events digest {digest!r}")
    for e in json.loads(path.read_text())["events"]:
        if e["id"] == event_id:
            return e
    raise KeyError(f"digest {digest} has no event {event_id}")


def record(kind: str, digest: Optional[str] = None, event_id: Optional[int] = None,
           comment: Optional[str] = None) -> Dict:
    assert kind in KINDS, kind
    event = None
    if digest is not None:
        e = find_event(digest, event_id)
        event = {k: e.get(k) for k in EVENT_FIELDS}
    row = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "kind": kind, "digest": digest, "id": event_id, "comment": comment,
           "event": event}
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with FEEDBACK_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def load_feedback() -> List[Dict]:
    if not FEEDBACK_PATH.exists():
        return []
    return [json.loads(line) for line in FEEDBACK_PATH.read_text().splitlines()
            if line.strip()]


def load_learned() -> Dict:
    """{"ranking", "search", "through", "updated"}; empty before any feedback."""
    return json.loads(LEARNED_PATH.read_text()) if LEARNED_PATH.exists() else {}


def describe(row: Dict) -> str:
    """One plain-text line per feedback row -- the form both the pages and
    the learning prompt see it in."""
    what = KINDS[row["kind"]]
    e = row["event"]
    about = (f'"{e["title"]}" [{e["category"]}, scored {e["score"]}/10]'
             if e else "the digest in general")
    text = f": {row['comment']}" if row.get("comment") else ""
    return f"{row['ts'][:10]} {what} -- {about}{text}"


# =============================================================================
# pages
# =============================================================================

STYLE = ("body{font:16px/1.5 system-ui,sans-serif;max-width:40em;margin:2em auto;"
         "padding:0 1em}textarea{width:100%;font:inherit}button{font:inherit;"
         "padding:.3em 1em}li{margin:.3em 0}")


def page(title: str, *body: str) -> bytes:
    return (f"<!doctype html><meta charset=utf-8>"
            f"<meta name=viewport content='width=device-width'>"
            f"<title>{html.escape(title)}</title><style>{STYLE}</style>"
            f"<h2>{html.escape(title)}</h2>" + "".join(body)
            + "<p><a href='/'>all feedback</a></p>").encode()


def comment_form(action: str, prompt: str) -> str:
    return (f"<form method=post action='{html.escape(action, quote=True)}'>"
            f"<p>{html.escape(prompt)}</p>"
            f"<textarea name=comment rows=4 required></textarea>"
            f"<p><button>send</button></p></form>")


def event_block(e: Dict) -> str:
    esc = html.escape
    return (f"<p><a href='{esc(e['url'], quote=True)}'>{esc(e['title'])}</a> "
            f"<em>[{esc(e['category'])}, {e['score']}/10]</em><br>"
            f"{esc(e['description'])}</p>")


def index_page() -> bytes:
    rows = load_feedback()
    learned = load_learned()
    notes = ("<p>nothing yet -- the next digest run distils your feedback into "
             "these.</p>") if not learned else (
        f"<p><strong>ranking:</strong> {html.escape(learned['ranking'])}</p>"
        f"<p><strong>search:</strong> {html.escape(learned['search'])}</p>"
        f"<p><em>as of {html.escape(learned['updated'])}</em></p>")
    listing = "".join(f"<li>{html.escape(describe(r))}</li>" for r in reversed(rows))
    return page("events digest feedback",
                "<h3>what the digest has learned</h3>", notes,
                comment_form("/", "general feedback on what the digest picks:"),
                f"<h3>your feedback ({len(rows)})</h3>",
                f"<ul>{listing}</ul>" if rows else "<p>none yet.</p>")


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: bytes):
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _route(self):
        """(digest, event_id) for /e/<digest>/<id>, (None, None) for /, else KeyError."""
        parts = urlsplit(self.path).path.strip("/").split("/")
        if parts == [""]:
            return None, None
        if len(parts) == 3 and parts[0] == "e" and parts[2].isdigit():
            return parts[1], int(parts[2])
        raise KeyError(self.path)

    def do_GET(self):
        try:
            digest, event_id = self._route()
            if digest is None:
                return self._send(200, index_page())
            e = find_event(digest, event_id)
        except KeyError as err:
            return self._send(404, page("not found", f"<p>{html.escape(str(err))}</p>"))
        vote = parse_qs(urlsplit(self.path).query).get("v", [None])[0]
        here = f"/e/{digest}/{event_id}"
        if vote in ("more", "less"):
            record(vote, digest, event_id)
            return self._send(200, page(
                f"recorded: {KINDS[vote]}", event_block(e),
                comment_form(here, "anything to add? (optional)")))
        return self._send(200, page("feedback on this event", event_block(e),
                                    comment_form(here, "what about it?")))

    def do_POST(self):
        size = int(self.headers.get("Content-Length", 0))
        comment = parse_qs(self.rfile.read(size).decode()).get("comment", [""])[0].strip()
        try:
            digest, event_id = self._route()
            if not comment:
                return self._send(400, page("empty comment", "<p>nothing to record.</p>"))
            record("comment", digest, event_id, comment)
        except KeyError as err:
            return self._send(404, page("not found", f"<p>{html.escape(str(err))}</p>"))
        self._send(200, page("thanks, recorded",
                             f"<p>{html.escape(comment)}</p>",
                             "<p>the next digest run takes it into account.</p>"))


def main():
    server = HTTPServer(("127.0.0.1", config.EVENTS_FEEDBACK_PORT), Handler)
    print(f"[events-feedback] serving on 127.0.0.1:{config.EVENTS_FEEDBACK_PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()
