"""events_feedback.py over real HTTP: what one click in the mail records.

A real server on a free port in a thread, on a scratch extracts/ dir holding
one saved run -- the same file events_digest.py writes.
"""

import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import HTTPServer

import pytest

import events_feedback as fb

DIGEST = "20261213010203"
EVENTS = [{"id": 0, "title": "Active inference reading group", "start": "2026-12-15T19:00",
           "venue": "xHain", "organizer": None, "category": "Metamodernism",
           "description": "Chapter 4.", "url": "https://luma.com/ai", "score": 8,
           "why": "small and deep", "when": "2026-12-15T19:00:00"},
          {"id": 1, "title": "Big <b>expo</b>", "start": "2026-12-16",
           "venue": None, "organizer": None, "category": "Alt tech",
           "description": "Booths.", "url": "https://expo.example", "score": 3,
           "why": "generic", "when": "2026-12-16T00:00:00"}]


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(fb, "FEEDBACK_PATH", tmp_path / "fb.jsonl")
    monkeypatch.setattr(fb, "LEARNED_PATH", tmp_path / "learned.json")
    monkeypatch.setattr(fb, "SUMMARIES", tmp_path)
    (tmp_path / f"events_{DIGEST}.json").write_text(json.dumps({"events": EVENTS}))
    httpd = HTTPServer(("127.0.0.1", 0), fb.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def get(url, data=None):
    body = urllib.parse.urlencode(data).encode() if data is not None else None
    try:
        with urllib.request.urlopen(url, body, timeout=3) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def test_one_click_records_a_vote_with_the_event_it_was_about(server):
    status, page = get(f"{server}/e/{DIGEST}/0?v=more")
    assert status == 200 and "recorded: more of this" in page
    assert "<textarea" in page                        # offers a comment next
    row, = fb.load_feedback()
    assert row["kind"] == "more" and row["digest"] == DIGEST and row["id"] == 0
    assert row["event"]["title"] == "Active inference reading group"
    assert row["event"]["score"] == 8                 # what the scorer thought


def test_a_comment_on_an_event_is_recorded_verbatim(server):
    status, _ = get(f"{server}/e/{DIGEST}/1", {"comment": "never send me expos"})
    assert status == 200
    row, = fb.load_feedback()
    assert row["kind"] == "comment" and row["comment"] == "never send me expos"
    assert "expo" in row["event"]["title"]


def test_the_plain_feedback_link_records_nothing_until_he_writes(server):
    status, page = get(f"{server}/e/{DIGEST}/0")
    assert status == 200 and "<textarea" in page
    assert fb.load_feedback() == []


def test_general_comment_and_index_lists_everything(server):
    get(f"{server}/e/{DIGEST}/1?v=less")
    get(f"{server}/", {"comment": "more weekend stuff"})
    status, page = get(f"{server}/")
    assert status == 200
    assert "more weekend stuff" in page and "less of this" in page
    assert "&lt;b&gt;expo" in page and "<b>expo" not in page     # escaped
    assert fb.load_feedback()[1]["event"] is None


def test_unknown_runs_events_and_paths_are_404_and_record_nothing(server):
    for path in (f"/e/20990101000000/0?v=more", f"/e/{DIGEST}/7?v=more",
                 "/e/../../etc/0?v=more", "/nope"):
        assert get(server + path)[0] == 404, path
    assert get(f"{server}/e/{DIGEST}/9", {"comment": "x"})[0] == 404
    assert fb.load_feedback() == []


def test_an_empty_comment_is_rejected(server):
    assert get(f"{server}/e/{DIGEST}/0", {"comment": "  "})[0] == 400
    assert fb.load_feedback() == []


def test_an_unknown_vote_value_records_nothing(server):
    status, _ = get(f"{server}/e/{DIGEST}/0?v=whatever")
    assert status == 200 and fb.load_feedback() == []


def test_learned_notes_are_shown_on_the_index(server):
    fb.LEARNED_PATH.write_text(json.dumps({"ranking": "likes small groups",
                                           "search": "check xHain", "through": "t",
                                           "updated": "2026-12-20T02:00+01:00"}))
    page = get(f"{server}/")[1]
    assert "likes small groups" in page and "check xHain" in page
