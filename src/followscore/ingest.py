"""Ingest X and Readwise exports into the SQLite feature store.

Supported inputs (all read from files; this module never calls any API):

* following snapshots: JSONL of user objects, a JSON list, or ``{"data": [...]}``
* likes / bookmarks: ``{"posts": [...], "users": [...] | {id: user}}`` (both
  ``users`` shapes are handled) or a bare list of posts
* own posts: ``{"posts": [...]}`` or a list; reposts, replies and **quote-posts**
  are attributed to the referenced author
* Readwise highlights (``{"highlights": [...], "book_meta": {...}}``), Reader
  docs (``{"docs": [...]}``) and DM saves (``[{"handle", "post_id", "ts"}]``)
* decision logs: CSV with ``date, handle, user_id, status``

Fixes over the previous generation of scripts:

* ``users`` payloads given as a list are indexed instead of silently dropped
* quote-posts are captured (expanded URL, includes, or a post-author index)
* Readwise saves are deduplicated by canonical source across highlights,
  Reader docs and DM saves, and authors are resolved by handle, normalized
  display name and profile domain
* profiles are merged across snapshots so unfollowed accounts keep their bios
"""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .identity import handle_token, identifier, valid_user_id
from .store import Store, utcnow

X_HOSTS = {"x.com", "www.x.com", "twitter.com", "www.twitter.com", "mobile.twitter.com"}
STATUS_RE = re.compile(
    r"https?://(?:www\.|mobile\.)?(?:x|twitter)\.com/(?:#!/)?([A-Za-z0-9_]{1,20})/status(?:es)?/(\d+)",
    re.IGNORECASE,
)
PROFILE_RE = re.compile(
    r"https?://(?:www\.|mobile\.)?(?:x|twitter)\.com/(?:#!/)?@?([A-Za-z0-9_]{1,20})/?(?:[?#].*)?$",
    re.IGNORECASE,
)
RT_RE = re.compile(r"^\s*RT @([A-Za-z0-9_]{1,20})")
RESERVED_PATHS = {"i", "home", "search", "intent", "share", "hashtag"}
DATE_IN_NAME_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def read_json(path: str | Path) -> Any:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".jsonl":
        # Split strictly on "\n" so U+2028/U+2029 inside bio/post strings never break lines.
        return [json.loads(line) for line in text.split("\n") if line.strip()]
    return json.loads(text)


def parse_time(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, int | float):
        return datetime.fromtimestamp(float(value), UTC)
    s = str(value).strip()
    for fmt in ("%a %b %d %H:%M:%S %z %Y",):  # legacy API format
        try:
            return datetime.strptime(s, fmt).astimezone(UTC)
        except ValueError:
            pass
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        try:
            dt = datetime.strptime(s[:10], "%Y-%m-%d")
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def iso(value: Any) -> str | None:
    dt = parse_time(value)
    return dt.isoformat() if dt else None


def normalize_name(name: str | None) -> str:
    """Lowercase, strip accents, emoji and punctuation, collapse whitespace."""
    if not name:
        return ""
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def domain_of(url: str | None) -> str | None:
    if not url:
        return None
    u = str(url).strip()
    if "://" not in u:
        u = "http://" + u
    try:
        host = (urlparse(u).hostname or "").lower()
    except ValueError:
        return None
    host = host.removeprefix("www.")
    if not host or host in {h.removeprefix("www.") for h in X_HOSTS} or "." not in host:
        return None
    return host


def canonical_source_key(
    url: str | None = None, doc_id: Any = None, post_id: Any = None
) -> str | None:
    """Canonical key for a saved source so the same post saved via different
    channels (highlight, Reader doc, DM) maps to one key."""
    if post_id:
        return f"x:{post_id}"
    if url:
        m = STATUS_RE.search(str(url))
        if m:
            return f"x:{m.group(2)}"
        u = str(url).strip()
        try:
            parts = urlparse(u if "://" in u else "http://" + u)
            host = (parts.hostname or "").lower().removeprefix("www.")
            path = parts.path.rstrip("/")
            if host:
                return f"url:{host}{path}" + (f"?{parts.query}" if parts.query else "")
        except ValueError:
            pass
    if doc_id not in (None, ""):
        return f"doc:{doc_id}"
    return None


def x_handle_from_url(url: str | None) -> str | None:
    if not url:
        return None
    m = STATUS_RE.search(str(url))
    if m and m.group(1).lower() not in RESERVED_PATHS:
        return m.group(1).lower()
    m = PROFILE_RE.match(str(url).strip())
    if m and m.group(1).lower() not in RESERVED_PATHS:
        return m.group(1).lower()
    return None


def users_index(users: Any) -> dict[str, dict[str, Any]]:
    """Index a ``users`` payload given as a list or as a dict keyed by id."""
    out: dict[str, dict[str, Any]] = {}
    if isinstance(users, dict):
        for key, value in users.items():
            if isinstance(value, dict):
                uid = str(value.get("id") or key)
                out[uid] = value
            elif isinstance(value, str):
                out[str(key)] = {"id": str(key), "username": value}
    elif isinstance(users, list):
        for value in users:
            if isinstance(value, dict) and value.get("id") is not None:
                out[str(value["id"])] = value
    return out


def _posts_of(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [p for p in payload if isinstance(p, dict)]
    if isinstance(payload, dict):
        for key in ("posts", "data", "tweets", "likes", "all_recent_likes", "bookmarks"):
            if isinstance(payload.get(key), list):
                return [p for p in payload[key] if isinstance(p, dict)]
    return []


def _users_of(payload: Any) -> dict[str, dict[str, Any]]:
    idx: dict[str, dict[str, Any]] = {}
    if isinstance(payload, dict):
        idx.update(users_index(payload.get("users")))
        inc = payload.get("includes")
        if isinstance(inc, dict):
            idx.update(users_index(inc.get("users")))
    return idx


def profile_from_user(u: dict[str, Any]) -> dict[str, Any]:
    metrics = u.get("public_metrics") or {}
    last_post_at = None
    mrp = u.get("most_recent_post") or u.get("most_recent_tweet")
    if isinstance(mrp, dict):
        last_post_at = iso(mrp.get("created_at"))
    entities = u.get("entities") or {}
    expanded_url = u.get("url")
    try:
        urls = ((entities.get("url") or {}).get("urls")) or []
        if urls and urls[0].get("expanded_url"):
            expanded_url = urls[0]["expanded_url"]
    except AttributeError:
        pass
    return {
        "user_id": str(u["id"]) if u.get("id") is not None else None,
        "username": u.get("username") or u.get("screen_name"),
        "name": u.get("name"),
        "description": u.get("description"),
        "url": expanded_url,
        "followers_count": metrics.get("followers_count", u.get("followers_count")),
        "following_count": metrics.get("following_count", u.get("following_count")),
        "post_count": metrics.get(
            "post_count", metrics.get("tweet_count", u.get("statuses_count"))
        ),
        "listed_count": metrics.get("listed_count", u.get("listed_count")),
        "created_at": iso(u.get("created_at")),
        "last_post_at": last_post_at or iso(u.get("last_post_at")),
        "verified": u.get("verified"),
        "protected": u.get("protected"),
    }


def _following_users(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        if payload.get("errors") or payload.get("error"):
            raise ValueError("Following export contains errors")
        meta = payload.get("meta") or {}
        if not isinstance(meta, dict) or meta.get("next_token") or payload.get("next_token"):
            raise ValueError("Incomplete following export. Combine all pages before importing.")
        for key in ("data", "users", "following"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
    if not isinstance(payload, list) or any(
        not isinstance(u, dict)
        or not valid_user_id(u.get("id"))
        or not isinstance(u.get("public_metrics") or {}, dict)
        for u in payload
    ):
        raise ValueError("Expected a complete following list of user objects with IDs")
    return payload


def _referenced(post: dict[str, Any]) -> list[dict[str, Any]]:
    refs = post.get("referenced_tweets") or post.get("referenced_posts") or []
    return [r for r in refs if isinstance(r, dict)]


def _post_text(post: dict[str, Any]) -> str:
    note = post.get("note_tweet")
    if isinstance(note, dict) and note.get("text"):
        return str(note["text"])
    return str(post.get("text") or "")


def _post_urls(post: dict[str, Any]) -> list[str]:
    urls: list[str] = []
    for container in (post.get("entities"), (post.get("note_tweet") or {}).get("entities")):
        if isinstance(container, dict):
            for u in container.get("urls") or []:
                if isinstance(u, dict):
                    for f in ("expanded_url", "unwound_url", "url"):
                        if u.get(f):
                            urls.append(str(u[f]))
    return urls


def _included_posts_map(payload: Any) -> dict[str, dict[str, Any]]:
    """Collect included/referenced post dicts from X v2 includes or refPosts maps."""
    out: dict[str, dict[str, Any]] = {}
    if not isinstance(payload, dict):
        return out
    pools: list[Any] = []
    inc = payload.get("includes")
    if isinstance(inc, dict):
        pools += [inc.get("tweets"), inc.get("posts")]
    pools += [
        payload.get("refPosts"),
        payload.get("referenced_posts"),
        payload.get("referenced"),
        payload.get("included_posts"),
    ]
    for pool in pools:
        if isinstance(pool, dict):
            for key, val in pool.items():
                if isinstance(val, dict):
                    pid = str(val.get("id") or key)
                    item = dict(val)
                    item.setdefault("id", pid)
                    out[pid] = item
        elif isinstance(pool, list):
            for val in pool:
                if isinstance(val, dict) and val.get("id"):
                    out[str(val["id"])] = val
    return out


def _post_flags(post: dict[str, Any], text: str) -> tuple[bool, bool, bool]:
    refs = _referenced(post)
    ref_types = {r.get("type") for r in refs}
    is_repost = "retweeted" in ref_types or bool(RT_RE.match(text))
    is_reply = "replied_to" in ref_types or bool(post.get("in_reply_to_user_id"))
    is_quote = "quoted" in ref_types
    return is_repost, is_reply, is_quote


def _record_account_post(
    store: Store, post: dict[str, Any], user_id: str | None, *, source: str
) -> bool:
    pid = post.get("id")
    if not pid or not user_id:
        return False
    text = _post_text(post).strip()
    if not text:
        return False
    is_repost, is_reply, is_quote = _post_flags(post, text)
    metrics = post.get("public_metrics") if isinstance(post.get("public_metrics"), dict) else None
    return store.upsert_account_post(
        str(pid),
        str(user_id),
        created_at=iso(post.get("created_at")),
        text=text,
        is_repost=is_repost,
        is_reply=is_reply,
        is_quote=is_quote,
        metrics=metrics,
        source=source,
    )


# ---------------------------------------------------------------------------
# ingesters
# ---------------------------------------------------------------------------
@dataclass
class IngestStats:
    counts: dict[str, int] = field(default_factory=dict)

    def add(self, key: str, n: int = 1) -> None:
        self.counts[key] = self.counts.get(key, 0) + n


def ingest_following(
    store: Store,
    path: str | Path,
    taken_at: str | None = None,
    declared_count: int | None = None,
) -> int:
    """Store a following snapshot and merge every profile into ``accounts``."""
    payload = read_json(path)
    users = _following_users(payload)
    if not users and Path(path).suffix.lower() == ".jsonl":
        raise ValueError("Empty JSONL export. Use an explicit JSON list for zero follows.")
    if declared_count is None and isinstance(payload, dict):
        meta = payload.get("meta") or {}
        declared_count = meta.get("following_count", payload.get("following_count"))
    if declared_count is not None and int(declared_count) != len({str(u["id"]) for u in users}):
        raise ValueError("Incomplete following export. Unique IDs differ from following_count.")
    taken = iso(taken_at) or (iso(payload.get("fetched_at")) if isinstance(payload, dict) else None)
    if not taken:
        m = DATE_IN_NAME_RE.search(Path(path).name)
        if m:
            taken = iso(m.group(1))
    if not taken:
        taken = (
            datetime.fromtimestamp(Path(path).stat().st_mtime, UTC)
            .replace(microsecond=0)
            .isoformat()
        )
    ids: list[str] = []
    for u in users:
        prof = profile_from_user(u)
        uid = store.upsert_account(prof, observed_at=taken, source="following")
        if uid:
            ids.append(uid)
        for key in ("most_recent_post", "pinned_post", "most_recent_tweet", "pinned_tweet"):
            p = u.get(key)
            if isinstance(p, dict) and uid:
                store.index_post(p.get("id"), uid, prof.get("username"))
                _record_account_post(store, p, uid, source="following")
        if u.get("most_recent_post_id") and uid:
            store.index_post(u.get("most_recent_post_id"), uid, prof.get("username"))
    sid = store.add_snapshot(ids, taken, source=str(path), declared_count=declared_count)
    return sid


def _index_included_posts(store: Store, payload: Any, users: dict[str, dict[str, Any]]) -> None:
    for p in _included_posts_map(payload).values():
        aid = p.get("author_id")
        uname = (users.get(str(aid)) or {}).get("username") if aid else None
        store.index_post(p.get("id"), aid, uname)


def _observed_at(payload: Any, override: str | None) -> str:
    fetched = payload.get("fetched_at") if isinstance(payload, dict) else None
    return iso(override) or iso(fetched) or utcnow()


def _ingest_profiles(
    store: Store, payload: Any, observed_at: str | None, source: str
) -> dict[str, dict[str, Any]]:
    users = _users_of(payload)
    observed = _observed_at(payload, observed_at)
    for user in users.values():
        store.upsert_account(profile_from_user(user), observed_at=observed, source=source)
    if users:
        store.resolve_pending_identities()
    return users


def ingest_activity(
    store: Store, path: str | Path, kind: str, observed_at: str | None = None
) -> dict[str, int]:
    """Ingest likes or bookmarks (``kind`` is ``like`` or ``bookmark``)."""
    if kind not in {"like", "bookmark"}:
        raise ValueError("kind must be 'like' or 'bookmark'")
    payload = read_json(path)
    users = _ingest_profiles(store, payload, observed_at, kind)
    posts = _posts_of(payload)
    _index_included_posts(store, payload, users)
    stats = {"posts": 0, "recorded": 0, "posts_captured": 0, "unresolved_author": 0}
    for p in posts:
        stats["posts"] += 1
        author_id = p.get("author_id")
        author = p.get("author") if isinstance(p.get("author"), dict) else None
        if not author_id and author:
            author_id = author.get("id")
        username = None
        if author_id and str(author_id) in users:
            username = users[str(author_id)].get("username")
        if author and not username:
            username = author.get("username")
        if not author_id and not username:
            username = x_handle_from_url(p.get("url"))
        inferred = not author_id
        if not author_id and p.get("id"):
            indexed = store.post_author(str(p["id"]))
            if indexed and indexed[0]:
                author_id = indexed[0]
                username = indexed[1] or username
        if not author_id and username:
            author_id = store.engagement_recipient(
                kind, username, p.get("id"), iso(p.get("created_at")), kind
            )
        if author_id:
            store.index_post(p.get("id"), str(author_id), username, inferred=inferred)
            if _record_account_post(store, p, str(author_id), source=kind):
                stats["posts_captured"] += 1
        if not author_id and not username:
            stats["unresolved_author"] += 1
            continue
        if store.add_engagement(
            kind,
            user_id=str(author_id) if author_id else None,
            username=username,
            post_id=p.get("id"),
            occurred_at=iso(p.get("created_at")),
            source=kind,
        ):
            stats["recorded"] += 1
    return stats


def _resolve_reference(
    store: Store,
    post: dict[str, Any],
    ref_id: str | None,
    users: dict[str, dict[str, Any]],
    included: dict[str, dict[str, Any]],
) -> tuple[str | None, str | None]:
    """Find the author (id, username) of a referenced post."""
    # 1. referenced post embedded with author
    if ref_id and ref_id in included:
        rp = included[ref_id]
        aid = rp.get("author_id")
        if aid:
            return str(aid), (users.get(str(aid)) or {}).get("username")
    # 2. Indexed IDs survive handle changes, unlike old expanded URLs and RT text.
    if ref_id:
        hit = store.post_author(ref_id)
        if hit and hit[0]:
            return hit
        for url in _post_urls(post):
            m = STATUS_RE.search(url)
            if m and m.group(2) == str(ref_id) and m.group(1).lower() not in RESERVED_PATHS:
                handle = m.group(1).lower()
                return None, handle
        if hit and hit[1]:
            return None, hit[1]
    return None, None


def ingest_posts(
    store: Store, path: str | Path, self_id: str | None = None, observed_at: str | None = None
) -> dict[str, int]:
    """Ingest your own posts and record reposts, replies, quote-posts and mentions."""
    payload = read_json(path)
    users = _ingest_profiles(store, payload, observed_at, "posts")
    posts = _posts_of(payload)
    _index_included_posts(store, payload, users)
    included = _included_posts_map(payload)
    for p in posts:  # own posts may themselves be referenced by later quotes
        if p.get("id") and p.get("author_id"):
            store.index_post(p.get("id"), p.get("author_id"))
    if self_id is None:
        authors = {str(p.get("author_id")) for p in posts if p.get("author_id")}
        self_id = authors.pop() if len(authors) == 1 else None

    stats = {
        "posts": 0,
        "repost": 0,
        "reply": 0,
        "quote": 0,
        "mention": 0,
        "original": 0,
        "quote_unresolved": 0,
        "reply_unresolved": 0,
        "posts_captured": 0,
    }
    for rp in included.values():
        aid = rp.get("author_id")
        if aid and str(aid) != str(self_id):
            if _record_account_post(store, rp, str(aid), source="posts_ref"):
                stats["posts_captured"] += 1
    for p in posts:
        stats["posts"] += 1
        when = iso(p.get("created_at"))
        pid = str(p.get("id")) if p.get("id") else None
        refs = _referenced(p)
        kinds = {r.get("type"): str(r.get("id")) for r in refs if r.get("id")}
        if pid:
            for ref_type, kind in (
                ("retweeted", "repost"),
                ("quoted", "quote"),
                ("replied_to", "reply"),
            ):
                if ref_type in kinds and not (kind == "reply" and p.get("in_reply_to_user_id")):
                    store.track_reference(pid, kind, kinds[ref_type], self_id, when)
        text = _post_text(p)
        handled = False
        if "retweeted" in kinds:
            handled = True
            m = RT_RE.match(str(p.get("text") or ""))
            aid, uname = _resolve_reference(store, p, kinds["retweeted"], users, included)
            if not aid and uname:
                aid = store.engagement_recipient("repost", uname, pid, when, "posts")
            if m and not aid:
                # An expanded URL may name an unknown former handle.
                uname = m.group(1).lower()
                aid = store.engagement_recipient("repost", uname, pid, when, "posts")
            if (aid or uname) and (not aid or str(aid) != str(self_id)):
                inserted = store.add_engagement(
                    "repost",
                    user_id=aid,
                    username=uname,
                    post_id=pid,
                    occurred_at=when,
                    source="posts",
                )
                stats["repost"] += int(inserted)
        if "quoted" in kinds:
            handled = True
            aid, uname = _resolve_reference(store, p, kinds["quoted"], users, included)
            if not aid and uname:
                aid = store.engagement_recipient("quote", uname, pid, when, "posts")
            if (aid or uname) and (not aid or str(aid) != str(self_id)):
                inserted = store.add_engagement(
                    "quote",
                    user_id=aid,
                    username=uname,
                    post_id=pid,
                    occurred_at=when,
                    source="posts",
                )
                stats["quote"] += int(inserted)
            elif not (aid or uname):
                stats["quote_unresolved"] += 1
                store.conn.execute(
                    "INSERT OR IGNORE INTO engagements(user_id, username, kind, post_id, "
                    "occurred_at, source) VALUES(NULL, NULL, 'quote_unresolved', ?, ?, 'posts')",
                    (pid, when),
                )
        if "replied_to" in kinds or p.get("in_reply_to_user_id"):
            handled = True
            aid = str(p["in_reply_to_user_id"]) if p.get("in_reply_to_user_id") else None
            uname = None
            if not aid and "replied_to" in kinds:
                aid, uname = _resolve_reference(store, p, kinds["replied_to"], users, included)
            if not aid and not uname:
                m = re.match(r"^\s*@([A-Za-z0-9_]{1,20})", text)
                if m:
                    uname = m.group(1).lower()
            if not aid and uname:
                aid = store.engagement_recipient("reply", uname, pid, when, "posts")
            if (aid or uname) and (not aid or str(aid) != str(self_id)):
                inserted = store.add_engagement(
                    "reply",
                    user_id=aid,
                    username=uname,
                    post_id=pid,
                    occurred_at=when,
                    source="posts",
                )
                stats["reply"] += int(inserted)
            elif not (aid or uname):
                stats["reply_unresolved"] += 1
        if not handled:
            stats["original"] += 1
        # mentions in original posts / quotes / replies
        mentions = ((p.get("entities") or {}).get("mentions")) or []
        rt = RT_RE.match(str(p.get("text") or ""))
        for men in mentions:
            if not isinstance(men, dict):
                continue
            uname = (men.get("username") or "").lower()
            aid = str(men["id"]) if men.get("id") else None
            if not uname and not aid:
                continue
            if "retweeted" in kinds and rt and uname == rt.group(1).lower():
                continue
            if not aid and uname:
                aid = store.engagement_recipient("mention", uname, pid, when, "posts")
            if aid and self_id and aid == str(self_id):
                continue
            inserted = store.add_engagement(
                "mention",
                user_id=aid,
                username=uname,
                post_id=pid,
                occurred_at=when,
                source="posts",
            )
            stats["mention"] += int(inserted)
    return stats


_ENVELOPE_KEYS = {
    "data",
    "posts",
    "tweets",
    "users",
    "includes",
    "meta",
    "errors",
    "count",
    "fetched_at",
    "next_token",
}


def ingest_account_posts(
    store: Store, path: str | Path, observed_at: str | None = None
) -> dict[str, int]:
    """Ingest authored/observed posts for accounts into account_posts.

    Accepted shapes:
    * JSONL of post objects
    * JSON list of post objects
    * {"data": [...], "includes": {"users": [...]}} (raw X API v2 timeline)
    * {"posts": [...]} or {"tweets": [...]}
    * {handle_or_user_id: [posts...]} mapping
    """
    payload = read_json(path)
    users = _ingest_profiles(store, payload, observed_at, "account_posts")
    _index_included_posts(store, payload, users)

    entries: list[tuple[str | None, dict[str, Any]]] = []
    if isinstance(payload, list):
        entries = [(None, p) for p in payload if isinstance(p, dict)]
    elif isinstance(payload, dict):
        if any(isinstance(payload.get(k), list) for k in ("data", "posts", "tweets")):
            entries = [(None, p) for p in _posts_of(payload)]
        else:
            for key, val in payload.items():
                if key in _ENVELOPE_KEYS:
                    continue
                if isinstance(val, list):
                    for p in val:
                        if isinstance(p, dict):
                            entries.append((str(key), p))
                elif isinstance(val, dict) and any(
                    isinstance(val.get(k), list) for k in ("data", "posts", "tweets")
                ):
                    for p in _posts_of(val):
                        entries.append((str(key), p))

    stats = {"posts": 0, "stored": 0, "unresolved_author": 0}
    for hint, p in entries:
        stats["posts"] += 1
        author_id = p.get("author_id")
        author = p.get("author") if isinstance(p.get("author"), dict) else None
        if not author_id and author:
            author_id = author.get("id")
        username = None
        if author_id and str(author_id) in users:
            username = users[str(author_id)].get("username")
        if not username and author:
            username = author.get("username")
        if not author_id and hint:
            author_id, hint_handle = identifier(hint)
            username = username or hint_handle
        if not author_id and not username:
            username = x_handle_from_url(p.get("url"))
        inferred = not author_id
        if not author_id and p.get("id"):
            indexed = store.post_author(str(p["id"]))
            if indexed and indexed[0]:
                author_id = indexed[0]
                username = indexed[1] or username
        if not author_id and username:
            acct = store.account_by_username(username)
            author_id = acct["user_id"] if acct else None
        if not author_id:
            stats["unresolved_author"] += 1
            continue
        store.index_post(p.get("id"), str(author_id), username, inferred=inferred)
        if _record_account_post(store, p, str(author_id), source="account_posts"):
            stats["stored"] += 1
    return stats


def ingest_raw_dir(store: Store, directory: str | Path) -> dict[str, Any]:
    """Auto-detect and ingest raw export files in a directory."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"raw directory not found: {root}")
    files = sorted(
        (p for p in root.iterdir() if p.is_file() and not p.name.startswith(".")),
        key=lambda p: (p.name.lower(), p.stat().st_mtime),
    )
    following_files: list[Path] = []
    other_files: list[Path] = []
    for p in files:
        low = p.name.lower()
        if low.startswith("following") and p.suffix.lower() in {".json", ".jsonl"}:
            following_files.append(p)
        else:
            other_files.append(p)

    def _snap_key(p: Path) -> tuple[str, float, str]:
        m = DATE_IN_NAME_RE.search(p.name)
        return (m.group(1) if m else "9999-99-99", p.stat().st_mtime, p.name)

    out: dict[str, Any] = {}
    for p in sorted(following_files, key=_snap_key):
        out.setdefault("snapshots", []).append(ingest_following(store, p))

    own_posts: list[Path] = []
    decision_files: list[Path] = []
    for p in other_files:
        low = p.name.lower()
        ext = p.suffix.lower()
        if ext in {".json", ".jsonl"}:
            if "like" in low:
                out.setdefault("likes", []).append(ingest_activity(store, p, "like"))
            elif "bookmark" in low:
                out.setdefault("bookmarks", []).append(ingest_activity(store, p, "bookmark"))
            elif "account_posts" in low or "timeline" in low:
                out.setdefault("account_posts", []).append(ingest_account_posts(store, p))
            elif "dm_save" in low:
                out.setdefault("readwise_dm_saves", []).append(ingest_readwise_dm_saves(store, p))
            elif "highlight" in low:
                out.setdefault("readwise_highlights", []).append(
                    ingest_readwise_highlights(store, p)
                )
            elif "reader" in low:
                out.setdefault("reader_docs", []).append(ingest_reader_docs(store, p))
            elif "post" in low:
                # Defer references until every timeline and activity file has
                # populated the author index, including other own-post exports.
                payload = read_json(p)
                _index_included_posts(store, payload, _users_of(payload))
                for post in _posts_of(payload):
                    store.index_post(post.get("id"), post.get("author_id"))
                own_posts.append(p)
            elif "dm" in low:
                out.setdefault("dms", []).append(ingest_dms(store, p))
            elif "never_touch" in low:
                out.setdefault("never_touch_ignored", []).append(
                    {"path": p.name, "note": "deprecated: never_touch lists are ignored"}
                )
            elif "known_identity" in low:
                out.setdefault("known_identity", []).append(
                    ingest_handle_list(store, p, "known_identity")
                )
        elif ext == ".csv":
            if "decision" in low or "suggested_log" in low:
                decision_files.append(p)
            elif "never_touch" in low:
                out.setdefault("never_touch_ignored", []).append(
                    {"path": p.name, "note": "deprecated: never_touch lists are ignored"}
                )
            elif "known_identity" in low:
                out.setdefault("known_identity", []).append(
                    ingest_handle_list(store, p, "known_identity")
                )
        elif ext == ".txt":
            if "never_touch" in low:
                out.setdefault("never_touch_ignored", []).append(
                    {"path": p.name, "note": "deprecated: never_touch lists are ignored"}
                )
            elif "known_identity" in low:
                out.setdefault("known_identity", []).append(
                    ingest_handle_list(store, p, "known_identity")
                )
    for path in own_posts:
        out.setdefault("posts", []).append(ingest_posts(store, path))
    for path in decision_files:
        out.setdefault("decisions", []).append(ingest_decisions(store, path))
    return out


def ingest_dms(store: Store, path: str | Path) -> int:
    """Ingest DM interaction records: ``[{"handle"|"user_id", "ts", "post_id"?}]``.

    Only the fact and time of interaction is stored, never message content.
    """
    payload = read_json(path)
    items = payload if isinstance(payload, list) else (payload.get("dms") or [])
    n = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        uid = item.get("user_id") or item.get("id")
        handle = item.get("handle") or item.get("username")
        if not uid and not handle:
            continue
        if store.add_engagement(
            "dm",
            user_id=str(uid) if uid else None,
            username=handle,
            post_id=str(item["post_id"]) if item.get("post_id") else None,
            occurred_at=iso(item.get("ts") or item.get("created_at")),
            source="dm",
        ):
            n += 1
    return n


# ---------------------------------------------------------------------------
# Readwise
# ---------------------------------------------------------------------------
class EntityResolver:
    """Resolve Readwise authors to X accounts by handle, name, then domain."""

    def __init__(self, store: Store):
        self.by_handle = store.historical_handles()
        self.by_name: dict[str, set[str]] = {}
        self.by_domain: dict[str, set[str]] = {}
        for a in store.all_accounts():
            uid = a["user_id"]
            nm = normalize_name(a.get("name"))
            if nm:
                self.by_name.setdefault(nm, set()).add(uid)
            dom = domain_of(a.get("url"))
            if dom:
                self.by_domain.setdefault(dom, set()).add(uid)

    def resolve(
        self,
        handle: str | None = None,
        name: str | None = None,
        urls: Iterable[str | None] = (),
    ) -> tuple[str | None, str | None, str | None]:
        """Return (user_id, username, resolved_by)."""
        if handle:
            h = handle.lstrip("@").lower()
            if h in self.by_handle:
                return self.by_handle[h], h, "handle"
        for u in urls:
            h = x_handle_from_url(u)
            if h and h in self.by_handle:
                return self.by_handle[h], h, "handle_url"
        nm = normalize_name(name)
        if nm and len(nm) >= 3:
            ids = self.by_name.get(nm)
            if ids and len(ids) == 1:
                return next(iter(ids)), None, "name"
            # "Name (@handle)" or "Name on X"
            m = re.search(r"@([A-Za-z0-9_]{1,20})", str(name or ""))
            if m and m.group(1).lower() in self.by_handle:
                h = m.group(1).lower()
                return self.by_handle[h], h, "handle"
        for u in urls:
            dom = domain_of(u)
            if dom:
                ids = self.by_domain.get(dom)
                if ids and len(ids) == 1:
                    return next(iter(ids)), None, "domain"
        if handle:
            return None, handle.lstrip("@").lower(), None
        return None, None, None


def _book_meta_lookup(book_meta: Any) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if isinstance(book_meta, dict):
        for k, v in book_meta.items():
            if isinstance(v, dict):
                out[str(k)] = v
    elif isinstance(book_meta, list):
        for v in book_meta:
            if isinstance(v, dict) and v.get("id") is not None:
                out[str(v["id"])] = v
    return out


def ingest_readwise_highlights(store: Store, path: str | Path) -> dict[str, int]:
    payload = read_json(path)
    if isinstance(payload, dict):
        highlights = payload.get("highlights") or payload.get("results") or []
        books = _book_meta_lookup(payload.get("book_meta") or payload.get("books"))
    else:
        highlights, books = payload, {}
    resolver = EntityResolver(store)
    stats = {"highlights": 0, "sources": 0, "resolved": 0}
    seen: set[str] = set()
    for h in highlights:
        if not isinstance(h, dict):
            continue
        stats["highlights"] += 1
        book = books.get(str(h.get("book_id")), {})
        source_url = h.get("book_source_url") or book.get("source_url") or h.get("url")
        key = canonical_source_key(source_url, doc_id=h.get("book_id"))
        if key is None:
            key = f"hl:{h.get('id')}"
        author = h.get("book_author") or book.get("author")
        handle = x_handle_from_url(source_url)
        if not handle and author and str(author).startswith("@"):
            handle = str(author).lstrip("@")
        title = h.get("book_title") or book.get("title")
        name = author
        if not name and title:
            # X threads are often titled "<Name> on X: ..." or "Thread by <Name>"
            m = re.match(r"\s*(?:Thread by )?(.+?)(?: on (?:X|Twitter))?(?::|$)", str(title))
            name = m.group(1) if m else None
        uid, uname, how = resolver.resolve(
            handle=handle, name=name, urls=[source_url, h.get("url")]
        )
        store.add_readwise_save(
            key,
            "highlight",
            user_id=uid,
            username=uname or handle,
            author_name=name,
            author_domain=domain_of(source_url),
            saved_at=iso(h.get("highlighted_at") or h.get("updated")),
            resolved_by=how,
        )
        if key not in seen:
            seen.add(key)
            stats["sources"] += 1
            if uid:
                stats["resolved"] += 1
    return stats


def ingest_reader_docs(store: Store, path: str | Path) -> dict[str, int]:
    payload = read_json(path)
    if isinstance(payload, dict):
        docs = payload.get("docs") or payload.get("results") or []
    else:
        docs = payload
    resolver = EntityResolver(store)
    stats = {"docs": 0, "resolved": 0}
    for d in docs:
        if not isinstance(d, dict) or d.get("is_deleted"):
            continue
        stats["docs"] += 1
        src = d.get("source_url") or d.get("url")
        key = canonical_source_key(src, doc_id=d.get("id"))
        if key is None:
            continue
        handle = x_handle_from_url(src)
        author = d.get("author")
        uid, uname, how = resolver.resolve(handle=handle, name=author, urls=[src, d.get("url")])
        store.add_readwise_save(
            key,
            "reader",
            user_id=uid,
            username=uname or handle,
            author_name=author,
            author_domain=domain_of(src),
            saved_at=iso(d.get("saved_at") or d.get("created_at")),
            resolved_by=how,
        )
        if uid:
            stats["resolved"] += 1
    return stats


def ingest_readwise_dm_saves(store: Store, path: str | Path) -> dict[str, int]:
    """Ingest saves recorded from DM/share links: ``[{"handle", "post_id", "ts"}]``."""
    payload = read_json(path)
    items = payload if isinstance(payload, list) else (payload.get("saves") or [])
    resolver = EntityResolver(store)
    stats = {"saves": 0, "resolved": 0}
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        stats["saves"] += 1
        handle = item.get("handle") or item.get("username")
        key = canonical_source_key(item.get("url"), post_id=item.get("post_id"))
        if key is None:
            key = f"dm:{i}:{item.get('ts')}"
        if item.get("user_id"):
            if not valid_user_id(item["user_id"]):
                raise ValueError("Invalid Readwise user ID")
            uid, uname, how = str(item["user_id"]), handle, "user_id"
        else:
            uid, uname, how = resolver.resolve(handle=handle, name=item.get("name"))
        store.add_readwise_save(
            key,
            "dm",
            user_id=uid,
            username=uname or (handle.lower() if handle else None),
            author_name=item.get("name"),
            saved_at=iso(item.get("ts")),
            resolved_by=how,
        )
        if uid:
            stats["resolved"] += 1
    return stats


def deduplicated_save_counts(store: Store) -> dict[str, dict[str, Any]]:
    """Per-account count of distinct canonical sources saved, across all origins."""
    per: dict[str, dict[str, Any]] = {}
    unresolved_by_key: dict[str, str] = {}
    rows = store.readwise_saves()
    # A source resolved in one origin lends its identity to the same source in others.
    for r in rows:
        if r["user_id"]:
            unresolved_by_key[r["source_key"]] = r["user_id"]
    handle_to_id = store.historical_handles()
    for r in rows:
        uid = r["user_id"] or unresolved_by_key.get(r["source_key"])
        if not uid and r["username"]:
            uid = handle_to_id.get(r["username"].lower())
        if not uid:
            continue
        slot = per.setdefault(uid, {"sources": set(), "last_saved_at": None, "origins": set()})
        slot["sources"].add(r["source_key"])
        slot["origins"].add(r["origin"])
        if r["saved_at"] and (
            slot["last_saved_at"] is None or r["saved_at"] > slot["last_saved_at"]
        ):
            slot["last_saved_at"] = r["saved_at"]
    return {
        uid: {
            "saves": len(v["sources"]),
            "last_saved_at": v["last_saved_at"],
            "origins": sorted(v["origins"]),
        }
        for uid, v in per.items()
    }


# ---------------------------------------------------------------------------
# decisions
# ---------------------------------------------------------------------------
STATUS_MAP = {
    "kept": "keep",
    "keep": "keep",
    "unfollowed": "cut",
    "cut": "cut",
    "unfollow": "cut",
    "approved_cut": "approved_cut",
    "never_touch": "never_touch",
    "protected": "never_touch",
    "known_identity": "known_identity",
    "known": "known_identity",
    "never-touch": "never_touch",
}


def ingest_decisions(store: Store, path: str | Path, wave: str | None = None) -> dict[str, int]:
    """Ingest a decision log CSV (``date,handle,user_id,status``) or JSON list."""
    p = Path(path)
    if p.suffix == ".csv":
        with p.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    else:
        payload = read_json(p)
        rows = payload if isinstance(payload, list) else payload.get("decisions") or []
    stats: dict[str, int] = {}
    # Date-only logs can contain multiple corrections on the same day. Keep
    # the final training choice for a tied identity/time, independent of flags.
    final = {}
    for r in rows:
        status = str(r.get("status") or r.get("decision") or "").strip().lower()
        decision = STATUS_MAP.get(status)
        if not decision:
            stats["skipped"] = stats.get("skipped", 0) + 1
            continue
        uid = r.get("user_id") or r.get("id")
        handle = r.get("handle") or r.get("username")
        if not uid and handle:
            uid = store.historical_owner(handle)
        when = iso(r.get("date") or r.get("decided_at"))
        key = (
            str(uid) if uid else handle_token(handle or ""),
            when,
            decision if decision in {"known_identity", "never_touch"} else "label",
        )
        final[key] = (r, uid, handle, decision, when)
    for r, uid, handle, decision, when in final.values():
        changed = store.add_decision(
            decision,
            user_id=str(uid) if uid not in (None, "") else None,
            username=handle,
            decided_at=when,
            wave=r.get("wave") or wave or (r.get("date") or None),
            note=r.get("note"),
        )
        outcome = decision if changed else "unchanged"
        stats[outcome] = stats.get(outcome, 0) + 1
    return stats


def ingest_handle_list(store: Store, path: str | Path, decision: str) -> dict[str, int]:
    """Record identity facts from JSON, JSONL, CSV or one identifier per line."""
    p = Path(path)
    items: list[Any]
    if p.suffix.lower() in {".json", ".jsonl"}:
        items = read_json(p)
        if not isinstance(items, list):
            raise ValueError("Expected a list of identities")
    else:
        with p.open(encoding="utf-8-sig", newline="") as fh:
            rows = [r for r in csv.reader(fh) if any(cell.strip() for cell in r)]
        header = [field.strip().lower() for field in rows[0]] if rows else []
        if {"handle", "username", "user_id", "id"}.intersection(header):
            items = [dict(zip(header, row, strict=False)) for row in rows[1:]]
        else:
            items = [row[0] for row in rows]

    counts = {"resolved": 0, "unresolved": 0, "invalid": 0}
    for item in items:
        try:
            if isinstance(item, dict):
                uid = item.get("user_id") or item.get("id")
                handle = item.get("handle") or item.get("username")
                if uid:
                    uid, _ = identifier(str(uid))
                    if not uid:
                        raise ValueError("Invalid user ID")
                    handle = None
                elif isinstance(handle, str):
                    _, handle = identifier(handle_token(handle))
                else:
                    raise ValueError("Missing identity")
            elif type(item) in (str, int):
                uid, handle = identifier(str(item))
            else:
                raise ValueError("Invalid identity")
        except ValueError:
            counts["invalid"] += 1
            continue
        if handle:
            uid = store.historical_owner(handle)
        store.add_decision(decision, user_id=uid, username=handle)
        counts["resolved" if uid and store.get_account(uid) else "unresolved"] += 1
    return counts


def set_live_following(store: Store, count: int, fetched_at: str | None = None) -> None:
    """Record a freshly fetched live following count (e.g. from the profile)."""
    store.set_meta("live_following_count", int(count))
    store.set_meta("live_following_fetched_at", iso(fetched_at) or utcnow())
