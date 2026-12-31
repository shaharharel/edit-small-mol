"""Single central dispatch ledger on the Mac. Never instantiate independently on workers."""

import sqlite3, json, time, hashlib, os
from pathlib import Path


class Registry:
    def __init__(self, path):
        self.db = sqlite3.connect(path, isolation_level=None, timeout=20)
        self.db.executescript("""
  PRAGMA journal_mode=WAL;
  CREATE TABLE IF NOT EXISTS work(id TEXT PRIMARY KEY, owner TEXT, payload TEXT, state TEXT, job TEXT, retries INTEGER, updated REAL);
  CREATE TABLE IF NOT EXISTS owned(stage TEXT, model TEXT, fingerprint TEXT, query TEXT, id TEXT, PRIMARY KEY(stage, model, fingerprint, query));
  CREATE TABLE IF NOT EXISTS history(id TEXT, event TEXT, proof TEXT, updated REAL);
  """)

    def reserve(self, owner, scope, name, checkpoint, ids, lo, hi, external=0):
        if (
            owner not in ("a", "b", "biu")
            or len(ids) != len(set(ids))
            or not 0 <= lo < hi <= len(ids)
        ):
            raise ValueError("assignment")
        payload = dict(
            owner=owner,
            scope=scope,
            name=name,
            checkpoint=checkpoint,
            ids=ids[lo:hi],
            bounds=[lo, hi],
        )
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        self.db.execute("BEGIN IMMEDIATE")
        try:
            live = self.db.execute(
                "SELECT COUNT(*) FROM work WHERE owner=? AND state NOT IN ('verified','abandoned')",
                (owner,),
            ).fetchone()[0]
            if external < 0 or live + external >= (8 if owner == "biu" else 1):
                raise RuntimeError("lane full")
            self.db.execute(
                "INSERT INTO work VALUES(?,?,?,'claimed',NULL,0,?)",
                (key, owner, json.dumps(payload), time.time()),
            )
            self.db.executemany(
                "INSERT INTO owned VALUES(?,?,?,?,?)",
                [(scope, name, checkpoint, q, key) for q in payload["ids"]],
            )
            self.db.execute(
                "INSERT INTO history VALUES(?,?,?,?)",
                (key, "claimed", owner, time.time()),
            )
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise
        return key, payload

    def transition(self, key, event, proof):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            state, retries = self.db.execute(
                "SELECT state,retries FROM work WHERE id=?", (key,)
            ).fetchone()
            edges = {
                "claimed": ["submitted", "abandoned"],
                "submitted": ["active", "verified", "failed", "held"],
                "held": ["abandoned", "submitted"],
                "active": ["failed", "verified"],
                "failed": ["retry", "abandoned"],
                "retry": ["submitted"],
            }
            if event not in edges.get(state, []) or not proof:
                raise ValueError("missing proof or illegal transition")
            if event == "abandoned":
                if not proof.get("no_live_owner") or not proof.get(
                    "outputs_reconciled"
                ):
                    raise ValueError("unresolved owner")
                self.db.execute("DELETE FROM owned WHERE id=?", (key,))
            if event == "active" and proof.get("observed_count", 0) <= 0:
                raise ValueError("progress not observed")
            if event == "verified" and not proof.get("sha256"):
                raise ValueError("fingerprint required")
            if event == "retry":
                if (
                    retries >= 2
                    or proof.get("cause") not in ("preempted", "transport", "timeout")
                    or not proof.get("outputs_reconciled")
                    or not proof.get("no_live_owner")
                ):
                    raise ValueError("unsafe retry")
                retries += 1
            self.db.execute(
                "UPDATE work SET state=?,retries=?,job=coalesce(?,job),updated=? WHERE id=?",
                (event, retries, proof.get("job"), time.time(), key),
            )
            self.db.execute(
                "INSERT INTO history VALUES(?,?,?,?)",
                (key, event, json.dumps(proof), time.time()),
            )
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise
