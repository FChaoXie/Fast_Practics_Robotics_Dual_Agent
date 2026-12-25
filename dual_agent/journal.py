"""One offline station per database. Unsettled writes block subsequent submissions."""
import json
import sqlite3
from .monitor import current

def encode(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(",",":"),allow_nan=False)

class Journal:
    def __init__(self,path=":memory:"):
        self.db=sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self._batch=[]
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS runs(
            job TEXT PRIMARY KEY, goal TEXT, station TEXT, status TEXT, note TEXT);
        CREATE TABLE IF NOT EXISTS events(
            id INTEGER PRIMARY KEY, job TEXT, payload TEXT);
        CREATE TABLE IF NOT EXISTS commands(
            action TEXT PRIMARY KEY, job TEXT, state TEXT, binding TEXT);
        CREATE UNIQUE INDEX IF NOT EXISTS one_pending
            ON commands((1)) WHERE state IN ('pending','unknown');
        """)
    def close(self):
        with self.db:
            self._flush()
        self.db.close()

    def open_job(self,job,goal,station,*,resume=False):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row=self.db.execute("SELECT goal,station,status,note FROM runs WHERE job=?",(job,)).fetchone()
            if row:
                if row[:2]!=(goal,station):
                    raise ValueError("job id already bound")
                if resume and station=="local_rgbd" and row[2] in ("WAITING_FOR_INPUT","DEGRADED","REVIEW_PENDING"):
                    self.db.execute("UPDATE runs SET status='RUNNING',note='' WHERE job=?",(job,))
                    return None
                if row[2]=="RUNNING":
                    return ("RECONCILE","incomplete_run")
                return row[2:]
            if resume:
                raise ValueError("Cannot resume unknown job")
            if self.db.execute("SELECT 1 FROM commands WHERE state IN ('pending','unknown')").fetchone():
                return ("RECONCILE","unresolved_command")
            self.db.execute("INSERT INTO runs VALUES(?,?,?,'RUNNING','')",(job,goal,station))
        return None

    def log(self,job,kind,**fields):
        self._batch.append((job,encode({"event":kind,**fields})))
        trace = current.get()
        if trace:
            trace.emit("journal",name=kind,details=fields)
        if len(self._batch)>=256:
            with self.db:
                self._flush()

    def _flush(self):
        if self._batch:
            self.db.executemany("INSERT INTO events(job,payload) VALUES(?,?)",self._batch)
            self._batch.clear()

    def reserve(self,job,action,binding):
        with self.db:
            self.db.execute("INSERT INTO commands VALUES(?,?,'pending',?)",(action,job,encode(binding)))
            self._flush()

    def unsettled(self,job):
        return self.db.execute("SELECT 1 FROM commands WHERE job=? AND state IN ('pending','unknown')",
                               (job,)).fetchone() is not None

    def settle(self,action,state):
        if state not in ("verified","not_sent","unknown"):
            raise ValueError(state)
        with self.db:
            n=self.db.execute("UPDATE commands SET state=? WHERE action=? AND state='pending'",
                              (state,action)).rowcount
            if n!=1:
                raise RuntimeError("Unknown or already settled command")
            self._flush()

    def finish(self,job,status,note):
        with self.db:
            self.db.execute("UPDATE runs SET status=?,note=? WHERE job=?",(status,note,job))
            self._flush()

    def events(self,job):
        return [json.loads(x[0]) for x in self.db.execute(
            "SELECT payload FROM events WHERE job=? ORDER BY id",(job,))]+[
                json.loads(payload) for key,payload in self._batch if key==job]
