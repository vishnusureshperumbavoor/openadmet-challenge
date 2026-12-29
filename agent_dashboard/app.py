#!/usr/bin/env python3
"""Read-only multi-agent dashboard for this repository.

Shows OpenCode sessions in this directory, manual per-agent status files under
agent_dashboard/agents/*.json, local metric reports, submission artefacts,
JarvisLabs run status for run_ids named in those status files, and (on demand)
the live OpenADMET Phare leaderboard rows for this user.

No endpoint modifies sessions, files, GPU instances, or submissions.
"""

from __future__ import annotations

import csv
import html
import io
import json
import os
import shutil
import sqlite3
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DASH = Path(__file__).resolve().parent
DB_PATH = Path.home() / ".local/share/opencode/opencode.db"
WORK = ROOT / "work"
SUBMISSION = ROOT / "submission"
AGENTS_DIR = DASH / "agents"
HF_BASE = "https://openadmet-phare-challenge.hf.space"
_lb_cache: dict = {"at": 0.0, "data": None}


def iso(ms) -> str | None:
    if not ms:
        return None
    try:
        return datetime.fromtimestamp(float(ms) / 1000).astimezone().isoformat(timespec="seconds")
    except Exception:
        return None


def file_iso(p: Path) -> str:
    return datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(timespec="seconds")


def clean(text: object, limit: int = 280) -> str:
    s = " ".join(str(text or "").split())
    return s[:limit] + ("…" if len(s) > limit else "")


def load_json(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def manual_agents() -> list[dict]:
    out = []
    if AGENTS_DIR.exists():
        for p in sorted(AGENTS_DIR.glob("*.json")):
            d = load_json(p)
            if isinstance(d, dict):
                d["_file"] = p.name
                d["_updated"] = file_iso(p)
                out.append(d)
    return out


def jl_status(run_id: str) -> dict | None:
    if not run_id or not shutil.which("jl"):
        return None
    try:
        r = subprocess.run(
            ["jl", "run", "status", run_id, "--json"],
            capture_output=True, text=True, timeout=8,
        )
        if r.returncode != 0:
            return {"run_id": run_id, "error": clean(r.stderr or r.stdout, 200)}
        d = json.loads(r.stdout)
        return {
            "run_id": d.get("run_id", run_id),
            "state": d.get("state"),
            "instance_status": d.get("instance_status"),
            "cost": d.get("instance_cost"),
            "exit_code": d.get("exit_code"),
            "started_at": d.get("started_at"),
        }
    except Exception as e:  # dashboard must stay up if jl is slow/absent
        return {"run_id": run_id, "error": clean(e, 200)}


def sessions() -> tuple[list[dict], str | None]:
    if not DB_PATH.exists():
        return [], f"OpenCode DB not found at {DB_PATH}"
    try:
        con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        rows = list(con.execute(
            "select id,title,agent,model,time_created,time_updated,time_idle,idle_outcome "
            "from session_v2 where directory=? order by time_updated desc limit 12",
            (str(ROOT),),
        ))
        ids = [r["id"] for r in rows]
        latest_text: dict[str, str] = {}
        latest_tool: dict[str, dict] = {}
        if ids:
            ph = ",".join("?" * len(ids))
            parts = con.execute(
                f"select session_id,type,time_created,data from session_part "
                f"where session_id in ({ph}) order by time_created desc limit 1200",
                ids,
            )
            for pr in parts:
                sid = pr["session_id"]
                try:
                    data = json.loads(pr["data"]) if pr["data"] else {}
                except Exception:
                    data = {}
                if pr["type"] == "text" and sid not in latest_text and data.get("text"):
                    latest_text[sid] = clean(data["text"])
                elif pr["type"] == "tool" and sid not in latest_tool:
                    st = data.get("state") or {}
                    inp = st.get("input") or {}
                    latest_tool[sid] = {
                        "name": data.get("name"),
                        "status": st.get("status"),
                        "command": clean(inp.get("command") if isinstance(inp, dict) else "", 220),
                    }
                if len(latest_text) == len(ids) and len(latest_tool) == len(ids):
                    break
        out = []
        for r in rows:
            d = dict(r)
            tool = latest_tool.get(d["id"]) or {}
            if tool.get("status") == "running":
                derived = "running"
            elif d.get("idle_outcome"):
                derived = d["idle_outcome"]
            else:
                derived = "unknown"
            out.append({
                "id": d["id"],
                "title": d["title"],
                "agent": d["agent"],
                "model": d["model"],
                "created": iso(d["time_created"]),
                "updated": iso(d["time_updated"]),
                "idle_at": iso(d["time_idle"]),
                "idle_outcome": d.get("idle_outcome"),
                "derived_status": derived,
                "latest_text": latest_text.get(d["id"], ""),
                "latest_tool": tool,
            })
        return out, None
    except Exception as e:
        return [], clean(e, 300)


def reports() -> list[dict]:
    specs = [
        ("work/baseline_cv.json", ["regression.mean.MA_RAE", "classification.mean.MCC"]),
        ("work/cv_both.json", ["regression.mean.MA_RAE", "classification.mean.MCC"]),
        ("work/blend_report.json", ["regression.HLM_CLint.rae_blend", "regression.MDCK-MDR1_Papp.rae_blend",
                                    "regression.PPB_fu.rae_blend", "regression.RPTEC_Cytotoxicity.rae_blend",
                                    "classification.mcc_gnn", "classification.mcc_baseline"]),
        ("work/herg_improved_report.json", ["best_oof_mcc", "best_method"]),
    ]
    out = []
    for rel, paths in specs:
        p = ROOT / rel
        if not p.exists():
            continue
        d = load_json(p) or {}
        metrics = {}
        for path in paths:
            cur = d
            ok = True
            for part in path.split("."):
                if isinstance(cur, dict) and part in cur:
                    cur = cur[part]
                else:
                    ok = False
                    break
            if ok:
                metrics[path] = cur
        if "blend_report.json" in rel and isinstance(d.get("regression"), dict):
            vals = [v.get("rae_blend") for v in d["regression"].values()
                    if isinstance(v, dict) and isinstance(v.get("rae_blend"), (int, float))]
            if vals:
                metrics["regression_macro_blend"] = round(sum(vals) / len(vals), 4)
        out.append({"file": rel, "updated": file_iso(p), "metrics": metrics})
    return out


def submissions() -> list[dict]:
    out = []
    if SUBMISSION.exists():
        for p in sorted(SUBMISSION.glob("*.csv"), key=lambda x: x.stat().st_mtime, reverse=True):
            out.append({"name": p.name, "size": p.stat().st_size, "updated": file_iso(p)})
    return out


def _gradio_csv(api_name: str) -> tuple[list[dict], str]:
    req = urllib.request.Request(
        HF_BASE + f"/gradio_api/call/{api_name}",
        data=json.dumps({"data": []}).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        event_id = json.load(r)["event_id"]
    with urllib.request.urlopen(HF_BASE + f"/gradio_api/call/{api_name}/{event_id}", timeout=120) as r:
        body = r.read().decode()
    for line in body.splitlines():
        if line.startswith("data:"):
            data = json.loads(line[5:])
            url = data[1]["url"]
            note = data[2] if len(data) > 2 else ""
            text = urllib.request.urlopen(url, timeout=60).read().decode()
            return list(csv.DictReader(io.StringIO(text))), str(note)
    raise RuntimeError(f"no data returned by {api_name}")


def leaderboard() -> dict:
    now = time.time()
    if _lb_cache["data"] is not None and now - _lb_cache["at"] < 60:
        return _lb_cache["data"]
    result = {"checked": datetime.now(timezone.utc).isoformat()}

    def summarise(rows, metric):
        def is_user(r):
            u = str(r.get("Username", "")).lower()
            return "vishnu" in u or u.strip() in {"vsp labs", "vsp"}
        hits = [r for r in rows if is_user(r)]
        vals = []
        for r in rows:
            try:
                vals.append(float(r[metric]))
            except Exception:
                pass
        vals.sort()
        median = None
        if vals:
            n = len(vals)
            median = vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2
        return {
            "entries": len(rows),
            "leader": rows[0] if rows else None,
            "median": median,
            "user": hits[0] if hits else None,
        }

    reg_rows, reg_note = _gradio_csv("partial")
    herg_rows, herg_note = _gradio_csv("partial_5")
    result["regression"] = summarise(reg_rows, "MA-RAE")
    result["regression"]["note"] = reg_note
    result["herg"] = summarise(herg_rows, "MCC")
    result["herg"]["note"] = herg_note
    _lb_cache.update(at=now, data=result)
    return result


def overview() -> dict:
    sess, sess_err = sessions()
    agents = manual_agents()
    by_session = {a.get("session_id"): a for a in agents if a.get("session_id")}
    for a in agents:
        if a.get("run_id"):
            a["jl"] = jl_status(str(a["run_id"]))
    for s in sess:
        m = by_session.get(s["id"])
        if m:
            s["manual_status"] = m.get("status")
            s["manual_event"] = m.get("event")
    return {
        "now": datetime.now().astimezone().isoformat(timespec="seconds"),
        "root": str(ROOT),
        "agents": agents,
        "sessions": sess,
        "session_error": sess_err,
        "reports": reports(),
        "submissions": submissions(),
        "leaderboard_cached": _lb_cache["data"],
    }


INDEX = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Multi-Agent Dashboard</title>
<style>
:root{color-scheme:dark;--bg:#0f1419;--card:#1a222c;--line:#2b3947;--txt:#e6eef5;--mut:#94a7b8;--ok:#3fb96f;--warn:#e0a23c;--bad:#e05c5c;--run:#4aa3ff}
*{box-sizing:border-box}body{margin:0;font:15px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--txt)}
header{padding:20px 24px;border-bottom:1px solid var(--line)}h1{margin:0 0 6px;font-size:24px}h2{margin:26px 0 10px;font-size:18px}
.mut{color:var(--mut)}.wrap{max-width:1180px;margin:auto;padding:0 20px 40px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px}
.badge{display:inline-block;padding:2px 9px;border-radius:999px;font-size:12px;border:1px solid var(--line);background:#24303d}
.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}.run{color:var(--run)}
table{border-collapse:collapse;width:100%;font-size:13px}td,th{border-bottom:1px solid var(--line);padding:7px 8px;text-align:left;vertical-align:top}
code,.mono{font-family:ui-monospace,monospace;font-size:12px;word-break:break-word}
button{background:#2563eb;color:white;border:0;border-radius:9px;padding:9px 14px;cursor:pointer}button:disabled{opacity:.55}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}.kv{margin:5px 0}.kv b{color:var(--mut);font-weight:600}
.small{font-size:12px;color:var(--mut)}
</style></head><body>
<header><div class="wrap" style="padding:0"><h1>Multi-Agent Dashboard</h1><div class="mut" id="now">Loading…</div>
<div class="row" style="margin-top:10px"><button id="refresh">Refresh overview</button><button id="lb">Refresh Phare leaderboard</button><span class="small">Read-only: this page cannot stop runs or submit entries.</span></div></div></header>
<main class="wrap">
<h2>Agents</h2><div class="grid" id="agents"></div>
<h2>OpenCode sessions in this repo</h2><div class="card"><table id="sessions"><thead><tr><th>Session</th><th>Status</th><th>Latest activity</th><th>Updated</th></tr></thead><tbody></tbody></table><div class="small" id="sesserr"></div></div>
<h2>Local metrics</h2><div class="grid" id="reports"></div>
<h2>Submission artefacts</h2><div class="card"><table id="subs"><thead><tr><th>File</th><th>Size</th><th>Updated</th></tr></thead><tbody></tbody></table></div>
<h2>Phare live leaderboard (on demand)</h2><div class="card" id="leaderboard"><span class="mut">Not checked yet this visit. Use “Refresh Phare leaderboard”.</span></div>
</main>
<script>
const esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const cls=s=>/run/i.test(s||"")?"run":/succeed|complete|verified/i.test(s||"")?"ok":/interrupt|fail|error/i.test(s||"")?"bad":/wait|pending|planned/i.test(s||"")?"warn":"";
function agentCard(a){
 const jl=a.jl||{}; const owns=(a.owns||[]).map(x=>`<code>${esc(x)}</code>`).join("<br>")||"—";
 return `<article class="card"><div class="row"><strong>${esc(a.name||a._file)}</strong><span class="badge ${cls(a.status)}">${esc(a.status||"unknown")}</span></div>
 <div class="kv"><b>Event:</b> ${esc(a.event||"—")} ${a.track?("· "+esc(a.track)):""}</div>
 <div class="kv"><b>Stage:</b> ${esc(a.stage||"—")}</div>
 ${a.run_id?`<div class="kv"><b>GPU run:</b> <code>${esc(a.run_id)}</code> · ${esc(jl.state||jl.error||"unknown")} ${jl.cost!=null?("· cost "+esc(jl.cost)):""}</div>`:""}
 <div class="kv"><b>Owns / touches:</b><br>${owns}</div>
 <div class="kv"><b>Next:</b> ${esc(a.next||"—")}</div>
 ${a.deadline?`<div class="kv"><b>Deadline:</b> ${esc(a.deadline)}</div>`:""}
 ${a.notes?`<div class="small">${esc(a.notes)}</div>`:""}
 <div class="small">Status file: ${esc(a._file||"")} · updated ${esc(a._updated||"")}</div></article>`}
function render(d){
 document.getElementById("now").textContent=`Repo: ${d.root} · refreshed ${d.now}`;
 document.getElementById("agents").innerHTML=(d.agents||[]).map(agentCard).join("")||'<div class="card mut">No status files in agent_dashboard/agents/*.json yet.</div>';
 const sb=document.querySelector("#sessions tbody");
 sb.innerHTML=(d.sessions||[]).map(s=>`<tr><td><strong>${esc(s.title)}</strong><br><code>${esc(s.id)}</code><br><span class="small">${esc(s.agent||"")} ${esc(s.model||"")}</span></td><td class="${cls(s.derived_status)}">${esc(s.derived_status)}${s.manual_status?`<br><span class="small">manual: ${esc(s.manual_status)}</span>`:""}</td><td>${esc(s.latest_text||"—")}${s.latest_tool&&s.latest_tool.command?`<br><code>${esc(s.latest_tool.command)}</code>`:""}</td><td>${esc(s.updated||"")}</td></tr>`).join("");
 document.getElementById("sesserr").textContent=d.session_error||"";
 document.getElementById("reports").innerHTML=(d.reports||[]).map(r=>`<article class="card"><strong>${esc(r.file)}</strong><div class="small">${esc(r.updated)}</div>${Object.entries(r.metrics||{}).map(([k,v])=>`<div class="kv"><b>${esc(k)}:</b> ${esc(JSON.stringify(v))}</div>`).join("")}</article>`).join("")||'<div class="card mut">No metric reports found in work/.</div>';
 document.querySelector("#subs tbody").innerHTML=(d.submissions||[]).map(f=>`<tr><td><code>${esc(f.name)}</code></td><td>${esc(f.size)}</td><td>${esc(f.updated)}</td></tr>`).join("");
 if(d.leaderboard_cached) renderLB(d.leaderboard_cached);
}
function rowText(r){return r?`#${esc(r.Rank)} ${esc(r.Username)} — ${esc(r["MA-RAE"]??r.MCC)} (${esc(r.Submitted||"")})`:"not listed yet"}
function renderLB(d){
 const el=document.getElementById("leaderboard");
 el.innerHTML=`<div class="small">Checked ${esc(d.checked)}</div>
 <div class="kv"><b>Regression (MA-RAE, lower better):</b> ${d.regression.entries} entries · median ${esc(d.regression.median)} · you: <strong>${rowText(d.regression.user)}</strong></div>
 <div class="kv"><b>hERG (MCC, higher better):</b> ${d.herg.entries} entries · median ${esc(d.herg.median)} · you: <strong>${rowText(d.herg.user)}</strong></div>`;
}
async function load(){const r=await fetch("/api/overview");render(await r.json())}
document.getElementById("refresh").onclick=load;
document.getElementById("lb").onclick=async(e)=>{const b=e.target;b.disabled=true;b.textContent="Checking…";try{const r=await fetch("/api/leaderboard");renderLB(await r.json())}catch(err){document.getElementById("leaderboard").textContent="Leaderboard check failed: "+err.message}b.disabled=false;b.textContent="Refresh Phare leaderboard"};
load();setInterval(load,15000);
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # keep console quiet-ish
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = INDEX.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/healthz":
            self._json({"ok": True})
        elif self.path == "/api/overview":
            self._json(overview())
        elif self.path == "/api/leaderboard":
            try:
                self._json(leaderboard())
            except Exception as e:
                self._json({"error": clean(e, 400)}, code=502)
        else:
            self._json({"error": "not found"}, code=404)


def main():
    port = int(os.environ.get("PORT", "8765"))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Agent dashboard on http://127.0.0.1:{port}  (root={ROOT})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
