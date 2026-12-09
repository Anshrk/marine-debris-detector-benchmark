#!/usr/bin/env python3
"""Check the status of the Kaggle notebooks of several people (read-only).

Reads ./api_tokens (lines "name = token"), asks Kaggle for each person's recent notebooks and prints one table.
It only ever calls `kaggle kernels list` and `kaggle kernels status`: it never starts, changes, downloads or deletes anything.

Usage
  python3 scripts/check_runs.py                      # everything run in the last 24 hours
  python3 scripts/check_runs.py --hours 12 --match seed
  python3 scripts/check_runs.py --since "2026-12-09 09:00" --match seed   # ignore older notebooks
  python3 scripts/check_runs.py --expect ansh=1,namrata=2,my3=2     # warn if a person has fewer notebooks than expected
  python3 scripts/check_runs.py --watch 600          # repeat every 10 minutes, print only when something changes
Exit code: 0 = all fine or still running, 1 = something failed or was cancelled, 2 = nothing found / tokens missing.
"""
import argparse, csv, datetime as dt, io, os, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--tokens", default=f"{ROOT}/api_tokens")
ap.add_argument("--hours", type=float, default=24, help="only notebooks run in the last N hours")
ap.add_argument("--since", default="", help="only notebooks run after this UTC time, e.g. \"2026-12-09 09:00\"")
ap.add_argument("--match", default="", help="only notebooks whose name contains this text (e.g. seed)")
ap.add_argument("--expect", default="", help="expected notebook counts, e.g. ansh=1,namrata=2,my3=2")
ap.add_argument("--watch", type=int, default=0, help="repeat every N seconds")
args = ap.parse_args()

KAGGLE = shutil.which("kaggle")
if not KAGGLE: sys.exit("the 'kaggle' command was not found")

def load_tokens(path):
    out = {}
    if not os.path.exists(path): sys.exit(f"{path} not found")
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line: continue
        name, tok = [x.strip() for x in line.split("=", 1)]
        tok = tok.split("#")[0].strip()          # allow comments after the token
        if tok: out[name] = tok
    return out

def kaggle(token, *cmd):
    env = dict(os.environ, KAGGLE_API_TOKEN=token)
    r = subprocess.run([KAGGLE, *cmd], env=env, capture_output=True, text=True, timeout=120)
    text = "\n".join(l for l in (r.stdout + "\n" + r.stderr).splitlines() if not l.startswith("Warning"))
    return r.returncode, text

def utcnow():
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)

def parse_time(s):
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try: return dt.datetime.strptime(s.strip(), fmt)
        except ValueError: pass
    return None

def collect():
    now = utcnow(); rows, problems = [], []
    for person, token in load_tokens(args.tokens).items():
        code, out = kaggle(token, "kernels", "list", "--mine", "--csv", "--page-size", "100")
        if code != 0 or "ref" not in out.splitlines()[0:1].__str__():
            problems.append(f"{person}: could not list notebooks ({out.strip().splitlines()[-1][:90] if out.strip() else 'no output'})")
            continue
        for r in csv.DictReader(io.StringIO(out)):
            t = parse_time(r.get("lastRunTime", ""))
            if not t or (now - t).total_seconds() > args.hours * 3600: continue
            if args.since and t < dt.datetime.strptime(args.since, "%Y-%m-%d %H:%M"): continue
            if args.match and args.match.lower() not in (r["ref"] + r.get("title", "")).lower(): continue
            c, s = kaggle(token, "kernels", "status", r["ref"])
            status = "UNKNOWN"
            for key in ("RUNNING", "QUEUED", "COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED"):
                if key in s: status = key; break
            rows.append({"person": person, "notebook": r["ref"].split("/")[-1], "status": status, "started": t,
                         "elapsed_h": (now - t).total_seconds() / 3600})
    return rows, problems

def show(rows, problems):
    flag = {"RUNNING": "running", "QUEUED": "queued", "COMPLETE": "DONE", "ERROR": "FAILED", "CANCEL_ACKNOWLEDGED": "CANCELLED",
            "CANCEL_REQUESTED": "CANCELLED", "UNKNOWN": "no run"}
    print(f"\n{utcnow():%Y-%m-%d %H:%M} UTC")
    print(f"{'person':8} {'notebook':38} {'status':10} {'started (UTC)':17} {'since':>6}")
    for r in sorted(rows, key=lambda r: (r["person"], r["started"])):
        print(f"{r['person']:8} {r['notebook'][:38]:38} {flag[r['status']]:10} {r['started']:%m-%d %H:%M}      {r['elapsed_h']:5.1f}h")
    for p in problems: print("PROBLEM:", p)
    people = {r["person"] for r in rows}
    print("\nsummary per person:")
    for person in load_tokens(args.tokens):
        mine = [r for r in rows if r["person"] == person]
        cnt = {k: sum(1 for r in mine if flag[r["status"]] == k) for k in ("running", "queued", "DONE", "FAILED", "CANCELLED", "no run")}
        print(f"  {person:6} running {cnt['running']}, queued {cnt['queued']}, done {cnt['DONE']}, failed {cnt['FAILED']}, cancelled {cnt['CANCELLED']}")
    if args.expect:
        for item in args.expect.split(","):
            name, n = item.split("="); have = sum(1 for r in rows if r["person"] == name)
            if have < int(n): print(f"  WARNING: {name} has {have} notebook(s), expected {n}")
    bad = [r for r in rows if r["status"] in ("ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED")]
    if bad: print("\n!! FAILED or CANCELLED:", ", ".join(f"{r['person']}/{r['notebook']}" for r in bad))
    return bad

def main():
    if not load_tokens(args.tokens):
        sys.exit("no tokens found: fill in api_tokens (lines like  ansh = KGAT_...)  and run again")
    last = None
    while True:
        rows, problems = collect()
        sig = [(r["person"], r["notebook"], r["status"]) for r in rows]
        if args.watch == 0 or sig != last:
            bad = show(rows, problems); last = sig
        else:
            bad = [r for r in rows if r["status"] in ("ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED")]
        if args.watch == 0: sys.exit(1 if bad else (2 if not rows else 0))
        time.sleep(args.watch)

main()
