"""Rebuild and measure PCES in one interpreter, with a shared primary comparison."""
import argparse
from collections import Counter, defaultdict
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from statistics import median
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import study, matched
from verify import verify
from metrics import derive, decision_statistics

TEMPLATE = {"public": "protocol.json", "full": "protocol_full.json", "gas": "protocol_gas.json"}


def need(ok, label):
    if not ok:
        raise ValueError(label)


def directory(name):
    need(re.fullmatch("[A-Za-z0-9_-]+", name), "Use a simple run name")
    path = (ROOT / "work" / name).resolve()
    need(path.is_relative_to(ROOT) and path.parent == ROOT / "work", "Invalid work directory")
    return path


def environment():
    expected = study.load(ROOT / "evidence/provenance.json")
    need(platform.system() == "Windows" and sys.version_info[:2] == (3, 11) and sys.maxsize > 2**32,
         "The timing protocol requires 64-bit CPython 3.11 on Windows.")
    for name, pin in expected["packages"].items():
        try:
            actual = version(name)
        except PackageNotFoundError:
            actual = "missing"
        need(actual == pin, f"{name}: expected {pin}, got {actual}. Install tools/unified.lock.")
    if platform.python_version() != expected["python"]:
        print("Interpreter differs from the reference patch level. Check all input hashes.")
    return dict(python=platform.python_version(), platform=platform.platform(), packages=expected["packages"],
                machine=study.machine(), lock_sha256=study.digest_file(ROOT / "tools/unified.lock"))


def execute(*args):
    subprocess.run([sys.executable, "-B", "-s", *args], cwd=ROOT, check=True)


def members(path):
    with zipfile.ZipFile(path) as z:
        need(len(z.namelist()) == len(set(z.namelist())), "Duplicate array names")
        return {n: hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}


def prepare(run, template, args):
    scores = run / "scores"
    scores.mkdir()
    names = sorted({c["name"] for c in study.load(template)["cases"] if c.get("name")})
    refit = bool(args.raw_dir or args.download or args.raw_zip)
    source = args.raw_dir.resolve() if args.raw_dir else run / "raw"
    for name in names:
        if not refit:
            shutil.copyfile(ROOT / "data/scores" / (name + "_scores.npz"), scores / (name + "_scores.npz"))
            continue
        raw = args.raw_zip.resolve() if args.raw_zip else source / (name + ".zip")
        dest = run / "fit" / name
        execute("tools/prepare_data.py", "--dataset", name, "--raw-zip", raw, "--output-dir", dest,
                *(["--download"] if args.download else []))
        for suffix in ("_scores.npz", "_split.npz", "_rebuild.json"):
            shutil.copyfile(dest / (name + suffix), scores / (name + suffix))
    execute("-m", "experiments.freeze_inputs", "--protocol", template, "--scores", scores,
            "--output", run / "frozen", *(["--include-gas"] if "gas" in names else []))
    study.save(run / "origin.json", dict(scope=args.scope, refit=refit))


def inputs(run, template, scope):
    origin = study.load(run / "origin.json")
    need(origin["scope"] == scope, "Wrong run scope")
    ev = run / "frozen"
    p = study.load(ev / "protocol.json")
    rc = p["reconstruction"]
    need(rc["matches_canonical_study"] and not rc["changed_inputs"] and
         study.digest_file(template) == rc["template_sha256"] and
         p["cases"] == study.load(template)["cases"], "Template mismatch")
    mf = study.load(ROOT / "data/score_manifest.json")["datasets"]
    val = study.load(ROOT / "data/preprocessing_validation.json")["datasets"]
    names = {c["name"] for c in p["cases"] if c.get("name")}
    need(names == set(rc["score_sha256"]), "Dataset mismatch")
    for name in names:
        score = run / "scores" / (name + "_scores.npz")
        need(members(score) == mf[name]["score_array_files_sha256"] and
             study.digest_file(score) == rc["score_sha256"][name], name + " scores")
        if origin["refit"]:
            receipt = study.load(run / "scores" / (name + "_rebuild.json"))
            need(receipt["raw_archive_sha256"] == mf[name]["source_archive_sha256"] and
                 receipt["source_manifest_sha256"] == study.digest_file(ROOT / "data/score_manifest.json") and
                 receipt["score_sha256"] == study.digest_file(score) and receipt["frozen_arrays_match"] and
                 members(run / "scores" / (name + "_split.npz")) == val[name]["split_members_sha256"],
                 name + " split or archive")
    archive = ev / "models.jsonl.gz"
    need(study.digest_file(archive) == p["model_archive_sha256"], "Archive hash")
    limits = study.load(ROOT / "data/distribution_scope.json")["counts"][scope]
    need(len(p["cases"]) == limits["configurations"], "Model count")
    execute("-S", "tools/check_decisions.py", "--inputs", ev)
    print(f"Verified inputs: {len(names)} datasets, {limits['configurations']} models, {limits['primary']} primary optima.",
          flush=True)
    return p, limits


def comparison(ev, protocol, report):
    """The raw-row audit has already examined these calls. Group them without retiming."""
    primary = {c["id"]: c for c in protocol["cases"] if c["panel"] == "primary"}
    records = defaultdict(list)
    status, starts = Counter(), Counter()
    seen = set()
    for r in study.rows(ev / "runs/primary/calls.jsonl.gz"):
        if r["method"] not in matched.METHODS:
            continue
        key = r["case_id"], r["method"], r["repeat"]
        need(key not in seen, "Duplicated primary observation")
        seen.add(key)
        records[key[:2]].append(r)
    details = {}
    for name, c in primary.items():
        tt, done = {}, {}
        for method in matched.METHODS:
            group = records[name, method]
            need({r["repeat"] for r in group} == set(range(c["repetitions"])), name)
            tt[method] = median(r["seconds"] for r in group)
            done[method] = all(r["complete"] and r["seconds"] <= c["reporting_seconds"] for r in group)
        outcomes = set()
        opt = c["references"][str(c["budgets"][0])]
        for r in records[name, "scip_local_u0"]:
            result = r["results"][0]
            outcome = result.get("certificate_outcome", "not_run")
            outcomes.add(outcome)
            if outcome in ("open", "closed"):
                lo, hi = result["certificate_lower"], result["certificate_upper"]
                need(lo <= opt <= hi and (outcome == "closed") == (lo == hi), "Certificate mismatch")
            status[outcome] += 1
            starts[outcome] += int(result.get("mip_start_accepted", False))
        details[name] = dict(dataset=c["name"], median_seconds=tt, complete=done, objective=opt,
                             certificate_outcome=next(iter(outcomes)) if len(outcomes) == 1 else "mixed")
    labels = {"open", "closed", "skipped"} | {v["certificate_outcome"] for v in details.values()}
    strata = {k: matched.aggregate(v for v in details.values() if v["certificate_outcome"] == k)
              for k in sorted(labels)}
    strata["all"] = matched.aggregate(details.values())
    result = dict(cases=details, strata=strata, configurations=len(details), calls=len(seen),
                  hybrid_certificate_calls=dict(status), accepted_mip_starts=dict(starts),
                  derived_view=True, parent_panel="primary", additional_timed_calls=0)
    study.save(report / "matched_summary.json", result)
    return result


def compare_gas(run, other, report):
    need(study.load(other / "origin.json")["scope"] == "full", "Supply a completed full run")
    need(study.load(other / "environment.json") == study.load(run / "environment.json"),
         "Gas comparison requires the same computing environment")
    def collect(ev):
        calls, queries = {}, {}
        p = study.load(ev / "protocol.json")
        ids = {c["id"] for c in p["cases"] if c.get("name") == "gas"}
        for panel in {c["panel"] for c in p["cases"] if c["id"] in ids}:
            folder = ev / "runs" / panel
            path = folder / "calls.jsonl.gz"
            need(study.digest_file(path) == study.load(folder / "completed.json")["calls_sha256"], panel)
            for r in study.rows(path):
                if r["case_id"] not in ids:
                    continue
                k = r["case_id"], r["method"], r["repeat"]
                need(k not in calls, "Duplicate Gas call")
                calls[k] = r["complete"]
                for q in r.get("results", []):
                    queries[k + (q["budget"],)] = q
        return calls, queries
    a, x = collect(other / "frozen")
    b, y = collect(run / "frozen")
    totals = study.load(ROOT / "data/distribution_scope.json")["counts"]["gas"]
    need(a.keys() == b.keys() and len(a) == totals["calls"] and
         x.keys() == y.keys() and len(x) == totals["queries"], "Gas scope")
    certified = [k for k in x if x[k].get("proves_optimality") and y[k].get("proves_optimality")]
    need(all(x[k]["objective"] == y[k]["objective"] for k in certified), "Conflicting optima")
    diffs = [dict(case_id=k[0], method=k[1], repeat=k[2], budget=k[3],
                  main=[x[k]["lower_bound"], x[k]["upper_bound"]],
                  replay=[y[k]["lower_bound"], y[k]["upper_bound"]],
                  cuts=[x[k].get("generated_cuts"), y[k].get("generated_cuts")])
             for k in x if any(x[k][f] != y[k][f] for f in ("lower_bound", "upper_bound"))]
    study.save(report / "gas_comparison.json", dict(matching_calls=len(a), queries=len(x),
               identical_completion=sum(a[k] == b[k] for k in a), jointly_certified=len(certified),
               identical_certified_decisions=sum(x[k]["x"] == y[k]["x"] for k in certified),
               changed_upper=sum(x[k]["upper_bound"] != y[k]["upper_bound"] for k in x),
               changed_lower=sum(x[k]["lower_bound"] != y[k]["lower_bound"] for k in x), changes=diffs))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scope", choices=TEMPLATE, default="public")
    ap.add_argument("--run", help="A directory name under work/")
    ap.add_argument("--raw-dir", type=Path, help="Folder of local UCI ZIP archives")
    ap.add_argument("--raw-zip", type=Path, help="One local Gas ZIP for --scope gas")
    ap.add_argument("--download", action="store_true", help="Fetch missing archives from UCI")
    ap.add_argument("--compare-with", help="Completed full run name for Gas replay")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--inputs-only", action="store_true")
    mode.add_argument("--run-prepared", action="store_true")
    mode.add_argument("--audit-only", action="store_true")
    a = ap.parse_args()
    existing = a.run_prepared or a.audit_only
    if a.raw_zip and (a.scope != "gas" or a.raw_dir):
        ap.error("--raw-zip is for Gas only, without --raw-dir")
    if existing and (a.raw_dir or a.raw_zip or a.download):
        ap.error("Use the original run name without data options")
    if not existing and a.scope != "public" and not (a.raw_zip or a.raw_dir or a.download):
        ap.error("Supply authorized inputs via --raw-dir, --raw-zip or --download")
    if a.compare_with and (a.scope != "gas" or a.inputs_only):
        ap.error("--compare-with requires Gas timing or audit")
    os.environ.pop("PYTHONPATH", None)
    os.environ.update(study.THREAD_ENV, PYTHONHASHSEED="0", PYTHONNOUSERSITE="1")
    verify()
    run = directory(a.run or a.scope)
    template = ROOT / "experiments" / TEMPLATE[a.scope]
    ev = run / "frozen"
    if not existing:
        env = environment()
        run.mkdir(parents=True, exist_ok=False)
        study.save(run / "environment.json", env)
        prepare(run, template, a)
    elif a.run_prepared:
        need(environment() == study.load(run / "environment.json"), "Interpreter or workstation changed")
        need(not (ev / "runs").exists(), "Timing directory already exists")
    protocol, limits = inputs(run, template, a.scope)
    if a.inputs_only:
        return
    if not a.audit_only:
        panels = {c["panel"] for c in protocol["cases"]}
        for panel in study.PANELS:
            if panel in panels:
                execute("-m", "experiments.study", "run", "--evidence", ev, "--panel", panel)
    report = run / "report"
    if report.exists():
        report = Path(tempfile.mkdtemp(dir=run, prefix="audit_"))
    execute("-m", "experiments.summarize", "--evidence", ev, "--output", report)
    execute("-m", "experiments.audit_structure", "--evidence", ev, "--output", report / "structure.json")
    audit = study.load(report / "audit.json")
    need(audit["passed"] and audit["complete"] and audit["unique_call_tuples"] == limits["calls"]
         and audit["raw_validation"]["returned_query_results"] == limits["queries"], "Incomplete run")
    pair = comparison(ev, protocol, report)
    summary = study.load(report / "summary.json")
    computed = derive(summary, study.load(report / "structure.json"), pair, audit)
    computed.update(decision_statistics(ev, protocol))
    study.save(report / "metrics.json", computed)
    if a.compare_with:
        compare_gas(run, directory(a.compare_with), report)
    print(f"Audited {limits['calls']} calls. The {pair['calls']} paired records are a subset. Output: {report}")


if __name__ == "__main__":
    main()
