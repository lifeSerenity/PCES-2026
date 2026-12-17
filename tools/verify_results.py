"""Offline verification of the schedules, repeated times, objective intervals and Gas replay."""
from collections import Counter
from pathlib import Path
from statistics import median, geometric_mean
import csv
import hashlib
import json
import math
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import matched, study
from metrics import derive
from verify import read, sha256


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def rows(name):
    with (ROOT / "evidence" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(r):
    return (r["case_id"], r["method"], int(r["repeat"]))


def qkey(r):
    return key(r) + (int(r["budget"]),)


def index(data, mapper):
    out = {mapper(r): r for r in data}
    need(len(out) == len(data), "Duplicate observations")
    return out


def check_design():
    env = read("evidence/provenance.json")
    for name, digest in env["source_files"].items():
        need(sha256(ROOT / name) == digest, "Measured source changed: " + name)
    lock = ROOT / "tools/unified.lock"
    pins = dict(s.split()[0].split("==") for s in lock.read_text().splitlines() if s and s[0] != "#")
    need(env["lock_sha256"] == sha256(lock) and env["packages"] == pins, "Dependency pins")
    original = read("data/score_manifest.json")
    validation = read("data/preprocessing_validation.json")
    need(validation["source_manifest_sha256"] == sha256(ROOT / "data/score_manifest.json") and
         validation["preparation_script_sha256"] == sha256(ROOT / "tools/prepare_data.py"), "Preparation files")
    for name, fit in validation["datasets"].items():
        v = original["datasets"][name]
        need(fit["python"] == env["python"] and fit["score_members_sha256"] == v["score_array_files_sha256"]
             and fit["raw_archive_sha256"] == v["source_archive_sha256"] and
             all(pins[k] == a for k, a in fit["dependencies"].items()), name + " refit")
    protos = {}
    for scope, part in (("full", "_full"), ("public", ""), ("gas", "_gas")):
        name = f"experiments/protocol{part}.json"
        p = read(name)
        need(sha256(ROOT / name) == env["protocols"][scope], name)
        cases = p["cases"]
        body = json.dumps(cases, sort_keys=True, separators=(",", ":")).encode()
        need(hashlib.sha256(body).hexdigest() == p["scheduled_cases_sha256"], "Case schedule")
        need(p["threads"] == 1 and p["seed"] == study.SEED == env["schedule_seed"], "Protocol")
        counts = dict(configurations=len(cases), primary=sum(c["panel"] == "primary" for c in cases),
                      calls=sum(c["repetitions"] * len(c["methods"]) for c in cases),
                      queries=sum(c["repetitions"] * len(c["methods"]) * len(c["budgets"])
                                  for c in cases if c["panel"] != "merge"))
        need(counts == env["counts"][scope] == read("data/distribution_scope.json")["counts"][scope], scope)
        protos[scope] = index(cases, lambda c: c["id"])
    for scope, include in (("gas", lambda c: c.get("name") == "gas"),
                           ("public", lambda c: c.get("name") not in ("har", "gas"))):
        need(protos[scope] == {k: c for k, c in protos["full"].items() if include(c)}, scope + " subset")
    return protos["full"], env["counts"]


def scheduled_keys(cases):
    for panel in study.PANELS:
        order = [c for c in cases.values() if c["panel"] == panel]
        rng = random.Random(study.SEED)
        rng.shuffle(order)
        for case in order:
            for rep in range(case["repetitions"]):
                methods = list(case["methods"])
                rng.shuffle(methods)
                for method in methods:
                    yield case["id"], method, rep


def check_times(cases, calls, blocks, pair):
    need(list(scheduled_keys(cases)) == list(calls), "Call order or scope")
    configs = index([c for b in blocks.values() for c in b["configs"]], lambda c: c["id"])
    need(set(configs) == set(cases), "Summary scope")
    selected = {}
    starts, certificates = Counter(), Counter()
    gas_profiles = read("data/merge_profiles.json")
    for name, case in cases.items():
        times, done, outcomes = {}, {}, set()
        for method in case["methods"]:
            series = [calls[name, method, i] for i in range(case["repetitions"])]
            seconds = [float(r["seconds"]) for r in series]
            for r, t in zip(series, seconds, strict=True):
                need(t > 0 and math.isfinite(t) and r["panel"] == case["panel"]
                     and float(r["reporting_seconds"]) == case["reporting_seconds"]
                     and int(r["on_time"]) == int(t <= case["reporting_seconds"]), name + " deadline")
            ok = all(int(r["complete"]) and int(r["on_time"]) for r in series)
            stat = configs[name]["methods"][method]
            need(seconds == [stat["seconds_by_repeat"][str(i)] for i in range(len(series))]
                 and median(seconds) == stat["median_seconds"] and ok == stat["complete_by_deadline"],
                 name + " timing summary")
            if case["panel"] == "primary" and method in matched.METHODS:
                times[method] = median(seconds)
                done[method] = ok
                if method == "scip_local_u0":
                    for row in series:
                        outcome = row["certificate_outcome"]
                        certificates[outcome] += 1
                        starts[outcome] += int(row["mip_start_accepted"] == "True")
                        outcomes.add(outcome)
        if case["panel"] == "primary":
            need(set(times) == set(matched.METHODS) and len(outcomes) == 1, name + " control")
            selected[name] = dict(dataset=case["name"], median_seconds=times, complete=done,
                                  certificate_outcome=outcomes.pop(),
                                  objective=case["references"][str(case["budgets"][0])])
        if case["panel"] == "merge":
            hashes = {r["merge_hash"] for k, r in calls.items() if k[0] == name and r["complete"] == "1"}
            need(len(hashes) <= 1 and "" not in hashes, name + " profile hash")
            if name in gas_profiles:
                need(hashes == {gas_profiles[name]}, name + " Gas profile")

    subset = sum(cases[cid]["repetitions"] * len(matched.METHODS) for cid in selected)
    need(selected == pair["cases"] and subset == pair["calls"] and pair["additional_timed_calls"] == 0
         and pair["derived_view"] and pair["parent_panel"] == "primary", "Shared observations")
    need(dict(starts) == pair["accepted_mip_starts"] and dict(certificates) == pair["hybrid_certificate_calls"],
         "Certificate and warm-start counts")
    for label, saved in pair["strata"].items():
        group = [d for d in selected.values() if label == "all" or d["certificate_outcome"] == label]
        need(matched.aggregate(group) == saved, "Certificate outcome: " + label)
    paired = index(rows("paired_configurations.csv"), lambda r: r["case_id"])
    need(set(paired) == set(selected), "Paired configuration coverage")
    ratios = []
    for cid, data in selected.items():
        row = paired[cid]
        medians = data["median_seconds"]
        eligible = data["complete"]["scip_local"] and data["complete"]["pces"]
        need(int(row["shared_eligible"]) == eligible and int(row["same_records"]) == 1
             and row["certificate"] == data["certificate_outcome"]
             and int(row["repeats"]) == cases[cid]["repetitions"]
             and int(row["optimum"]) == data["objective"]
             and all(float(row[m + "_median_ms"]) == 1000 * t for m, t in medians.items()), cid)
        if eligible:
            ratios.append(medians["scip_local"] / medians["pces"])
            need(float(row["scip_local_over_pces"]) == ratios[-1], cid + " ratio")
    gm = geometric_mean(ratios)
    left = blocks["primary"]["ratios"]["scip_local/pces"]
    right = pair["strata"]["all"]["ratios"]["scip_local/pces"]
    need(len(ratios) == left["common_completed_configs"] == right["common"]
         and math.isclose(gm, left["geometric_mean"], rel_tol=1e-14)
         and math.isclose(gm, right["GM"], rel_tol=1e-14), "Shared median-time ratio")

    panel_rows = index(rows("panels.csv"), lambda r: (r["panel"], r["method"]))
    need(set(panel_rows) == {(k, m) for k, b in blocks.items() for m in b["methods"]}, "Panel coverage")
    for name, b in blocks.items():
        for method, stats in b["methods"].items():
            values = [c["methods"][method] for c in b["configs"] if method in c["methods"]]
            row = panel_rows[name, method]
            need(len(values) == int(row["configurations"]) and
                 stats["complete_by_deadline"] == sum(t["complete_by_deadline"] for t in values) ==
                 int(row["certified_in_time"]) and stats["median_seconds"] ==
                 median(t["median_seconds"] for t in values) and
                 stats["median_seconds"] * 1000 == float(row["median_ms"]) and
                 stats["calls"] == int(row["timed_calls"]), name + "/" + method)
    print(f"Verified {len(calls)} calls including {subset} shared control observations.")
    print(f"SCIP-local / PCES = {gm:.9f} over {len(ratios)} common completions.")
    return configs


def check_queries(cases, calls, queries, audit, configs):
    refs = {(r["model_sha256"], r["budget"]): r["objective"] for r in audit["reference_values"]}
    expected = {k + (g,) for k, r in calls.items() if r["panel"] != "merge" for g in cases[k[0]]["budgets"]}
    need(expected == set(queries), "Query coverage")
    ref_count = witness = certified = 0
    for k, r in queries.items():
        cid, method, rep, budget = k
        call = calls[k[:3]]
        need(r["call_seconds"] == call["seconds"] and r["on_time"] == call["on_time"]
             and r["panel"] == call["panel"], "Inconsistent query record")
        lo, hi = int(r["lower"]) if r["lower"] else None, int(r["upper"])
        known = refs.get((cases[cid]["sha256"], budget))
        need(r["reference"] == ("" if known is None else str(known)), "Reference mismatch")
        need(r["objective"] == r["lower"] and int(r["incumbent"]) == int(lo is not None), "Incumbent")
        need(lo is None or lo <= hi, "Invalid interval")
        interval = configs[cid]["methods"][method]["by_budget"][str(budget)]["return_intervals"][rep]
        need((interval["repeat"], interval["lower_bound"], interval["upper_bound"], interval["proves_optimality"])
             == (rep, lo, hi, int(r["optimal"])), "Inconsistent summary interval")
        if known is not None:
            ref_count += 1
            need(hi >= known and (lo is None or lo <= known), "Interval misses optimum")
        witness += lo is not None
        if int(r["optimal"]):
            need(known == lo == hi, "False optimum")
            certified += 1
    for k, t in calls.items():
        if t["panel"] != "merge":
            complete = all(int(queries[k + (g,)]["optimal"]) for g in cases[k[0]]["budgets"])
            need(int(t["complete"]) == complete, "Inconsistent completion status")
    raw = audit["raw_validation"]
    need(len(queries) == raw["returned_query_results"] and witness == raw["original_decisions_checked"]
         and len(queries) - witness == raw["no_incumbent_results"]
         and certified == raw["certified_query_results"] and ref_count == raw["interval_reference_checks"]
         and sum(r["on_time"] == "0" for r in calls.values()) == raw["late_calls"], "Audit totals")
    batches = index(rows("batch_queries.csv"), qkey)
    need(set(batches) == {k for k, r in queries.items() if r["panel"] == "batch"}, "Batch scope")
    routes = Counter()
    for k, r in batches.items():
        need(all(r[f] == queries[k][f] for f in ("optimal", "lower", "upper", "status")), "Batch interval")
        if k[1] == "pces":
            if k[3] == 0:
                need(r["route"] == "closed_form_certificate", "Non-nominal zero-budget route")
            routes[r["route"]] += 1
    need(dict(routes) == read_batch_routes(configs), "Reuse routes")
    print(f"Verified {len(queries)} query intervals and {len(batches)} batch queries.")


def read_batch_routes(configs):
    counts = Counter()
    for c in configs.values():
        if c["panel"] == "batch":
            counts.update(c["methods"]["pces"]["route_counts"])
    return dict(counts)


def gas(cases, queries, limits):
    pairs = index(rows("gas/paired_queries.csv"), qkey)
    need(set(pairs) == {k for k in queries if cases[k[0]].get("name") == "gas"}, "Gas pairing")
    checks = read("evidence/gas/replay_check.json")
    changed, changed_upper = Counter(), Counter()
    common = completed = lower_changes = upper_changes = proof_changes = 0
    completion = {}
    for k, r in pairs.items():
        main = queries[k]
        need(all(r["main_" + f] == main[f] for f in ("lower", "upper", "status", "optimal", "cuts",
                                                       "nodes", "on_time", "native_status", "call_seconds"))
             and r["reference"] == main["reference"], "Gas main query")
        lo = int(r["replay_lower"]) if r["replay_lower"] else None
        hi, known = int(r["replay_upper"]), int(r["reference"])
        need(hi >= known and (lo is None or lo <= known), "Replay interval")
        if r["replay_optimal"] == "1":
            need(lo == hi == known, "Replay optimum")
        proven = r["main_optimal"] == r["replay_optimal"] == "1"
        proof_changes += r["main_optimal"] != r["replay_optimal"]
        need(int(r["jointly_optimal"]) == proven, "Gas certification flags")
        if proven:
            common += 1
            need(r["same_decision"] == r["same_objective"] == "1", "Gas solution comparison")
        a, b = r["main_lower"] != r["replay_lower"], r["main_upper"] != r["replay_upper"]
        need(int(r["same_lower"]) == (not a) and int(r["same_upper"]) == (not b), "Gas interval flags")
        label = k[0] + "/" + k[1]
        if a or b:
            changed[label] += 1
        if b:
            changed_upper[label] += 1
            need(r["main_native_status"] == r["replay_native_status"] == "timelimit", "Unexpected bound change")
        lower_changes += a
        upper_changes += b
        before, after = completion.get(k[:3], (True, True))
        completion[k[:3]] = before and bool(int(r["main_optimal"])), after and bool(int(r["replay_optimal"]))
    completed = sum(x == y for x, y in completion.values())
    merge_calls = limits["calls"] - len(completion)
    need(checks["matching_query_keys"] == len(pairs) == limits["queries"] and
         checks["matching_call_keys"] == limits["calls"] and checks["matching_model_hashes"] == limits["configurations"]
         and common == checks["jointly_certified"] == checks["equal_certified_objectives"] ==
         checks["equal_certified_decisions"] and proof_changes == checks["changed_proof_status"]
         and checks["changed_by_case_method"] == dict(changed) and checks["changed_upper_by_case_method"] ==
         dict(changed_upper) and checks["changed_upper"] == upper_changes and checks["changed_lower"] == lower_changes
         and sum(changed.values()) == checks["changed_intervals"] and
         completed <= checks["identical_call_completion"] <= completed + merge_calls, "Gas totals")
    print(f"Gas replay: {common} common optima, {upper_changes} upper-bound differences.")


def verify_diagnostics(cases, metrics):
    primary = {cid for cid, c in cases.items() if c["panel"] == "primary"}
    stats = metrics["threshold_duality"]
    need(set(stats) == primary, "Primary threshold coverage")
    for cid, d in stats.items():
        c = cases[cid]
        g, = c["budgets"]
        need(d["budget"] == g and d["records"] == c["n"] and 0 <= d["positive_groups"] <= d["groups"]
             and min(d["threshold"], d["excess"]) >= 0
             and d["loss"] == g * d["threshold"] + d["excess"]
             and d["nominal"] - d["loss"] == d["optimum"] == c["references"][str(g)], cid)
    scores = metrics["reference_decision_scores"]
    effects = metrics["sensitivity_analysis"]
    need(set(scores) == set(effects) == {k for k, c in cases.items() if c["panel"] == "sensitivity"},
         "Sensitivity coverage")
    for cid, row in effects.items():
        need(scores[cid] <= row["perturbed_objective"] and row["reference_utility"] <= row["reference_optimum"]
             and 0 <= row["changed_actions"] <= row["total_actions"], "Cross-evaluated utility")
    print("Aggregate identities verified. Use check_decisions.py for local solution replay.")


def main():
    cases, limits = check_design()
    calls, queries = index(rows("repeats.csv"), key), index(rows("queries.csv"), qkey)
    summary = read("evidence/summary.json")
    pair = read("evidence/matched_summary.json")
    audit = read("evidence/audit.json")
    need(audit["passed"] and audit["complete"] and summary["audit_passed"] and summary["complete"]
         and len(calls) == audit["unique_call_tuples"] == audit["actual_calls"] == limits["full"]["calls"]
         and len(queries) == limits["full"]["queries"], "Incomplete measurements")
    configs = check_times(cases, calls, summary["panels"], pair)
    check_queries(cases, calls, queries, audit, configs)
    gas(cases, queries, limits["gas"])
    target = read("evidence/metrics.json")
    computed = derive(summary, read("evidence/structural_audit.json"), pair, audit)
    need(set(target) == set(computed) | {"threshold_duality", "reference_decision_scores"} and
         all(target[key] == value for key, value in computed.items()), "Derived metrics disagree")
    verify_diagnostics(cases, target)
    print("All benchmark comparisons agree with the recorded measurements.")


if __name__ == "__main__":
    main()
