"""Replay primary, batch and sensitivity problems against their original constraints."""
from collections import Counter
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pces
from experiments import study
from metrics import threshold_duality


def check(test, name):
    if not test:
        raise ValueError(name)


def run(directory):
    spec = study.load(directory / "protocol.json")
    archive = directory / "models.jsonl.gz"
    check(study.digest_file(archive) == spec["model_archive_sha256"], "Input archive hash")
    cases = {c["id"]: c for c in spec["cases"]}
    rows = study.rows(archive)
    data = {r["id"]: r["payload"] for r in rows}
    check(len(data) == len(rows) == len(cases) == len(spec["cases"]) and set(cases) == set(data),
          "Incomplete or duplicate model IDs")
    allowed = (study.load(ROOT / "experiments" / name)["cases"]
               for name in ("protocol.json", "protocol_full.json", "protocol_gas.json"))
    check(any(spec["cases"] == template for template in allowed), "Unrecognized input scope")
    for cid, payload in data.items():
        check(study.digest_model(payload) == cases[cid]["sha256"], cid)
    metrics = study.load(ROOT / "evidence/metrics.json")
    counts = Counter()
    limits = pces.Limits(time_limit=None)

    def exact(cid, budget, r):
        check(r["proves_optimality"] and r["status"] == "optimal", cid)
        score = study.raw_value(data[cid], r["x"], budget)
        check(score == r["objective"] == r["lower_bound"] == r["upper_bound"], cid)
        return score

    for key, case in cases.items():
        if case["panel"] == "primary":
            budget, = case["budgets"]
            result = pces.solve(data[key], budget=budget, limits=limits)
            check(exact(key, budget, result) == case["references"][str(budget)], key)
            dual = threshold_duality(data[key], result["x"], budget)
            check(dual == metrics["threshold_duality"][key], "Threshold identity: " + key)
            counts["primary"] += 1
        elif case["panel"] == "batch":
            budgets = case["budgets"]
            session = pces.prepare(data[key], limits=limits)
            check(budgets[0] == 0, "Initial budget")
            for g in budgets:
                shared = session.solve(g)
                independent = pces.solve(data[key], budget=g, limits=limits)
                check(exact(key, g, shared) == exact(key, g, independent) ==
                      case["references"][str(g)], key)
                if g == 0:
                    check(shared["strategy"] == independent["strategy"] ==
                          "closed_form_certificate" and session.prepared is None,
                          "Initial nominal decision compiled a group profile")
                    counts["zero_budget"] += 1
                counts["batch_queries"] += 1

    variants = [c for c in cases.values() if c["panel"] == "sensitivity"]
    for dataset in sorted({c["name"] for c in variants}):
        group = [c for c in variants if c["name"] == dataset]
        reference, = [c for c in group if c["variant"] == "reference"]
        ref = reference["id"]
        base = data[ref]
        gamma, = reference["budgets"]
        solution = pces.solve_profile(base, budget=gamma, limits=limits)
        optimum = exact(ref, gamma, solution)
        x = solution["x"]
        pairs = [row["scope"] for row in base["instance"]["constraints"]
                 if row["name"].startswith("choose")]
        check(pairs and all(len(p) == 2 for p in pairs), "Binary choice pairs")
        for case in group:
            cid = case["id"]
            g, = case["budgets"]
            r = pces.solve_profile(data[cid], budget=g, limits=limits)
            value = exact(cid, g, r)
            ref_score = study.raw_value(base, r["x"], gamma)
            changed = sum(x[a] != r["x"][a] for a, b in pairs)
            baseline_score = study.raw_value(data[cid], x, g)
            check(baseline_score <= value and ref_score <= optimum, "Cross-evaluated utility: " + cid)
            check(baseline_score == metrics["reference_decision_scores"][cid], cid)
            check(metrics["sensitivity_analysis"][cid] == dict(
                reference_case_id=ref, reference_budget=gamma, perturbed_budget=g,
                reference_optimum=optimum, perturbed_objective=value,
                reference_utility=ref_score, changed_actions=changed, total_actions=len(pairs)), cid)
            if changed and baseline_score == value:
                counts["alternate_optima"] += 1
            counts["sensitivity"] += 1
    print(json.dumps(dict(verified_models=len(data), **counts), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "data/frozen",
                        help="Folder with protocol.json and models.jsonl.gz")
    run(parser.parse_args().inputs)
