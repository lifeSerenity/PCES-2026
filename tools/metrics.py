"""Compute benchmark statistics and aggregate diagnostics from PCES run records."""
from collections import defaultdict
from statistics import geometric_mean, median

from experiments import study


def threshold_duality(model, x, budget):
    """Reconstruct a minimizing threshold and compare primal and dual losses."""
    instance, spec = model["instance"], model["spec"]
    loads = defaultdict(int)
    for src, group in zip(instance["sources"], spec["source_groups"], strict=True):
        loads[group] += src.get("offset", 0) + sum(
            w * x[i] for i, w in zip(src["scope"], src["coeff"], strict=True))
    positive = sorted((q for q in loads.values() if q > 0), reverse=True)
    threshold = positive[budget] if len(positive) > budget else 0
    loss = sum(positive[:budget])
    excess = sum(max(q - threshold, 0) for q in positive)
    protected = instance.get("base_offset", 0) + sum(a * v for a, v in zip(instance["b"], x, strict=True))
    nominal = protected + sum(loads.values())
    if loss != budget * threshold + excess:
        raise ValueError("Withdrawal loss differs from the dual penalty")
    return dict(records=len(instance["sources"]), n=instance["n"], groups=len(loads),
                budget=budget, positive_groups=len(positive), threshold=threshold,
                excess=excess, loss=loss, nominal=nominal, optimum=nominal - loss)


def decision_statistics(directory, protocol):
    """Reduce local model payloads and witnesses to scalar diagnostics."""
    cases = {c["id"]: c for c in protocol["cases"] if c["panel"] in ("primary", "sensitivity")}
    models = {r["id"]: r["payload"] for r in study.rows(directory / "models.jsonl.gz") if r["id"] in cases}
    thresholds, reference_scores = {}, {}
    for call in study.rows(directory / "runs/primary/calls.jsonl.gz"):
        if call["method"] != "pces" or not call["complete"]:
            continue
        cid = call["case_id"]
        result, = call["results"]
        stats = threshold_duality(models[cid], result["x"], result["budget"])
        if stats["optimum"] != result["objective"]:
            raise ValueError("Inconsistent primary utility: " + cid)
        thresholds.setdefault(cid, stats)
    variants = [c for c in cases.values() if c["panel"] == "sensitivity"]
    if variants:
        baseline = {}
        for call in study.rows(directory / "runs/sensitivity/calls.jsonl.gz"):
            case = cases[call["case_id"]]
            if case["variant"] == "reference" and call["complete"]:
                baseline[case["name"]] = call["results"][0]["x"]
        for case in variants:
            cid = case["id"]
            if case["name"] in baseline:
                reference_scores[cid] = study.raw_value(
                    models[cid], baseline[case["name"]], case["budgets"][0])
    return dict(threshold_duality=thresholds, reference_decision_scores=reference_scores)


def ratio(cases, baseline, target="pces"):
    values = []
    for case in cases:
        methods = case["methods"]
        if all(methods[m]["complete_by_deadline"] for m in (baseline, target)):
            values.append(methods[baseline]["median_seconds"] / methods[target]["median_seconds"])
    return dict(common=len(values), gm=round(geometric_mean(values), 2) if values else None,
                faster=sum(v > 1 for v in values))


def comparison(block):
    return {
        method: dict(completed=data["complete_by_deadline"], total=data["configurations"],
                     **(ratio(block["configs"], method) if method != "pces" else {}))
        for method, data in block["methods"].items()
    }


def structural_statistics(structural):
    out = {}
    for ds, stats in structural["datasets"].items():
        sizes = [c["binary_variables"] for c in structural["configs"] if c["name"] == ds]
        out[ds] = dict(min_binary_variables=min(sizes), max_binary_variables=max(sizes),
                       max_local_options=stats["max_options"]["max"],
                       median_nontrivial_percent=round(stats["nontrivial_fraction"]["median"] * 100, 1),
                       max_local_states=stats["local_states"]["max"],
                       max_merge_candidates=stats["default_pair_candidates"]["max"],
                       max_search_nodes=stats["default_search_nodes"]["max"])
    return out


def native_runtime(primary):
    out = {}
    for method in ("scip", "highs", "cpsat"):
        times = {}
        for case in primary["configs"]:
            a, b = (case["methods"][m] for m in ("pces", method))
            if a["complete_by_deadline"] and b["complete_by_deadline"]:
                times[case["id"]] = dict(dataset=case["name"], pces_ms=a["median_seconds"] * 1000,
                                         baseline_ms=b["median_seconds"] * 1000)
        out[method] = times
    return out


def reliability(block):
    out = {}
    for method, data in block["methods"].items():
        gap = data["return_interval_summary"]["relative_gap"]["max"]
        out[method] = dict(completed=data["complete_by_deadline"], total=data["configurations"],
                           median_ms=round(1000 * data["median_seconds"], 2),
                           max_seconds=round(data["max_seconds"], 3),
                           max_gap_percent=round(100 * gap, 2) if gap is not None else None,
                           no_incumbent=data["no_incumbent_query_results"], late_calls=data["late_calls"])
    return out


def policy_complexity(block):
    out = {}
    for key, tier in block["tiers"].items():
        out[key] = {}
        for method in tier["methods"]:
            times = [c["methods"][method]["median_seconds"] for c in block["configs"]
                     if f"d={c['block']}" == key and c["methods"][method]["complete_by_deadline"]]
            out[key][method] = dict(completed=len(times), total=tier["configurations"],
                                    median_ms=round(median(times) * 1000, 2) if times else None)
    return out


def budget_geometry(block):
    out = {}
    for case in block["configs"]:
        xs = case["budgets"]
        ys = [case["references"][str(b)] for b in xs]
        slopes = [(y1-y0)/(b1-b0) for b0, b1, y0, y1 in zip(xs, xs[1:], ys, ys[1:])]
        if any(v > 0 for v in slopes) or slopes != sorted(slopes):
            raise ValueError("Budget geometry failure: " + case["id"])
        out[case["id"]] = dict(h=case["h"], budgets=xs, utility=ys, slopes=slopes)
    return out


def merge_comparison(block):
    groups = defaultdict(list)
    for case in block["configs"]:
        if case["merge_family"] == "merge_synthetic":
            name = "synthetic"
        elif case["id"].startswith("merge_policy_"):
            name = "persistence"
        else:
            name = "public"
        groups[name].append(case)
    return {k: dict(count=len(v), **ratio(v, "sss", "merge")) for k, v in groups.items()}


def derive(summary, structural, matched, audit):
    """Summarize the available panels without selecting particular outcomes."""
    panels = summary["panels"]
    primary = panels["primary"]
    validation = audit["raw_validation"]
    result = dict(configs=audit["expected_configurations"], unique_timed_calls=audit["actual_calls"],
                  matched_subset_calls=matched["calls"], additional_matched_timings=matched["additional_timed_calls"],
                  query_outcomes=validation["returned_query_results"],
                  decisions_checked=validation["original_decisions_checked"],
                  no_incumbent=validation["no_incumbent_results"])
    result["primary_comparison"] = comparison(primary)
    result["certificate_comparison"] = {
        label: dict(count=group["configurations"],
                    **{k: round(r["GM"], 2) if r["GM"] is not None else None
                       for k, r in group["ratios"].items()})
        for label, group in matched["strata"].items() if group["configurations"]
    }
    result["structural_statistics"] = structural_statistics(structural)
    result["native_solver_runtime"] = native_runtime(primary)
    result["execution_routes"] = {}
    result["primary_by_dataset"] = {}
    for dataset in structural["datasets"]:
        tier = primary["tiers"]["dataset=" + dataset]
        pc = tier["methods"]["pces"]
        result["execution_routes"][dataset] = dict(
            routes=pc["route_counts"], median_call_ms=round(pc["call_times"]["median"] * 1000, 1))
        result["primary_by_dataset"][dataset] = {
            key: round(r["geometric_mean"], 1) if r["geometric_mean"] is not None else None
            for key, r in tier["ratios"].items() if key.endswith("/pces")
        }
    result["bnb_vs_profile"] = ratio(primary["configs"], "bnb", "profile")
    if "batch" in panels:
        result["multi_budget_comparison"] = comparison(panels["batch"])
        result["budget_geometry"] = budget_geometry(panels["batch"])
    if "full" in panels:
        result["full_scale_evaluation"] = {
            str(c["h"]): dict(budget=c["budgets"][0], optimum=c["references"][str(c["budgets"][0])],
                              median_ms={m: round(v["median_seconds"] * 1000, 2) for m, v in c["methods"].items()})
            for c in panels["full"]["configs"]
        }
    result["deadline_reliability"] = {k: reliability(panels[k]) for k in ("centered", "opposed") if k in panels}
    if "coupled" in panels:
        cutsets = result["cutset_conditioning"] = {}
        for key, tier in panels["coupled"]["tiers"].items():
            gm = tier["ratios"]["scip/conditioned"]["geometric_mean"]
            cutsets[key] = dict(conditioned_ms=round(tier["methods"]["conditioned"]["median_seconds"] * 1000, 2),
                                scip_ms=round(tier["methods"]["scip"]["median_seconds"] * 1000, 2),
                                gm=round(gm, 2) if gm is not None else None)
    if "policy" in panels:
        result["policy_complexity"] = policy_complexity(panels["policy"])
    if "sensitivity" in panels:
        result["sensitivity_analysis"] = {
            c["id"]: {k: c[k] for k in ("reference_case_id", "reference_budget", "perturbed_budget",
                       "reference_optimum", "perturbed_objective", "reference_utility", "changed_actions", "total_actions")}
            for c in panels["sensitivity"]["sensitivity_effects"]["rows"]
        }
    if "index" in panels:
        estimates = panels["index"]["index_variability"]["leave_one_dataset_out"].values()
        effects = [v["geometric_mean"] for v in estimates if v["geometric_mean"] is not None]
        result["index"] = dict(**ratio(panels["index"]["configs"], "scan", "profile"),
                               leave_out=[round(min(effects), 2), round(max(effects), 2)] if effects else [])
    if "merge" in panels:
        result["merge"] = merge_comparison(panels["merge"])
    return result
