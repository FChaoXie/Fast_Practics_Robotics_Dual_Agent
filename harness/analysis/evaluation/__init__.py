"""Paired offline evaluation. Only the outer runner can supply independent labels."""

from collections import Counter, defaultdict
from math import isfinite
from random import Random
from statistics import fmean, median

from ..accounting import WAITING, request_events


def _quantile(values, p):
    xs = sorted(values)
    if not xs:
        return None
    x = (len(xs) - 1) * p
    i = int(x)
    return xs[i] + (xs[min(i + 1, len(xs) - 1)] - xs[i]) * (x - i)


def _duration(value):
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError("Expected a finite, nonnegative duration")
    return value


def union_seconds(intervals, elapsed_s):
    """Deduplicate nested and overlapping intervals on the trial's monotonic clock."""
    end = total = 0.0
    for a, b in sorted(intervals):
        if _duration(b) < _duration(a):
            raise ValueError("Reversed interval")
        total += max(0, min(b, elapsed_s) - max(a, end))
        end = max(end, b)
    return total


def _trial(record, deadline_s):
    row = dict(record)
    label = row.get("ground_truth")
    if label is not None and type(label) is not bool:
        raise ValueError("Ground truth must be a boolean or null")
    elapsed = row.get("elapsed_s")
    deadline = row.get("deadline_s")
    if deadline is None:
        deadline = deadline_s
    elif deadline_s is not None and deadline != deadline_s:
        raise ValueError("Trial deadline differs from the experiment deadline")
    if deadline is not None and _duration(deadline) == 0:
        raise ValueError("Deadline must be positive")
    if elapsed is not None:
        _duration(elapsed)
    status = row.get("status")
    late = elapsed is not None and deadline is not None and elapsed > deadline
    timed_out = late or status in ("TIMEOUT", "TIMED_OUT") or row.get("timeout") is True
    # Label gaps stay in the denominator. Missing clocks cannot establish an on-time pass.
    passed = (status == "SUCCEEDED" and label is True and not timed_out
              and elapsed is not None and deadline is not None)
    row.update(passed=passed, deadline_s=deadline, timed_out=timed_out,
               capped_s=elapsed if passed else deadline,
               false_pass=status == "SUCCEEDED" and label is False)
    if row.get("input_tokens") is not None and row.get("output_tokens") is not None:
        row["total_tokens"] = row["input_tokens"] + row["output_tokens"]
    if elapsed is not None and "intervals" in row:
        spans = row["intervals"]
        wait = spans.get("human", []) + spans.get("pause", [])
        row.update(wait_s=union_seconds(wait, elapsed), waits=len(wait))
        row["autonomous_s"] = elapsed - row["wait_s"]
        for category in ("model", "vision", "tools", "recovery", "critic"):
            if category in spans:
                row[category + "_s"] = union_seconds(spans[category], elapsed)
    return row


def _rate(count, total):
    return count / total if total else None


def _mean(rows, key):
    # Never present costs from the subset that happened to have instrumentation
    # as the full-sample cost.
    if rows and all(r.get(key) is not None for r in rows):
        return fmean(r[key] for r in rows)
    return None


def _summary(rows):
    n = len(rows)
    status = [r.get("status") for r in rows]
    successes = [r["elapsed_s"] for r in rows if r["passed"]]
    timeouts = sum(r["timed_out"] for r in rows)
    missing = sum(r.get("ground_truth") is None for r in rows)
    no_clock = sum(r.get("elapsed_s") is None or r["deadline_s"] is None for r in rows)
    summary = dict(trials=n, independent_successes=len(successes),
                   independent_success_rate=_rate(len(successes), n) if no_clock < n and missing < n else None,
                   missing_labels=missing, missing_clocks=no_clock,
                   false_successes=sum(r["false_pass"] for r in rows) if n > missing else None,
                   failures=n - len(successes), cancellations=status.count("CANCELLED"),
                   timeouts=timeouts, timeout_rate=_rate(timeouts, n),
                   complete_labels_and_clocks=bool(n) and not (missing or no_clock),
                   p50_s=_quantile(successes, .5), p90_s=_quantile(successes, .9),
                   query_p95_ms=_quantile([_duration(t) for r in rows for t in r.get("query_ms", [])], .95))
    for field in ("capped_s", "autonomous_s", "wait_s", "waits", "model_s", "vision_s",
                  "tools_s", "recovery_s", "critic_s", "async_review_s", "actions", "rework",
                  "model_requests", "input_tokens", "output_tokens", "total_tokens", "critic_tokens",
                  "critic_token_upper_bound", "experience_bytes", "delivered", "delivery_unknown",
                  "executed", "verified_gains", "opportunities", "recommended", "adopted"):
        summary["mean_" + field] = _mean(rows, field)
    for metric, num, den in (("coverage", "recommended", "opportunities"),
                             ("adoption", "adopted", "recommended"),
                             ("first_pass_rate", "first_passes", "choices"),
                             ("recovery_rate", "recovered", "switches")):
        count, total = _mean(rows, num), _mean(rows, den)
        summary[metric] = _rate(count, total) if count is not None else None
    return summary


_STRATUM = ("task_family", "difficulty", "platform")
_COHORT = ("start_mode", "temperature")


def _key(row, names):
    return tuple(row.get(k, "unspecified") for k in names)


def _index(rows):
    index = {}
    for r in rows:
        if r.get("scene") is None or r.get("seed") is None or r["deadline_s"] is None:
            continue
        key = (_key(r, _STRATUM), r["scene"], r["seed"])
        if key in index:
            raise ValueError("Duplicate trial for a scene and seed in one group")
        index[key] = r
    return index


def _paired(left, right, bootstrap, seed):
    # Never pair traces by their position. Resumes and cold starts are separate cohorts.
    a, b = _index(left), _index(right)
    clusters = defaultdict(list)
    pairs = []
    for key in sorted(a, key=repr):
        if key not in b:
            continue
        l, r = a[key], b[key]
        if l["deadline_s"] != r["deadline_s"]:
            raise ValueError("Paired trials must use identical deadlines")
        clusters[key[1]].append((l, r))
        pairs.append((l, r))
    both = [(l["elapsed_s"], r["elapsed_s"]) for l, r in pairs if l["passed"] and r["passed"]]

    def differences(sample):
        delta = fmean(r["passed"] - l["passed"] for l, r in sample) if sample else None
        savings = [l["elapsed_s"] - r["elapsed_s"] for l, r in sample if l["passed"] and r["passed"]]
        return delta, median(savings) if savings else None

    change, savings = differences(pairs)
    rates, times = [], []
    chunks = list(clusters.values())
    if len(chunks) >= 2 and bootstrap:
        rng = Random(seed)
        timed_clusters = sum(any(l["passed"] and r["passed"] for l, r in chunk) for chunk in chunks)
        for _ in range(bootstrap):
            selected = rng.choices(chunks, k=len(chunks))
            rate, seconds = differences([pair for chunk in selected for pair in chunk])
            rates.append(rate)
            if seconds is not None and timed_clusters >= 2:
                times.append(seconds)

    def bounds(data):
        return [_quantile(data, .025), _quantile(data, .975)] if data else None

    report = dict(pairs=len(pairs), independent_scenes=len(chunks),
                  unpaired_baseline=len(left) - len(pairs), unpaired_candidate=len(right) - len(pairs),
                  incomplete_pairs=sum(any(row.get("ground_truth") is None or row.get("elapsed_s") is None
                                           for row in pair) for pair in pairs),
                  both_successes=len(both), success_rate_delta=change,
                  success_rate_delta_ci95=bounds(rates), median_saved_s=savings,
                  median_saved_ci95_s=bounds(times), timed_bootstrap_samples=len(times))
    for i, side in enumerate(("baseline", "candidate")):
        times = [p[i] for p in both]
        report[side] = dict(p50_s=_quantile(times, .5), p90_s=_quantile(times, .9))
    return report


def _report(groups, comparisons, bootstrap, seed):
    summaries = {group: _summary(rows) for group, rows in groups.items()}
    pairs = {f"{right}_vs_{left}": _paired(groups[left], groups[right], bootstrap, seed)
             for left, right in comparisons if left in groups and right in groups}
    return dict(groups=summaries, comparisons=pairs)


def evaluate(groups, *, deadline_s=None, bootstrap=1000, seed=0, training_sources=()):
    """Evaluate actual trial records, stratified by entry point and startup state.

    Keep every assigned record, including failed, unlabelled and cancelled runs.
    The returned C-vs-A time saving has sign A minus C, success change C minus A.
    """
    if type(bootstrap) is not int or bootstrap < 0:
        raise ValueError("bootstrap must be a nonnegative integer")
    groups = {name: list(trials) for name, trials in groups.items()}
    unfinished = {name: dict(Counter(row["status"] for row in trials if row.get("status") in WAITING))
                  for name, trials in groups.items()}
    groups = {name: [_trial(row, deadline_s) for row in trials if row.get("status") not in WAITING]
              for name, trials in groups.items()}
    rows = [row for group in groups.values() for row in group]
    training = set(training_sources)
    if training and any(not r.get("source") or r["source"] in training for r in rows):
        raise ValueError("Missing held-out source or overlap with training")
    comparisons = [("A", "B"), ("A", "C"), ("A", "D"), ("B", "C"), ("D", "C")]
    if len(groups) == 2:
        order = sorted(groups) if set(groups) <= {"A", "B", "C", "D"} else list(groups)
        comparisons = [("D", "C")] if order == ["C", "D"] else [tuple(order)]
    reports = []
    for key in sorted({_key(r, _COHORT) for r in rows}):
        cohort = {g: [r for r in trials if _key(r, _COHORT) == key] for g, trials in groups.items()}
        report = _report(cohort, comparisons, bootstrap, seed)
        report.update(zip(_COHORT, key))
        report["strata"] = []
        strata = {_key(r, _STRATUM) for group in cohort.values() for r in group}
        for sk in sorted(strata):
            subset = {g: [r for r in trials if _key(r, _STRATUM) == sk] for g, trials in cohort.items()}
            stratum = _report(subset, comparisons, bootstrap, seed)
            stratum.update(zip(_STRATUM, sk))
            report["strata"].append(stratum)
        report["family_macro"] = {}
        for g, trials in cohort.items():
            families = [_summary([r for r in trials if _key(r, _STRATUM)[0] == family])
                        for family in sorted({s[0] for s in strata})]
            report["family_macro"][g] = {k: _mean(families, k)
                                          for k in ("independent_success_rate", "mean_capped_s")}
        reports.append(report)
    return dict(cohorts=reports, unfinished=unfinished, bootstrap=bootstrap, bootstrap_seed=seed)


def trial_from_trace(events):
    """Convert explicit external labels and timings only. Never infer truth from a tool."""
    final = next((e for e in reversed(events) if e["kind"] == "result"), {})
    trial = {**final, **(final.get("evaluation") or {}), "status": final.get("status")}
    if trial.get("elapsed_s") is None and trial.get("elapsed_ms") is not None:
        trial["elapsed_s"] = trial["elapsed_ms"] / 1000
    lookups = [e for e in events if e["kind"] == "recommendation"]
    answers = [e for e in events if e["kind"] == "recommendation_result"]
    if lookups:
        trial.setdefault("query_ms", [e["elapsed_ms"] for e in lookups if "elapsed_ms" in e])
        trial.setdefault("critic_token_upper_bound", sum(e.get("tokens", 0) for e in lookups))
        trial.setdefault("opportunities", len(lookups))
        from harness.analysis.experience.evidence import project, prepare
        from harness.analysis.experience.summary import _recommendations
        rows = [project(e, e.get("seq", i + 1)) for i, e in enumerate(events)]
        prepare(rows)
        ledger = _recommendations(rows)
        trial.setdefault("experience_bytes", sum(r["reserved_bytes"] for r in ledger))
        trial.setdefault("delivered", sum(r["delivery"] == "received" for r in ledger))
        trial.setdefault("delivery_unknown", sum(r["delivery"] == "unknown" for r in ledger))
        trial.setdefault("executed", sum(bool(r["executed_seq"]) for r in ledger))
        trial.setdefault("verified_gains", sum(r["verified_gain"] is True for r in ledger))
        sent = [r["request"] for r in ledger if r["tokens"] and r["tool"] and r["delivery"] in (None, "received")]
        trial.setdefault("recommended", len(sent))
        adopted = [e["adopted"] for e in answers if e.get("request") in sent and type(e.get("adopted")) is bool]
        if len(adopted) == len(sent):
            trial.setdefault("adopted", sum(adopted))
    # Only combine provider counts when every logical request has a usage receipt.
    requests = request_events(events)
    if requests:
        trial.setdefault("model_requests", len(requests))
    if requests and all(r.get("request_id") for r in requests):
        results = {e["request_id"]: e for e in events if e["kind"] == "reasoning_result" and e.get("request_id")}
        answers = [results[r["request_id"]] for r in requests if r["request_id"] in results]
    if requests and len(answers) == len(requests):
        for key, alternative in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens")):
            usage = [e.get("usage") or {} for e in answers]
            counts = [row.get(key, row.get(alternative)) for row in usage]
            if all(type(n) is int and n >= 0 for n in counts):
                trial.setdefault(key, sum(counts))
    return trial
