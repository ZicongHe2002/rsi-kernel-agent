"""Score complete, paired device blocks using shared bracketing controls."""
from math import isfinite
from statistics import mean, median, quantiles


def paired_block(sweeps, arms, *, programs, scope, drift_limit, events=20):
    def reject(reason):
        return dict(status="inconclusive", reason=reason)

    if (len(sweeps) != 2 or not arms or len(set(arms)) != len(arms) or "P" in arms
            or scope not in {"public_call", "main_kernel"} or not isfinite(drift_limit) or drift_limit < 0):
        return reject("protocol")
    expected = ["P"]
    for arm in arms:
        expected.extend([arm, "P"])
    ratios = {arm: [] for arm in arms}
    controls, windows, devices = [], [], set()
    for rows, order in zip(sweeps, (expected, expected[::-1])):
        if [w.get("arm") for w in rows] != order:
            return reject("window_order")
        times = []
        for w in rows:
            arm = w["arm"]
            if not w.get("device") or w.get("scope") != scope or not programs.get(arm) or w.get("program") != programs[arm]:
                return reject("identity")
            devices.add(w["device"])
            samples = w.get("samples_ps", [])
            if len(samples) != events or any(type(t) is not int or t <= 0 for t in samples):
                return reject("samples")
            times.append(median(samples))
            windows.append(dict(arm=arm, p50_ps=times[-1], p90_ps=quantiles(samples, n=10, method="inclusive")[8]))
        controls.extend(times[::2])
        for i in range(1, len(times), 2):
            ratios[order[i]].append(times[i] / mean([times[i-1], times[i+1]]))
    if len(devices) != 1:
        return reject("different_devices")
    drift = (max(controls) - min(controls)) / min(controls)
    if drift > drift_limit:
        return reject("control_drift")
    return dict(status="measured", windows=windows, ratios=ratios, drift=drift, common_p_ps=mean(controls),
                equivalent_ps={k: mean(r) * mean(controls) for k, r in ratios.items()})
