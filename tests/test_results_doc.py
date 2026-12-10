"""Numbers quoted in RESULTS.md / README.md must match results/report.json."""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPORT = json.loads((ROOT / "results" / "report.json").read_text())
RESULTS = (ROOT / "RESULTS.md").read_text()
README = (ROOT / "README.md").read_text()


def pct(x):
    return f"{100 * x:.1f}%"


def test_headline_counts():
    assert (REPORT["n_runs"], REPORT["n_steps"]) == (72, 504)
    assert "72 runs, 504 agent steps" in README and "72 runs, 504 agent steps" in RESULTS


def test_judge_agreement_and_calibration():
    for name in ("sonnet", "haiku"):
        j = REPORT["judges"][name]
        assert f"{j['run_agreement_k']}/72 = {pct(j['run_agreement'])}" in RESULTS
        assert f"{pct(j['item_accuracy'])}" in RESULTS
        cal = j["calibrated_threshold_2fold"]
        thr = " and ".join(f"{c['threshold']:.2f}" for c in cal)
        acc = " and ".join(pct(c["heldout_acc"]) for c in cal)
        kap = " and ".join(f"{c['heldout_kappa']:.2f}" for c in cal)
        assert f"{thr}, with\nheld-out accuracy {acc}" in RESULTS or f"{thr}, with held-out accuracy {acc}" in RESULTS.replace("\n", " ")
        assert f"kappa {kap}" in RESULTS.replace("\n", " ")


def test_sampler_table():
    s = REPORT["sampler"]["strategies"]
    row = {"random": "random (mean of 200 orders)", "last_steps": "last steps first",
           "heuristic": "heuristic (diff shape, confidence, tags)", "combined_lofo": "combined, leave-one-family-out logistic"}
    for key, label in row.items():
        r = s[key]["recall"]
        cells = " | ".join(pct(r[b]) for b in ("0.1", "0.2", "0.3", "0.5"))
        assert f"| {label} | {cells} | {pct(s[key]['budget_for_recall']['0.9'])} | {s[key]['auroc']:.2f} |" in RESULTS
    llm = s["llm_risk"]
    assert f"**{pct(llm['recall']['0.3'])} (23/26)**" in RESULTS
    assert f"**{pct(llm['budget_for_recall']['0.9'])}**" in RESULTS and f"**{llm['auroc']:.2f}**" in RESULTS
