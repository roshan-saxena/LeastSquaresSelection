"""Read frozen and new records and produce the numerical summaries for R3."""
import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path

def save(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def summarize(repo,results,out):
    out.mkdir(exist_ok=True,parents=True)
    comparisons=json.loads((results/"label_comparison.json").read_text())
    tasks=sorted(set(r["task"] for r in comparisons))
    assert len(tasks)==12 and len(comparisons)==240
    cases=("gas_co","superconductivity")
    summaries=[]
    for t in tasks+["controlled aggregate"]:
        for p in ["native","common"]:
            rows=[r for r in comparisons if r["protocol"]==p and
                  (r["task"]==t or t=="controlled aggregate" and r["task"] not in cases)]
            names=sorted(set(r["task"] for r in rows))
            assert all(sorted(r["rep"] for r in rows if r["task"]==name)==list(range(10)) for name in names)
            means=[st.mean(r["ratio"] for r in rows if r["task"]==name) for name in names]
            starts=[s for r in rows for s in r["starts"] if s["start"]>=0]
            summaries.append(dict(task=t,protocol=p,datasets=len(names),draws=len(rows),
                train_ratio=st.geometric_mean(means),draw_sd=st.stdev(r["ratio"] for r in rows) if len(names)==1 else None,
                recovered=sum(r["recovered"] for r in rows),min_support=min(r["support"] for r in rows),
                max_support=max(r["support"] for r in rows),mean_test_rmse=st.mean(r["rmse"] for r in rows) if t in cases else None,
                optimized_starts=len(starts),iteration_limits=sum(s["nit"]==400 and not s["success"] for s in starts)))
    save(out/"label_summary.csv",summaries)
    stress=json.loads((results/"stress_reference.json").read_text())
    assert len(stress)==len(set(r["id"] for r in stress))==72
    rows=[]
    for r in stress:
        sc=r["spancancel"]; ref=r["best"]; independent=r["independent"]
        rows.append(dict(id=r["id"],family=r["family"],d=r["d"],N=r["N"],n=r["n"],spancancel=sc["ratio"],
             spanning=r.get("best_spanning",{}).get("ratio"),independent=independent["ratio"],best=ref["ratio"],
             gap=sc["ratio"]-ref["ratio"],independent_rank=independent["rank"],reference_rank=ref["rank"]))
    save(out/"stress_comparison.csv",rows)
    cost=[]
    for task,n in zip(cases,(15,123)):
        base=repo/"experiments/regression/records"
        records=[json.loads(f.read_text()) for f in sorted((base/"runs").glob(f"{task}__n{n}__native__spancancel__*.json"))]
        assert len(records)==3 and all(r["checks"]["passed"] for r in records)
        c=st.mean(r["timing"]["native_method_s"] for r in records)
        s=st.mean(r["timing"]["final_selected_fit_s"] for r in records)
        f=st.mean(r["engine_result"]["full_fit_s"] for r in records)
        full=json.loads((base/f"full_models/{task}.json").read_text())
        separate=full["timings"]["full_fit_s"]
        cost.append(dict(task=task,construction_s=c,compact_fit_s=s,paired_full_fit_s=f,separate_full_fit_s=separate,
             paired_additional_refits=math.ceil((c-f)/(f-s)),separate_additional_refits=math.ceil((c-separate)/(separate-s)),
             full_test_rmse=full["test_rmse_original"],
             heldout_prediction_difference_rmse=records[0]["metrics"]["test_prediction_difference_rmse_original"]))
    save(out/"case_costs.csv",cost)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("repo","results","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    summarize(args.repo,args.results,args.out)

