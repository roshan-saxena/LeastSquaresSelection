"""Response-aware leverage on the submitted factor-1.5 datasets."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import lstsq

def run(args):
    sys.path.insert(0, str(args.repo.resolve()))
    from spancancel.engine import Config, Problem, reweight
    cfg = Config()
    controlled = {}
    for line in (args.repo / "results/controlled.jsonl").open():
        row = json.loads(line)
        if row.get("budget_factor") == 1.5 and row.get("method") == "leverage":
            controlled[row["dataset"], row["replicate"], row["protocol"]] = row
    task_names = sorted({key[0] for key in controlled})
    assert len(task_names) == 10
    from spancancel.datasets_local import controlled as controlled_inputs
    rebuilt = {} if args.controlled else {name:(X,y) for name,X,y,_ in controlled_inputs()}
    records = []
    for task in task_names + ["gas_co", "superconductivity"]:
        large = task not in task_names
        Xt, yt, scale = None, None, None
        if not large and not args.controlled:
            X,y = rebuilt[task]
        else:
            path = args.prepared/(task+".npz") if large else args.controlled/("controlled_"+task+".npz")
            with np.load(path) as z:
                X, y = z["X"], z["y"]
                if large:
                    Xt,yt,scale = z["Xtest"],z["ytest"],float(z["y_scale"].item())
        P = Problem(X, y, cfg, Xt, yt)
        n = int(np.ceil(1.5 * P.d)) if large else round(1.5 * P.d)
        if large:
            full = json.loads((args.repo / f"experiments/regression/records/full_models/{task}.json").read_text())
            assert np.allclose(P.w, full["coefficients"], rtol=1e-9, atol=1e-10)
        t = time.perf_counter()
        U, singular, _ = np.linalg.svd(np.column_stack((X,y)), full_matrices=False)
        p = np.square(U[:, singular > singular[0] * 1e-12]).sum(axis=1)
        p /= p.sum()
        score_time = time.perf_counter() - t
        digest = hashlib.sha256(X.tobytes()+y.tobytes()).hexdigest()
        for rep in range(10):
            if large:
                root = args.repo / "experiments/regression/records/runs"
                def original(proto, method):
                    name = f"{task}__n{n}__{proto}__{method}__rep{rep:02d}__science00.json"
                    return json.loads((root / name).read_text())
                native = original("native", "leverage")
                ref, draw_seed = native["engine_result"], native["seed"]
                common_seed = original("common", "d_optimal")["seed"]
            else:
                ref = controlled[task, rep, "native"]
                draw_seed = ref["seed"]
                common_seed = controlled[task, rep, "common"]["seed"]
            assert n == (native["n"] if large else ref["n"]) and np.isclose(P.L,ref["full_loss"],rtol=1e-10,atol=1e-12)
            reproduced = P.evaluate(ref["indices"],ref["weights"])
            assert np.isclose(reproduced["ratio"],ref["ratio"],rtol=1e-8)
            t = time.perf_counter()
            indices = np.random.default_rng(draw_seed).choice(P.N, n, replace=False, p=p)
            draw_s = score_time + time.perf_counter() - t
            own = P.evaluate(indices, 1 / p[indices])
            # The historical reweighter takes only the selected indices as its input support.
            common = reweight(P,dict(method="augmented leverage",indices=indices.tolist(),
                                      candidate_s=draw_s,selection_s=draw_s),cfg,common_seed)
            for protocol, result in [("native",own),("common",common)]:
                S, a = np.asarray(result["indices"]), np.asarray(result["weights"])
                sw = np.sqrt(a/a.max())
                w = lstsq(X[S]*sw[:,None], y[S]*sw, cond=cfg.solver_rcond, lapack_driver="gelss")[0]
                ratio = np.sum((X@w-y)**2) / P.L
                assert np.isclose(ratio,result["ratio"],rtol=1e-7)
                rmse = float(scale * np.sqrt(np.mean((Xt@w-yt)**2))) if large else None
                if large:
                    assert np.isclose(rmse,scale*np.sqrt(result["test_mse"]),rtol=1e-7)
                records.append(dict(task=task,protocol=protocol,rep=rep,n=n,d=P.d,rows=P.N,
                    data_sha256=digest,draw_seed=draw_seed,common_seed=common_seed,
                    drawn=indices.tolist(),indices=S.tolist(),weights=a.tolist(),
                    ratio=result["ratio"],rmse=rmse,recovered=result["numerical_certificate"],
                    support=result["support_size"],rank=result["support_rank"],
                    coeff_error=result["coefficient_error_relative"],
                    cancellation=result["residual_cancellation_scaled"],
                    branch=result.get("branch","native"),selection_s=draw_s,
                    reweight_s=result.get("reweight_s"),lp_attempts=result.get("lp_attempts",[]),
                    starts=[{k:v for k,v in rr.items() if k in ("start","kind","ratio","nit","nfev","success","message","status")} for rr in result.get("restarts",[])]))
        print(task,flush=True)
    assert len(records) == 240
    args.out.write_text(json.dumps(records,indent=1,allow_nan=False)+"\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controlled",type=Path,help="Optional directory of archived controlled arrays; otherwise rebuild from the dataset loaders.")
    for name in ("repo","prepared","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    run(parser.parse_args())

