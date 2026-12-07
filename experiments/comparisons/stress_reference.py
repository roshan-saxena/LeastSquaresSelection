"""Independent finite references on the 72 archived block and overlap cases."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import least_squares

def fit(X,y,ids,weights,driver="gelsd"):
    ids = np.asarray(ids,int)
    w = np.sqrt(np.asarray(weights)/np.max(weights))
    return lstsq(X[ids]*w[:,None], y[ids]*w, cond=1e-12, lapack_driver=driver)[0]

def witness(X,y,L,ids,weights):
    ids = np.asarray(ids,int)
    weights = np.asarray(weights,float)
    keep = weights > 0
    ids, weights = ids[keep], weights[keep]
    weights /= weights.sum()
    coeff = fit(X,y,ids,weights)
    return dict(indices=ids.tolist(),weights=weights.tolist(),
                ratio=float(np.sum((X@coeff-y)**2)/L),
                rank=int(np.linalg.matrix_rank(X[ids],tol=1e-8)))

def block(X,y,L,n,dims,require_span):
    d = X.shape[1]
    pos = 0
    states = {0:(0.,[],[])}
    for size in dims:
        cols = np.arange(pos,pos+size)
        ids = np.flatnonzero(np.linalg.norm(X[:,cols],axis=1)>1e-10)
        assert np.max(abs(X[np.ix_(ids,[i for i in range(d) if i not in cols])]), initial=0)<1e-9
        A = X[np.ix_(ids,cols)]
        norms=np.linalg.norm(A,axis=1)
        rays={}
        for i,direction in enumerate(A/norms[:,None]):
            key=tuple(direction.round(10))
            rays.setdefault(key,[]).append(i)
        assert len(rays)==size+1
        reps=[group[0] for group in rays.values()]
        masses=[]
        for group in rays.values():
            slopes=y[ids[group]]/norms[group]
            assert np.ptp(slopes)<1e-8
            masses.append(float(np.sum(norms[group]**2)/norms[group[0]]**2))
        options=[]
        for k in range(size if require_span else 0, size+2):
            for subset in itertools.combinations(range(size+1),k):
                local=[reps[j] for j in subset]
                weights=[masses[j] for j in subset] if k==size+1 else [1.]*k
                coeff=fit(A,y[ids],local,weights) if k else np.zeros(size)
                if 0<k<=size:
                    assert np.linalg.matrix_rank(A[local],tol=1e-8)==k
                cost=float(np.sum((A@coeff-y[ids])**2))
                options.append((cost,ids[local].tolist(),weights))
        updated={}
        for used,(old,si,sw) in states.items():
            for cost,idx,w in options:
                total=used+len(idx)
                if total<=n and (total not in updated or old+cost<updated[total][0]):
                    updated[total]=old+cost,si+idx,sw+w
        states=updated
        pos+=size
    loss,idx,w=min((v for k,v in states.items() if k>0),key=lambda a:a[0])
    out=witness(X,y,L,idx,w)
    assert abs(out["ratio"]-loss/L)<1e-7
    return out

def proper_span_distance(X, y):
    """Minimum relative distance from the full fit to any proper row span."""
    d = X.shape[1]
    full_fit = np.linalg.lstsq(X, y, rcond=1e-12)[0]
    units = X / np.linalg.norm(X, axis=1)[:, None]
    lines = []
    for direction in units:
        if not any(min(np.linalg.norm(direction - v), np.linalg.norm(direction + v)) < 1e-10
                   for v in lines):
            lines.append(direction)
    distances = []
    for basis in itertools.combinations(lines, d - 1):
        _, singular, vh = np.linalg.svd(np.asarray(basis), full_matrices=True)
        if singular[-1] > 1e-10:
            distances.append(abs(vh[-1] @ full_fit) / np.linalg.norm(full_fit))
    # Every proper row span extends to one of these rank-(d-1) spans.
    return min(distances)

def overlap(X,y,L,n,rng):
    N,d=X.shape
    possible=sum(math.comb(N,k) for k in range(1,n+1))
    if possible<=256:
        subsets=[s for k in range(1,n+1) for s in itertools.combinations(range(N),k)]
    else:
        subsets=set()
        for _ in range(5000):
            k=int(rng.integers(1,n+1))
            subsets.add(tuple(sorted(rng.choice(N,k,replace=False).tolist())))
            if len(subsets)==256: break
        subsets=sorted(subsets)
    outcomes=[witness(X,y,L,s,np.ones(len(s))) for s in subsets]
    candidates=sorted((v for v in outcomes if len(v["indices"])>v["rank"]),key=lambda v:v["ratio"])[:12]
    for cand in candidates:
        s=cand["indices"]
        for start in [np.zeros(len(s)-1),rng.uniform(-2,2,len(s)-1)]:
            def residual(z):
                return (X@fit(X,y,s,np.exp(np.r_[z,0.]))-y)/np.sqrt(L)
            res=least_squares(residual,start,bounds=(-12.,12.),max_nfev=120)
            outcomes.append(witness(X,y,L,s,np.exp(np.r_[res.x,0.])))
    return min(outcomes,key=lambda v:v["ratio"]), len(subsets),2*len(candidates)

def run(repo,out):
    import hashlib
    data=repo/"data"
    metadata=json.loads((data/"metadata.json").read_text())
    cases={}
    archival={}
    for path in sorted((repo/"results").glob("*.jsonl")):
        for line in path.open():
            r=json.loads(line)
            key=r.get("data_id","")
            if not key.startswith(("stress_blocks_","stress_overlap_")):continue
            if r.get("indices") and r.get("weights"):
                archival.setdefault(key,[]).append(r)
            if path.name=="stress.jsonl" and r.get("method")=="SpanCancel" and r.get("record_type") is None:
                cases[key]=r
    assert len(cases)==72
    results=[]
    with np.load(data/"inputs.npz") as arrays:
        for key,r in sorted(cases.items()):
            X,y=arrays[key+"/X"],arrays[key+"/y"]
            L=float(np.sum((X@np.linalg.lstsq(X,y,rcond=1e-12)[0]-y)**2))
            n=r["n"]
            sc=witness(X,y,L,r["indices"],r["weights"])
            assert np.isclose(sc["ratio"],r["ratio"],rtol=1e-8)
            item=dict(id=key,n=n,d=X.shape[1],N=len(y),family=r["dataset"],spancancel=sc)
            if r["dataset"]=="blocks":
                dims=metadata[key]["dims"]
                independent=block(X,y,L,n,dims,False)
                item["best_spanning"]=block(X,y,L,n,dims,True)
            else:
                seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:4],"little")
                independent,ns,na=overlap(X,y,L,n,np.random.default_rng(seed))
                distance = proper_span_distance(X, y)
                assert distance > 1e-7
                item.update(seed=seed,supports_searched=ns,optimized_starts=na,
                            min_relative_distance_to_proper_span=distance)
            options=[(independent,"independent"),(sc,"SpanCancel")]
            for old in archival.get(key,[]):
                if old.get("method")=="SpanCancel" or len(old["indices"])>n:continue
                val=witness(X,y,L,old["indices"],old["weights"])
                options.append((val,"archived feasible selection"))
            best,source=min(options,key=lambda a:a[0]["ratio"])
            item.update(independent=independent,best=best,best_source=source)
            for v in [sc,independent,best]+([item["best_spanning"]] if "best_spanning" in item else []):
                coeff=fit(X,y,v["indices"],v["weights"],"gelss")
                assert abs(np.sum((X@coeff-y)**2)/L-v["ratio"])<1e-7
            results.append(item)
    out.write_text(json.dumps(results,indent=1,allow_nan=False)+"\n")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    run(args.repo,args.out)

