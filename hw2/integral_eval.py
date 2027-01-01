"""Benchmark all 9 final fields independently and keep every paired seed.
AI use: OpenAI Codex assisted with evaluation. No training, no clipping of scored predictions.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from c30measure import MM, DX, masks, centerline, head, spectrum, fft, SAMPLE
from design import OUT as DATA, SEEDS,WET,TRAIN_FRAMES
from study_metrics import metrics

B=DATA/"study30"
D=B/"integral"
def load(f):
    return json.loads(f.read_text(encoding="utf-8"))

def cases():
    return [r for r in load(B/"manifest.json")+load(D/"manifest.json")
            if r["percent"]==10 and r["group"] in ("hybrid","improved","box")]

def write(name,df):
    df.to_csv(D/(name+".csv"),encoding="utf-8-sig",index=False,float_format="%.12g")

def grouped(df,keys):
    assert not df.duplicated(keys+["seed"]).any()
    groups=df.drop(columns="seed").groupby(keys,sort=False,dropna=False)
    assert groups.size().eq(3).all()
    return groups.mean().join(groups.std(ddof=1).add_suffix("_sd")).reset_index()

def save(name,records,keys):
    df=pd.DataFrame(records)
    write(name+"_by_seed",df)
    write(name+"_summary",grouped(df,keys))
    return df

def rel(p,h):
    return 100*np.sqrt(((p-h)**2).sum()/(h*h).sum())

def region_stats(f,p,zone):
    err=p[zone]-f[zone]
    return dict(n=int(zone.sum()),area_pct=100*zone.mean(),rmse_mm=MM*np.sqrt(np.mean(err**2)),
                bias_mm=MM*err.mean(),mae_mm=MM*np.abs(err).mean(),
                false_wet_pct=100*(p[zone]>=WET).mean() if not np.any(f[zone]>=WET) else np.nan,
                neg_pct=100*(p[zone]<0).mean(),sse_share_pct=100*np.sum(err**2)/np.sum((p-f)**2))

def tip_profile(v):
    r=head(v)
    # First absolute crossing downstream of peak. Distinct from global threshold tip.
    j=np.argmax(v)
    hits=np.flatnonzero(v[j+1:]<.08)
    loc=np.nan
    if len(hits) and v[j]>=.08:
        k=j+hits[0]
        loc=(k+.5+(v[k]-.08)/(v[k]-v[k+1]))*DX
    return dict(**r,x08_mm=loc)

def compare(out,ref):
    return dict(**out,**{"ref_"+k:v for k,v in ref.items()},
                abs_x50_mm=abs(out["x50_mm"]-ref["x50_mm"]),
                abs_x08_mm=abs(out["x08_mm"]-ref["x08_mm"]),
                abs_width_mm=abs(out["width_mm"]-ref["width_mm"]))

def eval_all(partial):
    with np.load(DATA/"reference.npz") as f: data=dict(f)
    h=data["frames"].astype(float)
    times=data["times_s"]
    mass=h[0].sum()
    initial_ml=mass*MM*DX**2/1000
    trainmask=np.zeros_like(h,dtype=bool)
    trainmask[TRAIN_FRAMES[:,None],*np.divmod(data["interp_idx"],96)]=True
    zone=masks(h)
    select={"interp":trainmask,"future":np.s_[141:],"at7":np.s_[140],"train_grid":np.s_[1:141]}
    regions=["wet","dry","wet_interior","dry_exterior","front"]
    true_profiles=[tip_profile(centerline(f)) for f in h]
    print("FVM initial mL",initial_ml,"7s",true_profiles[140])
    summary=[]; tracks=[]; loc=[]; profiles=[]; history=[]; timeline=[]; tip_rows=[]
    ref_fft=fft(h[SAMPLE])
    ref_cent=np.stack([centerline(f) for f in h])
    old=pd.read_csv(B/"results"/"by_seed.csv")
    right=pd.read_csv(B/"results"/"motion.csv")
    for item in cases():
        g,seed=item["group"],item["seed"]
        base=dict(group=g,seed=seed)
        path=Path(item["path"])
        if g=="box" and partial: continue
        c=load(path/"config.json")
        assert c["residual"]==("box" if g=="box" else "strong") and c["ic_bc"]==1 and c["labels"]==5600
        with np.load(path/"prediction.npz") as f:
            p=f["frames"].astype(float)
        row=metrics(data,item,timeline,history)
        row.pop("percent")
        row["dry_rmse_mm"]=row.pop("thin_rmse_mm")
        m=p.sum(axis=(1,2))/mass
        neg=(-np.minimum(p,0)).sum(axis=(1,2))/mass
        nonneg=m+neg
        pm=100*(m-1)
        row.update(volume_mae_pct=np.abs(pm).mean(),volume_end_signed_pct=pm[-1],
                   volume_future_mae_pct=np.abs(pm[141:]).mean(),volume_train_max_pct=np.abs(pm[:141]).max(),
                   volume_drift_max_pct=100*np.abs(m-m[0]).max(),initial_ml=initial_ml,
                   neg_mass_future_pct=100*neg[141:].mean(),pos_volume_max_pct=100*np.abs(nonneg-1).max(),
                   signed_7_pct=pm[140],change_error_pct=rel(p[141:]-p[140]+h[140],h[141:]))
        # Check on FVM thresholds both including the front and disjoint from the front.
        for period,take in select.items():
            f,v=h[take],p[take]
            for area in regions:
                stats=region_stats(f,v,zone[area][take])
                loc.append(dict(**base,period=period,region=area,**stats))
                if period=="future" and area in ("wet","dry"):
                    np.testing.assert_allclose(stats["rmse_mm"],row[area+"_rmse_mm"],atol=1e-10)
                    if area=="dry":row.update(false_wet_pct=stats["false_wet_pct"],dry_neg_pct=stats["neg_pct"])
                if area in ("wet_interior","dry_exterior","front"):
                    row[period+"_"+area+"_mm"]=stats["rmse_mm"]
        pred_profiles=[tip_profile(centerline(f)) for f in p]
        specs={k["band"]+"_pct":k["rel_pct"] for k in spectrum(ref_fft,p[SAMPLE])}
        row.update(**specs)
        for k,t in enumerate(times):
            r=compare(pred_profiles[k],true_profiles[k])
            if k==140:row.update(**r)
            if k==200:
                for key in ("abs_x50_mm","width_mm","abs_width_mm","abs_x08_mm","slope"):
                    row["final_"+key]=r[key]
            tracks.append(dict(**base,time_s=t,volume_signed_pct=pm[k],mass_ml=initial_ml*m[k],
                              neg_mass_pct=100*neg[k],rel_pct=rel(p[k],h[k]),pos_mass_pct=100*nonneg[k],
                              **r))
            if k in (20,80,140,200):
                for i,v in enumerate(centerline(p[k])):
                    profiles.append(dict(**base,time_s=t,x_mm=(i+.5)*DX,ref_mm=ref_cent[k,i],pred_mm=v))
        front=pd.DataFrame([compare(pred_profiles[k],true_profiles[k]) for k in range(len(h))])
        for k,sl in (("train",slice(1,141)),("future",slice(141,None))):
            a=front.iloc[sl]
            for var in ("abs_x50_mm","abs_x08_mm","width_mm","abs_width_mm","slope"):
                row[k+"_"+var]=a[var].mean()
            row[k+"_valid08_pct"]=a.abs_x08_mm.notna().mean()*100
            row[k+"_valid50_pct"]=a.abs_x50_mm.notna().mean()*100
        # The historical HW1 global 0.08 mm threshold may be invalid with dry-film artifacts.
        diagnostics=pd.read_csv(path/"diagnostics.csv")
        np.testing.assert_allclose(100*diagnostics.volume_error,np.abs(pm),atol=1e-6)
        row["hw1_tip_valid_pct"]=100*diagnostics.front_pred_mm.notna().mean()
        if g!="box":
            def pick(tab):return tab[(tab.group==g)&(tab.seed==seed)&(tab.percent==10)].iloc[0]
            for k in ("interp_pct","future_pct","train_pct","volume_max_pct","wet_rmse_mm"):
                np.testing.assert_allclose(row[k],pick(old)[k])
            for k in ("width_mm","abs_x50_mm","slope","high_pct","change_error_pct"):
                np.testing.assert_allclose(row[k],pick(right)[k])
        summary.append(row)
    dest=D/("baseline" if partial else "summary")
    df=pd.DataFrame(summary)
    if partial:
        write("baseline",grouped(df,["group"]))
        return
    assert len(df)==9 and len(history)==2700
    write("by_seed",df)
    write("summary",grouped(df,["group"]))
    save("region",loc,["group","period","region"])
    save("track",tracks,["group","time_s"])
    save("profiles",profiles,["group","time_s","x_mm"])
    hist=pd.DataFrame(history).drop(columns=["percent","train_pct"]).replace("",np.nan)
    for k in ("data","ic","bc","pde","loss","val_pct"):
        hist[k]=pd.to_numeric(hist[k])
    write("history_by_seed",hist)
    write("history_summary",grouped(hist,["group","step"]))
    delta=[]
    for other in ("hybrid","improved"):
        for seed in SEEDS:
            u=df[df.seed==seed].set_index("group").astype(float)
            delta.append(dict(comparison="box_minus_"+other,**(u.loc["box"]-u.loc[other]).to_dict(),original_seed=seed))
    diff=pd.DataFrame(delta).drop(columns="seed").rename(columns={"original_seed":"seed"})
    write("paired_by_seed",diff)
    write("paired_summary",grouped(diff,["comparison"]))
    print("PASS all three seeds and three methods. Primary outcomes:")
    print(grouped(df,["group"])[["group","interp_pct","future_pct","width_mm","abs_x50_mm","wet_rmse_mm","dry_rmse_mm","volume_max_pct"]].to_string(index=False))

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--baseline",action="store_true")
    eval_all(ap.parse_args().baseline)
