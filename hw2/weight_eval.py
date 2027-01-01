"""Final FVM errors, signed regional bias and paired differences. No training.
AI use: OpenAI Codex helped implement the diagnostic comparisons.
"""
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from integral_eval import (B, DATA, MM, DX, TRAIN_FRAMES, SEEDS, load, metrics, grouped, rel,
                           masks, region_stats, tip_profile, centerline, compare, fft, spectrum, SAMPLE)
D=B/"weights"
KEY=["group","residual","pde_weight"]
ZONES=("wet_interior","front","dry_exterior")
def write(stem,df):
    df.to_csv(D/(stem+".csv"),encoding="utf-8-sig",index=False,float_format="%.12g")
def save(stem,records,keys):
    df=pd.DataFrame(records)
    write(stem+"_by_seed",df)
    write(stem+"_summary",grouped(df,keys))

def evaluate(strong_only=False,anchors=False):
    items=load(D/"manifest.json")
    if anchors: items=[q for q in items if q["source"]!="weights"]
    elif strong_only: items=[q for q in items if q["residual"]!="box"]
    with np.load(DATA/"reference.npz") as f:data=dict(f)
    h=data["frames"].astype(float)
    mass=h[0].sum()
    spec=fft(h[SAMPLE])
    z=masks(h)
    test=np.zeros_like(h,dtype=bool)
    test[TRAIN_FRAMES[:,None],*np.divmod(data["interp_idx"],96)]=True
    assert test.sum()==140000
    true_prof=[tip_profile(centerline(f)) for f in h]
    old=pd.read_csv(B/"results"/"by_seed.csv").query("percent==10")
    archive=pd.read_csv(B/"integral"/"by_seed.csv")
    results=[];region=[];prof=[];time=[];curves=[]
    for item in items:
        base={k:item[k] for k in KEY+["seed"]}
        root=Path(item["path"])
        row=metrics(data,item,[],curves)
        row.pop("percent")
        row.update(base)
        row["dry_rmse_mm"]=row.pop("thin_rmse_mm")
        with np.load(root/"prediction.npz") as f:p=f["frames"].astype(float)
        m=p.sum(axis=(1,2))/mass
        pm=100*(m-1)
        neg=100*np.maximum(-p,0).sum(axis=(1,2))/mass
        d=p[141:]-p[140]
        a=h[141:]-h[140]
        scale=(h[141:]**2).sum()
        b=p[140]-h[140]
        # e_future = error at 7 s + error in change. Percent squared is additive.
        row.update(volume_mae_pct=np.abs(pm).mean(),volume_end_signed_pct=pm[-1],
                   volume_future_mae_pct=np.abs(pm[141:]).mean(),volume_train_max_pct=np.abs(pm[:141]).max(),
                   volume_drift_max_pct=100*np.abs(m-m[0]).max(),neg_mass_future_pct=neg[141:].mean(),
                   pos_volume_max_pct=np.abs(pm+neg).max(),signed_7_pct=pm[140],
                   change_error_pct=rel(d+h[140],h[141:]),delta_size_pct=100*np.sqrt((d*d).sum()/scale),
                   true_change_pct=100*np.sqrt((a*a).sum()/scale),
                   carry_sq=1e4*len(d)*(b*b).sum()/scale,interaction_sq=2e4*(b*(d-a)).sum()/scale)
        np.testing.assert_allclose(row["future_pct"]**2,row["carry_sq"]+row["change_error_pct"]**2+row["interaction_sq"],rtol=1e-6)
        for period,take in [("interp",test),("future",slice(141,None)),("at7",140),("train_grid",slice(1,141))]:
            f,v=h[take],p[take]
            total=(f*f).sum()
            for area in (*ZONES,"wet","dry"):
                mask=z[area][take]
                info=region_stats(f,v,mask)
                info.update(under_pct=100*(v[mask]<f[mask]).mean(),
                            neg_rmse_mm=MM*np.sqrt(np.mean(np.minimum(v[mask],0)**2)),
                            contribution_sq=1e4*np.sum((f[mask]-v[mask])**2)/total)
                region.append(dict(**base,period=period,region=area,**info))
                if area in ZONES:
                    key=period+"_"+area
                    row[key+"_mm"]=info["rmse_mm"]
                    for fld in ("bias_mm","under_pct","neg_pct","neg_rmse_mm","contribution_sq","sse_share_pct"):
                        row[key+"_"+fld]=info[fld]
                    if area=="dry_exterior":row[key+"_false_wet_pct"]=info["false_wet_pct"]
                if area=="wet":row[period+"_wet_bias_mm"]=info["bias_mm"]
                if area=="dry" and period=="future":
                    row.update(false_wet_pct=info["false_wet_pct"],dry_neg_pct=info["neg_pct"])
            if period in ("interp","future"):
                s=sum(row[period+"_"+x+"_contribution_sq"] for x in ZONES)
                np.testing.assert_allclose(s,row[period+"_pct"]**2,rtol=1e-6)
        row.update({r["band"]+"_pct":r["rel_pct"] for r in spectrum(spec,p[SAMPLE])})
        fronts=[]
        for i,t in enumerate(data["times_s"]):
            v=centerline(p[i]);r=compare(tip_profile(v),true_prof[i])
            fronts.append(r)
            time.append(dict(**base,time_s=t,rel_pct=rel(p[i],h[i]),volume_signed_pct=pm[i],neg_mass_pct=neg[i],
                             freeze_pct=rel(p[140],h[i]) if i>140 else np.nan,**r))
            if i==140:row.update(r)
            if i in (20,80,140,200):
                for j,q in enumerate(centerline(h[i])):
                    prof.append(dict(**base,time_s=t,x_mm=(j+.5)*DX,ref_mm=q,pred_mm=v[j]))
        for period,block in (("train",fronts[1:141]),("future",fronts[141:])):
            table=pd.DataFrame(block)
            for fld in ("abs_x50_mm","abs_x08_mm","width_mm","abs_width_mm","slope"):
                row[period+"_"+fld]=table[fld].mean()
            for lev in ("08","50"):
                row[period+"_valid"+lev+"_pct"]=100*table["abs_x"+lev+"_mm"].notna().mean()
        if item["source"]!="weights":
            previous=old if item["group"]=="conditions" else archive
            saved=previous[(previous.group==item["group"])&(previous.seed==item["seed"])].iloc[0]
            for k in set(row)&set(saved.index)-{"group","seed"}:
                np.testing.assert_allclose(row[k],saved[k],rtol=5e-7,atol=1e-8,equal_nan=True,err_msg=k)
        results.append(row)
    df=pd.DataFrame(results).sort_values(["pde_weight","residual","seed"])
    summary=grouped(df,KEY)
    print(summary[["group","interp_pct","future_pct","interp_wet_interior_bias_mm","width_mm","future_dry_exterior_false_wet_pct","change_error_pct"]].round(4).to_string(index=False))
    if strong_only or anchors:
        write("strong_summary" if strong_only else "anchors",summary)
        return
    assert len(df)==27 and len(curves)==8100 and all(df.groupby("group").seed.apply(lambda x:set(x)==set(SEEDS)))
    write("by_seed",df);write("summary",summary)
    save("region",region,KEY+["period","region"])
    save("track",time,KEY+["time_s"])
    save("profiles",prof,KEY+["time_s","x_mm"])
    hist=pd.DataFrame(curves).drop(columns=["percent","train_pct"]).replace("",np.nan)
    for k in ("pde","data","ic","bc","loss","val_pct"):hist[k]=pd.to_numeric(hist[k])
    save("history",hist,["group","step"])
    pairs=[]
    for seed in SEEDS:
        tab=df[df.seed==seed].drop(columns=["seed","residual"]).set_index("group")
        def delta(g,r):
            pairs.append(dict(comparison=g+"_minus_"+r,seed=seed,**(tab.loc[g]-tab.loc[r]).to_dict()))
        for left in tab.index:
            if left!="conditions":delta(left,"conditions")
        for pair in (["strong_w10","strong_w25","strong_w50","hybrid"],["box_w10","box_w25","box_w50","box"]):
            for left in pair[:-1]:delta(left,pair[-1])
            for left,right in zip(pair[1:],pair[:-1]):delta(left,right)
        for w in ("10","25","50"):delta("box_w"+w,"strong_w"+w)
        delta("box","hybrid")
    save("paired",pairs,["comparison"])
    print("PASS: all reference errors, three disjoint regions, paired seeds, frozen-state decomposition and originals.")
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--strong-only",action="store_true")
    ap.add_argument("--anchors",action="store_true")
    args=ap.parse_args()
    evaluate(args.strong_only,args.anchors)
