"""Recheck front resolution and the actual change after 7 s, normalized by FVM.
OpenAI Codex helped implement these post-training diagnostics.
"""
import json
from pathlib import Path
from c30data import d, MM, END
import pandas as pd
import numpy as np
B=d.OUT/"study30"
R=B/"results"


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def evaluate():
    from c30measure import centerline, head, spectrum, fft, masks, SAMPLE
    with np.load(d.OUT/"reference.npz") as data:
        ref=data["frames"].astype(float)
    f=ref[END]
    zones=masks(f)
    profile=head(centerline(f))
    ref_fft=fft(ref[SAMPLE])
    h=ref[END+1:]
    change=h-f
    norm=rms(h)
    rows=[]
    for it in json.loads((B/"manifest.json").read_text(encoding="utf-8")):
        path=Path(it["path"])
        with np.load(path/"prediction.npz") as data:
            p=data["frames"].astype(float)
        delta=p[END+1:]-p[END]
        start_error=p[END]-h
        # Quadratic terms are normalized with the SAME future FVM energy.
        penalty=100*np.mean(delta**2)/(norm**2)
        credit=-200*np.mean(start_error*delta)/(norm**2)
        np.testing.assert_allclose(penalty-credit,100*(rms(p[END+1:]-h)**2-rms(start_error)**2)/norm**2)
        stats=head(centerline(p[END]))
        rows.append(dict(group=it["group"],percent=it["percent"],seed=it["seed"],
                    fvm_change_pct=100*rms(change)/norm,predicted_change_pct=100*rms(delta)/norm,
                    change_error_pct=100*rms(delta-change)/norm,penalty=penalty,credit=credit,
                    projection=np.mean(change*delta)/np.mean(change**2),
                    cosine=np.mean(change*delta)/(rms(change)*rms(delta)),
                    **stats,abs_x50_mm=abs(stats["x50_mm"]-profile["x50_mm"]),
                    **{k+"_rmse_mm":MM*rms((p[END]-f)[zones[k]]) for k in ("front","dry_exterior","wet_interior")},
                    **{t["band"]+"_pct":t["rel_pct"] for t in spectrum(ref_fft,p[SAMPLE])}))
    raw=pd.DataFrame(rows)
    assert len(raw)==39
    raw.to_csv(R/"motion.csv",index=False)
    ag=raw.groupby(["group","percent"],sort=False)[list(raw)[3:]].agg(["mean","std","count"])
    ag.columns=["_".join(a) for a in ag.columns]
    ag.reset_index().to_csv(R/"motion_summary.csv",index=False)
    return raw,profile


def plot(frame,baseline):
    from figures import plt, INK, RUST, BLUE
    from study_figures import style
    tests=[("predicted_change_pct","7초 이후 변화량 (%)",frame.fvm_change_pct.iloc[0]),
           ("change_error_pct","변화량 오차 (%)",frame.fvm_change_pct.iloc[0]),
           ("width_mm","7초 전선 폭 (mm)",baseline["width_mm"]),
           ("high_pct","고주파 상대 오차 (%)",None)]
    fig,axes=plt.subplots(1,len(tests),figsize=(13.3,4.1))
    fig.subplots_adjust(left=.05,right=.98,top=.72,bottom=.21,wspace=.4)
    fig.text(.027,.90,"시간에 따른 변화와 전선 해상도   |   같은 시드별 비교",size=16,color=INK,weight="bold")
    for j,(ax,(metric,title,h)) in enumerate(zip(axes,tests)):
        for i,g in enumerate(("mlp","hybrid","improved")):
            rows=frame[(frame.group==g)&(frame.percent==10)].sort_values("seed")[metric]
            for k,(v,c) in enumerate(zip(rows,[BLUE,RUST,"#008577"])):
                ax.scatter(i+(k-1)*.14,v,s=37,color=c,label=f"시드 {d.SEEDS[k]}" if i+j==0 else None,zorder=5)
            ax.plot([i-.26,i+.26],[rows.mean()]*2,lw=2.3,color=INK)
        if h is not None:ax.axhline(h,color="#6b8291",lw=1,ls="--")
        style(ax)
        ax.set(xticks=range(3),xticklabels=["Data","Hybrid","Adaptive"],xlim=(-.49,2.49))
        ax.set_title(title,weight="bold",loc="left",pad=10)
        ax.set_ylim(bottom=0)
    fig.legend(ncol=3,loc="upper right",bbox_to_anchor=(.99,.996),frameon=False)
    fig.text(.034,.029,"검은 선은 시드 평균입니다. 점선은 왼쪽부터 FVM 변화량, 7초 고정 시 변화량 오차, FVM 전선 폭입니다. 두 변화량 지표의 분모는 미래 FVM의 L₂ 노름입니다.",fontsize=10)
    fig.savefig(R/"motion.png",facecolor="white",dpi=175)


if __name__=="__main__":
    import sys, subprocess
    if "--plot" in sys.argv:
        plot(pd.read_csv(R/"motion.csv"),json.loads((R/"fvm_profile.json").read_text()))
    else:
        frame,baseline=evaluate()
        print("FVM",baseline)
        (R/"fvm_profile.json").write_text(json.dumps(baseline,indent=2))
        # Separate torch and Matplotlib for distributions with different OpenMP runtimes.
        subprocess.run([sys.executable,__file__,"--plot"],check=True)
