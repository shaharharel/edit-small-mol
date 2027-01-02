"""Render paired fixed-diagnostic and common validation histories without smoothing."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

names = ["Direct generation", "Continuous · 12K", "Hierarchical · 12K",
         "Continuous · Extended", "Hierarchical · Extended", "Specialized adapters",
         "Continuous · descriptors", "Continuous · graph",
         "Hierarchical · descriptors", "Hierarchical · graph"]
colors = ["#196899", "#b4471e"]
labels = ["Fixed training subset", "Common validation"]
def render(root):
    out = root / "completed-curves"
    out.mkdir(exist_ok=True)
    registry = pd.read_csv(root/"expansion17/reconciled.csv" if (root/"expansion17/reconciled.csv").exists() else root/"expansion17/registry.csv").set_index("arm")
    extra={"C1":"Synthetic contradictions","C2":"Synthetic hard negatives","D2":"Single-position conditioning","D3":"Contrastive alignment","D4":"Multi-layer conditioning"}
    arms=dict(zip("A1 A2 A3 A4 A5 A6 B1 B2 B3 B4".split(),names))
    arms.update({a:n for a,n in extra.items() if a in registry.index and str(registry.loc[a,"training"]).lower().split("|")[0] in ("complete","completed") and (root/"expansion17"/(a+".confirmed.json")).exists()})
    rows, summary = [], []
    overview, axes = plt.subplots((len(arms)+1)//2,2,figsize=(11,3*((len(arms)+1)//2)),layout="constrained")
    overview.suptitle("Product loss by optimizer step   /   Blue · fixed training subset     Orange · validation",fontsize=14)
    with PdfPages(out/"Learning-curves.pdf") as pdf:
        for i, (arm,name) in enumerate(arms.items()):
            path=root/"expansion17"/(arm+".production.jsonl") if arm in extra else root/(arm+".metrics.jsonl")
            events = [json.loads(s) for s in path.read_text().splitlines()]
            ev = [x for x in events if x["event"]=="evaluation"]
            steps = [x["step"] for x in ev]
            assert steps == sorted(set(steps)) and steps[-1]==registry.loc[arm,"step"]
            for x in ev:
                assert x["common"]["queries"]==308 and x["common"]["records"]==1124
                for key in ("diagnostic","common"):
                    z=x[key]
                    rows.append(dict(model=arm,step=x["step"],epoch=x["epoch"],population=key,
                        queries=z["queries"],records=z["records"],product=z["query_y"],
                        alignment=z["alignment"],**z["loss"]))
            best=min(ev,key=lambda x:x["common"]["query_y"])
            assert best["step"]==registry.loc[arm,"best_step"]
            b=best["step"]
            val=best["common"]["query_y"]
            train=best["diagnostic"]["query_y"]
            summary.append(dict(model=arm,best_step=b,best_epoch=best["epoch"],fixed_train=train,
                       validation=val,gap=val-train,last_step=steps[-1],last_validation=ev[-1]["common"]["query_y"]))
            fig, axs=plt.subplots(2,3,figsize=(13,7))
            fig.subplots_adjust(top=.78,bottom=.14,wspace=.27,hspace=.49)
            fig.text(.075,.924,f"{arm}    {name}",fontsize=19,weight="bold")
            fig.text(.075,.866,f"Best validation   {val:.5f}     /     Step {b:,}     /     Epoch {best['epoch']:.2f}     /     Train {train:.5f}     /     Gap {val-train:+.5f}",fontsize=12)
            data=pd.DataFrame(rows[-2*len(ev):])
            for ax,field,title in zip([axes.flat[i],*axs.flat],
                ["product","product","Y","F","H","S","alignment"],
                [f"{arm}   {name}","Product · query mean","Product · token mean","Formatting · token mean","Hypothesis · token mean","Strategy · token mean","JEPA alignment"]):
                if field not in data or data[field].isna().all():
                    ax.axis("off")
                    ax.text(.5,.5,title+"\nNot applicable",ha="center",color="#637484")
                    continue
                for key,color,label in zip(("diagnostic","common"),colors,labels):
                    d=data[data.population==key]
                    ax.plot(steps,d[field],".-",color=color,label=label,lw=1.6,ms=3)
                ax.set_title(title,loc="left",fontsize=11)
                ax.spines[["top","right"]].set_visible(False)
                ax.grid(axis="y",alpha=.23)
                ax.axvline(b,color="#526572",lw=.9,ls="--")
                if field=="product":
                    ax.scatter([b],[val],color=colors[1],s=34,zorder=5)
                if arm in ("B3","B4"):
                    ax.axvline(3500,color="#777777",ls=":",lw=1)
                ax.tick_params(labelsize=8)
            fig.legend(*axs[0,0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.93,.96),frameon=False)
            fig.text(.075,.047,f"Optimizer updates   •   Dashed line marks best product checkpoint   •   {ev[-1]['diagnostic']['queries']} training and 308 validation queries, evaluation mode"+("   •   Dotted line marks continuation" if arm in ("B3","B4") else ""),fontsize=10)
            pdf.savefig(fig)
            fig.savefig(out/(arm+".png"),dpi=180)
            plt.close(fig)
    if len(arms)%2: axes.flat[-1].axis("off")
    overview.savefig(out/"Overview.png",dpi=165)
    overview.savefig(out/"Overview.pdf")
    pd.DataFrame(rows).to_csv(out/"measurements.csv",index=False)
    pd.DataFrame(summary).to_csv(out/"checkpoints.csv",index=False)
if __name__=="__main__":
    render(Path(sys.argv[1]))
