"""Plot summaries of cached model outputs only."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

out=Path(__file__).resolve().parent/"reports"
df=pd.read_csv(out/"replay_summary.csv")
styles=[
 ("random","Uniform random","#35495f","o"),
 ("paired_static","Fixed pairs","#0b8177","s"),
 ("paired_rule","Adaptive pairs","#cb482d","D"),
 ("paired_shuffled","Shuffled feedback","#976fbb","^"),
 ("size_matched","Size-matched random","#777777","v"),
 ("score_mean","Mean pathway score","#698dc3","p"),
 ("score_sum","Sum of pathway scores","#ba821f","X")]
fig,axes=plt.subplots(1,2,figsize=(11,5))
fig.subplots_adjust(top=.76,bottom=.26,left=.08,right=.97,wspace=.23)
fig.text(.035,.92,"Hypoblast  /  H4 offline replay",size=17,weight="bold",color="#203447")
fig.text(.035,.859,"323 prefiltered combinations   •   50 search seeds   •   Cached predictions only, no experimental endpoints",size=10,color="#42536a")
for ax,col,title in zip(axes,["proportion_mean","cosine_mean"],["Predicted target proportion","Expression cosine similarity"]):
    for key,label,color,marker in styles:
        g=df[df.method==key]
        ax.plot(g.budget,g[col],marker=marker,color=color,label=label,lw=2 if key=="paired_rule" else 1.5,
                ls="--" if key in {"size_matched","paired_shuffled"} else "-",ms=5)
    ax.set_title(title,loc="left",fontsize=11,pad=9)
    ax.set_xticks([4,8,12,16])
    ax.set_xlabel("Distinct combinations queried")
    ax.grid(axis="y",color="#e6ebf0")
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(labelsize=9)
axes[0].yaxis.set_major_formatter(PercentFormatter(1))
axes[0].set_ylim(0,.76)
fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False,fontsize=9,bbox_to_anchor=(.5,.02))
fig.savefig(out/"budget_curves.png",dpi=170)

