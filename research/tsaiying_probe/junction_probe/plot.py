import json
import statistics
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def main():
    data=json.loads(Path('results/analysis.json').read_text())
    stress=json.loads(Path('results/rules_summary.json').read_text())['stress_timing']
    names=['forward','scan','sham','slow','blind_wait']
    methods=['ppo','grpo','gr2po']
    fig,ax=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    x=np.arange(len(names));w=.38
    ax[0].bar(x-w/2,[data['rules'][n]['success_rate'] for n in names],w,label='training timing range')
    ax[0].bar(x+w/2,[stress[n]['success'] for n in names],w,label='wider timing',color='#e69f00')
    ax[0].set_xticks(x,names,rotation=20);ax[0].set_ylim(0,1.08);ax[0].set_ylabel('Success rate')
    ax[0].set_title('Scripted rules · 256 matched scenarios');ax[0].legend(fontsize=8)
    x=np.arange(len(methods));w=.25
    for j,(sense,label,color) in enumerate([('opaque','opaque','#0072b2'),('no_side','side view blocked','#d55e00'),('stress_timing','wider timing','#009e73')]):
        means=[];sds=[]
        for m in methods:
            v=[s[sense]['success_rate'] for s in data['learned'][m].values()]
            means.append(statistics.mean(v));sds.append(statistics.stdev(v))
        ax[1].bar(x+(j-1)*w,means,w,yerr=sds,label=label,color=color,capsize=2)
    ax[1].set_xticks(x,methods);ax[1].set_ylim(0,1.08)
    ax[1].set_title('Learned policies · 3 seeds, 256 scenarios each')
    ax[1].legend(fontsize=8)
    Path('results').mkdir(exist_ok=True)
    fig.savefig('results/comparison.png',dpi=170)


if __name__=='__main__':main()
