"""Optional static audit figure (requires matplotlib); no data mutations."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',required=True)
    args=parser.parse_args()
    root=Path(args.data)
    audit=json.loads((root/'audit.json').read_text())
    for extension in ('png','svg'):
        if (root/f'quality_overview.{extension}').exists():
            raise FileExistsError(root/f'quality_overview.{extension}')
    sessions=audit['sessions']
    fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    fig.suptitle(f"ID3 collection audit | {len(sessions)} sessions, {len(audit['episodes'])} episodes, "
                 f"{audit['total']['frames']:,} paired frames",fontsize=16)
    x=np.arange(len(sessions)); labels=[f'S{i+1}\n'+s['session_id'][17:23] for i,s in enumerate(sessions)]
    ax=axes[0,0]
    ax.bar(x-.17,[s['force_magnitude_rmse_N'] for s in sessions],width=.34,label='All frames',color='#a8c5de')
    ax.bar(x+.17,[s['contact_force_magnitude_rmse_N'] for s in sessions],width=.34,label='Real force >0.1 N',color='#225b89')
    ax.set(xticks=x,xticklabels=labels,ylabel='Force magnitude RMSE (N)',title='Background lowers aggregate error')
    ax.legend(frameon=False);ax.grid(axis='y',alpha=.2)
    ax=axes[0,1]
    ax.bar(x,[100*s['depth_coverage'] for s in sessions],color='#23887e')
    for i,s in enumerate(sessions):ax.text(i,100*s['depth_coverage']+1,f"{100*s['depth_coverage']:.1f}%",ha='center')
    ax.set(xticks=x,xticklabels=labels,ylim=(0,105),ylabel='Coverage of real contact frames (%)',title='Depth >1 µm when real force >0.1 N')
    ax.grid(axis='y',alpha=.2)
    ax=axes[1,0]
    rows=len(audit['episodes'])
    heat=np.zeros((rows,120))
    for i,e in enumerate(audit['episodes']):heat[i,e['active_sim_taxels']]=1
    ax.imshow(heat,aspect='auto',interpolation='nearest',cmap='Blues',vmin=0,vmax=1,extent=(-.5,119.5,rows-.5,-.5))
    ax.set(xlabel='Simulation taxel ID (unchanged order)',ylabel='Episode index',
           title=f"Only {len(audit['total']['active_sim_taxels'])} / 120 cells have positive depth")
    for i in range(1,rows):
        if audit['episodes'][i]['session_id']!=audit['episodes'][i-1]['session_id']:
            ax.axhline(i-.5,color='#999',lw=.5)
    e=max(audit['episodes'],key=lambda e:e['contact_force_magnitude_rmse_N'])
    with np.load(root/'episodes'/e['session_id']/(e['episode_id']+'.npz')) as p:
        t=p['time_s']; real=np.linalg.norm(p['real_force_N'],axis=1); sim=np.linalg.norm(p['sim_force_N'],axis=1); depth=p['sim_depth_m'].max(1)*1e6
    contact=t[real>.1];sel=(t>=contact[0]-1)&(t<=contact[-1]+1)
    ax=axes[1,1]
    ax.plot(t[sel],real[sel],label='Real force',color='#225b89')
    ax.plot(t[sel],sim[sel],label='Simulation force',color='#d27828')
    session_number=next(i+1 for i,s in enumerate(sessions) if s['session_id']==e['session_id'])
    ax.set(xlabel='Episode time (s)',ylabel='Force magnitude (N)',
           title=f"Largest contact RMSE: S{session_number} / {e['episode_id']}")
    twin=ax.twinx();twin.plot(t[sel],depth[sel],ls='--',color='#23887e',label='Max depth');twin.set_ylabel('Max geometry depth (µm)')
    lines,labels=ax.get_legend_handles_labels();other,other_labels=twin.get_legend_handles_labels();ax.legend(lines+other,labels+other_labels,frameon=False,fontsize=9,loc='upper left')
    fig.savefig(root/'quality_overview.png',dpi=170)
    fig.savefig(root/'quality_overview.svg')
    plt.close(fig)


if __name__=='__main__':main()
