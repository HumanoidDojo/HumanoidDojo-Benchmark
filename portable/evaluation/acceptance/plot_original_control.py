"""Plot measured original-repeat variability; never apply an equivalence gate."""
import argparse
from pathlib import Path
import numpy as np
from compare_physical_trajectory import recorded


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--repeat',type=Path,required=True)
    p.add_argument('--candidate',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    reference,repeat,candidate=[recorded(x) for x in [args.reference,args.repeat,args.candidate]]
    model,task=reference['result']['model'],reference['result']['public_task']
    times=reference['physical']['timestamps']-2
    for other in [repeat,candidate]:
        if other['joint_names'] != reference['joint_names']:
            raise ValueError('Recorded joint orders differ')
        if not np.array_equal(reference['physical']['timestamps'],other['physical']['timestamps']):
            raise ValueError('Recorded physical clocks differ')
        if not np.array_equal(reference['requests']['scored_step'],other['requests']['scored_step']):
            raise ValueError('Policy planning clocks differ')
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),layout='constrained')
    origin=reference['physical']['base_position'][0,:2]
    for data,label,color in [(reference,'Original reference','#4477aa'),(repeat,'Original repeat','#ee6677'),(candidate,'Current source','#228833')]:
        xy=data['physical']['base_position'][:,:2]-origin
        axes[0].plot(xy[:,0],xy[:,1],label=label,color=color,linewidth=1.2)
    axes[0].scatter([0],[0],color='black',s=25,label='Same initial position',zorder=5)
    axes[0].set(xlabel='World x displacement (m)',ylabel='World y displacement (m)',title='Recorded base paths (50 Hz)')
    axes[0].axis('equal');axes[0].legend(fontsize=8)
    for other,label,color in [(repeat,'Original / original','#ee6677'),(candidate,'Original / current','#228833')]:
        body=other['physical']['joint_position'][:,:29]-reference['physical']['joint_position'][:,:29]
        axes[1].plot(times,np.sqrt(np.mean(body*body,axis=-1)),color=color,label=label,linewidth=.9)
        latent=other['requests']['actions'][:,:,:64]-reference['requests']['actions'][:,:,:64]
        axes[2].plot(reference['requests']['scored_step']/500,np.sqrt(np.mean(latent*latent,axis=(1,2))),color=color,label=label,linewidth=.9)
    axes[1].set(xlabel='Scored simulation time (s)',ylabel='Body29 RMS difference (rad)',title='Measured joint positions (50 Hz)')
    axes[2].set(xlabel='Scored simulation time (s)',ylabel='SONIC64 RMS difference (dimensionless)',title='Full prediction blocks (5 Hz replanning)')
    for axis in axes:
        axis.grid(alpha=.2)
    axes[1].legend(fontsize=8);axes[2].legend(fontsize=8)
    fig.suptitle(f'{model} {task}: one independent original repeat; no bitwise or statistical-equivalence pass inferred',fontsize=11)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output.with_suffix('.svg'))
    fig.savefig(args.output.with_suffix('.png'),dpi=160)
    print(str(args.output.with_suffix('.svg')))


if __name__=='__main__':main()
