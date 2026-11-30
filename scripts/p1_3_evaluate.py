import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Key body edges for a simplified 2D projection of 3D landmarks
EDGES = [(11,12),(11,13),(13,15),(12,14),(14,16),
         (11,23),(12,24),(23,24),(23,25),(25,27),(27,31),
         (24,26),(26,28),(28,32)]

def skeleton(ax, points, color, title):
    for i,j in EDGES:
        ax.plot([points[i,0],points[j,0]], [points[i,1],points[j,1]], color=color, lw=2)
    ax.scatter(points[:,0],points[:,1],s=10,c=color)
    ax.axhline(0,color='0.4',ls='--',lw=1,label='y=0 (reference)')
    ax.set_title(title)
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(alpha=.2)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--name',default='motion')
    parser.add_argument('--frame',type=int,default=None)
    args=parser.parse_args()
    root=Path(__file__).resolve().parent.parent
    folder=root/'data'/'processed'
    raw=np.load(folder/f'{args.name}_raw.npy')
    target=np.load(folder/f'{args.name}_target.npy')
    if raw.shape!=target.shape or raw.ndim!=3 or raw.shape[1:]!=(33,3):
        raise ValueError(f'Shape mismatch: {raw.shape} vs {target.shape}')
    out=root/'results'
    out.mkdir(parents=True,exist_ok=True)
    # Foot reference chosen by the provided height-correction algorithm.
    foot0=np.minimum(raw[:,31,1],raw[:,32,1]); foot1=np.minimum(target[:,31,1],target[:,32,1])
    fig,ax=plt.subplots(figsize=(10,4))
    ax.plot(foot0,label='Raw foot Y reference',lw=1.5)
    ax.plot(foot1,label='Corrected foot Y reference',lw=1.5)
    ax.set(xlabel='Detected-pose frame index', ylabel='Minimum foot-tip Y (m)',title='Foot-reference alignment before / after')
    ax.axhline(0,color='gray',ls='--',alpha=.6)
    ax.legend();ax.grid(alpha=.25);fig.tight_layout()
    fig.savefig(out/f'{args.name}_foot_reference.png',dpi=180)
    plt.close(fig)
    i = args.frame if args.frame is not None else int(np.argmax(np.abs(foot0)))
    if not 0<=i<len(raw): raise ValueError('Frame out of range')
    fig,axs=plt.subplots(1,2,figsize=(9,5),sharex=True,sharey=True)
    skeleton(axs[0],raw[i],'tab:orange',f'Raw — detected frame {i}')
    skeleton(axs[1],target[i],'tab:blue',f'After height correction — frame {i}')
    limx=np.r_[raw[i,:,0],target[i,:,0]];limy=np.r_[raw[i,:,1],target[i,:,1]]
    # Same axis scale for a fair visual comparison.
    dx=max(float(np.ptp(limx)),.3);dy=max(float(np.ptp(limy)),.3)
    for ax in axs:
        ax.set_xlim(float(limx.min())-.15*dx,float(limx.max())+.15*dx)
        ax.set_ylim(min(0,float(limy.min())-.1*dy),float(limy.max())+.1*dy)
    fig.suptitle('Same-frame comparison (2D X-Y projection of 3D points)')
    fig.tight_layout()
    fig.savefig(out/f'{args.name}_frame_comparison.png',dpi=180)
    plt.close(fig)
    print('Frames:',len(raw),'Landmarks per frame:',raw.shape[1])
    print('Raw foot-reference Y range:',float(foot0.min()),'to',float(foot0.max()))
    print('After foot-reference Y max abs:',float(np.max(np.abs(foot1))))
    print('Saved comparison images to:',out)
    print('NOTE: y=0 is an algorithmic reference; it does not independently verify the real physical floor.')

if __name__=='__main__':main()
