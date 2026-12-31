"""Vectorized Swiss projections with explicit pairing and tie-break assumptions."""
import numpy as np

RULES = ("BHC1","BH","SB","PS","DE","WIN","BWG")


def pair(points, active, seed_order, met, colors, last_color, streak, had_bye):
    """Split each score bracket into upper/lower halves, floating its lowest seed."""
    runs = len(points)
    row = np.arange(runs)
    order = np.broadcast_to(seed_order, (runs,len(active))).copy()
    order = np.take_along_axis(order,np.argsort(-points[:,seed_order],kind="stable"),axis=1)
    bye = None
    if len(active)%2:
        eligible = ~had_bye[row[:,None],order]
        if not eligible.any(axis=1).all():
            raise ValueError("No eligible player for a Swiss bye")
        pos = len(active)-1-eligible[:,::-1].argmax(axis=1)
        bye = order[row,pos]
        order = order[np.arange(len(active))!=pos[:,None]].reshape(runs,-1)
    width = order.shape[1]
    scores = points[row[:,None],order]
    paired = np.empty_like(order)
    # Even boundaries end a bracket. A leftover player floats into the next.
    boundaries = scores[:,1:]!=scores[:,:-1]
    starts = np.maximum.accumulate(np.where(np.c_[np.ones(runs,bool),boundaries],
                                            np.arange(width),0),axis=1)
    ends = np.minimum.accumulate(np.where(np.c_[boundaries,np.ones(runs,bool)],
                                         np.arange(1,width+1),width)[:,::-1],axis=1)[:,::-1]
    k = np.arange(0,width,2)
    start = starts[:,::2]
    start = start + start%2
    half = (ends[:,::2]-start)//2
    floating = scores[:,::2]!=scores[:,1::2]
    index = np.where(floating,k,start+(k-start)//2)
    paired[:,::2] = order[row[:,None],index]
    paired[:,1::2] = order[row[:,None],index+np.where(floating,1,half)]
    # Repair repeat opponents by exchanging partners, including earlier boards
    # if a conflict survives to the end of the draw.
    for k in range(0,width,2):
        x,y = paired[:,k],paired[:,k+1]
        bad = row[met[row,x,y]]
        if not len(bad):
            continue
        for j in sorted((i for i in range(0,width,2) if i!=k),key=lambda i:abs(i-k)):
            for a,b in ((j+1,j),(j,j+1)):
                ok = ~met[bad,x[bad],paired[bad,a]] & ~met[bad,y[bad],paired[bad,b]]
                fix = bad[ok]
                paired[fix,k+1],paired[fix,a] = paired[fix,a],paired[fix,k+1]
                bad = bad[~ok]
                if not len(bad):
                    break
            if not len(bad):
                break
        if len(bad) and width>=4:
            raise ValueError("Unable to avoid rematches. Shorten the simulation horizon.")
    x,y = paired[:,::2],paired[:,1::2]
    preference = colors + (streak>=2)*last_color*4 + last_color*.25
    flip = preference[row[:,None],x] > preference[row[:,None],y]
    return np.where(flip,y,x),np.where(flip,x,y),bye


def rank(points, opponents, results, black_wins, progressive, rules, rng, voluntary):
    """Compute opponent-based tie-breaks from each trial's final scores."""
    runs,n = points.shape
    rows = np.arange(runs)[:,None]
    bh = np.zeros_like(points)
    cut = np.full_like(points,np.inf)
    requested = np.full_like(points,np.inf)
    sb = np.zeros_like(points)
    for r,opp in enumerate(opponents):
        played = opp>=0
        value = np.where(played,points[rows,opp],points)
        bh += value
        cut = np.minimum(cut,value)
        requested = np.minimum(requested,np.where(voluntary[r],value,np.inf))
        sb += value*results[r]
    metrics = dict(BHC1=bh-np.where(np.isfinite(requested),requested,cut),BH=bh,SB=sb,
                   PS=progressive,WIN=(results==1).sum(axis=0),BWG=black_wins)
    keys=[-points]
    for key in rules:
        if key=="DE":
            # Only compare direct scores when every member of a still-tied group met.
            ordered=np.lexsort(tuple(keys[::-1]),axis=1)
            boundary=np.zeros((runs,n-1),bool)
            for v in keys:
                boundary |= np.diff(v[rows,ordered],axis=1)!=0
            starts=np.maximum.accumulate(np.where(np.c_[np.ones(runs,bool),boundary],np.arange(n),0),axis=1)
            ends=np.minimum.accumulate(np.where(np.c_[boundary,np.ones(runs,bool)],np.arange(n),n)[:,::-1],axis=1)[:,::-1]
            required=np.zeros_like(points)
            required[rows,ordered]=ends-starts
            group_score=np.zeros_like(points)
            group_matches=np.zeros_like(points)
            for r,opp in enumerate(opponents):
                same=opp>=0
                for v in keys:
                    same &= v==v[rows,opp]
                group_score+=results[r]*same
                group_matches+=same
            incomplete=np.zeros_like(points)
            np.maximum.at(incomplete,(rows,starts),(group_matches!=required)[rows,ordered])
            use=np.zeros((runs,n),bool)
            use[rows,ordered]=incomplete[rows,starts]==0
            metrics["DE"]=np.where(use,group_score,0)
        if key in metrics:
            keys.append(-metrics[key])
    keys.append(rng.random(points.shape))
    ranking=np.lexsort(tuple(keys[::-1]),axis=1)
    return np.argsort(ranking,axis=1)+1
