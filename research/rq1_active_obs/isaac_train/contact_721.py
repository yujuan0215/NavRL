"""RQ1 7.21: relate |z - 1.2| excursions of check_721.py stress runs to earlier close approaches (host; cwd = runs_lock/)."""
import torch,sys
for n in ('planar_yaw_g4_h1','planar_yaw_g4_h10','planar_yaw_h1','planar_yaw_h10'):
    d=torch.load(f'chk721b_{n}/stress.pt',weights_only=False);R,L=d['rows'],d['live'];T,N,_=R.shape
    dist=R[...,12:14].amin(-1);dz=(R[...,2]-1.2).abs();w=R[...,9:12].norm(dim=-1)
    last=torch.full((T,N),1e6);tot=0; run=torch.full((T,N),9.)
    for t in range(T):
        st=R[t,:,14]==1
        prev=last[t-1]+1 if t else torch.full((N,),1e6)
        last[t]=torch.where(dist[t]<.35,0.,torch.where(st,1e6,prev))
        run[t]=torch.where(st|(t==0),dist[t],torch.minimum(run[t-1],dist[t]) if t else dist[t])
    far=L&(last>30)
    print('==',n,'far ticks',int(far.sum()))
    for th in (.1,.32):
        m=far&(dz>th); v=last[m]; 
        print(f' far & dz>{th}:',int(m.sum()),'never <0.35 before:',int((v>=1e5).sum()),'secs since last <0.35 (max):',round(float(v[v<1e5].max())/62,2) if (v<1e5).any() else None,'envs',m.any(0).nonzero().squeeze(-1).tolist()[:20])
    for lab,k in (('never<0.35',L&(run>=.35)),('never<0.40',L&(run>=.40))):
        print(' episodes so far',lab,'ticks',int(k.sum()),'max dz',round(float(dz[k].max()),3),'p99',round(float(dz[k].double().quantile(.99)),3),'max w',round(float(w[k].max()),1))
    m=far&(dz>.32)
    for i in m.any(0).nonzero().squeeze(-1).tolist():
        t=int(m[:,i].nonzero()[0]); a=t
        while a>0 and R[a,i,14]!=1:a-=1
        k=a+int((dz[a:t+1,i]>.1).nonzero()[0]); c=a+int((dist[a:k+1,i]<.35).nonzero()[-1]) if (dist[a:k+1,i]<.35).any() else None
        print('  env',i,'first dz>.1 at',round((k-a)/62,2),'s; last <0.35 before it',None if c is None else round((k-c)/62,2),'s earlier; dist min',round(float(dist[a:k+1,i].min()),2),'max w after',round(float(w[k:t+1,i].max()),1),'first far tick at',round((t-k)/62,2))
    # ang vel vs distance: does the drone tumble only once closer than contact range
    for lo,hi in ((.2,.27),(.27,.32),(.32,.37),(.37,.45),(.45,.6),(.6,9)):
        k=L&(run>=lo)&(run<hi)&(dist<=run+1e-6); 
        print('  running-min dist',lo,hi,'w p99',round(float(w[k].double().quantile(.99)),1),end=';')
    print()
    if n=='planar_yaw_h10':
        for i in (3,9,24):
            z=torch.where(L[:,i],R[:,i,2],0*R[:,i,2]);t=int((z>1.52).nonzero()[0]);a=t
            while R[a,i,14]!=1:a-=1
            print('   above env',i,'episode time',round((t-a)/62,2),'min dist last 1 s',round(float(dist[max(a,t-62):t+1,i].min()),2),'shelf',round(float(R[max(a,t-62):t+1,i,12].min()),2),'ang vel max',round(float(w[max(a,t-62):t+1,i].max()),1))
