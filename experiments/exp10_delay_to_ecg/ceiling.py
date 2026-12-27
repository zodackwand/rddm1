# mean beat of other people placed at (PPG upstroke - delay); delay errors taken from the real residuals of pred_val
import sys,warnings,glob,numpy as np,pandas as pd; warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
sys.path[:0]=["vitaldb"]; import sync_check as sc
FS=128
def one(p):
    row,bl=sc.check(p)
    if bl is None or any(f in str(row["flags"]) for f in("implausible","ambiguous","low_q","few","error")): return None
    d=sc.load(p);(e,fs,a),(g,_,b)=d["ecg_ii"],d["pleth"];k=int(round((a-b)*fs))
    e,g=(e,g[k:]) if k>0 else (e[-k:] if k<0 else e,g); n=min(len(e),len(g)); e,_=sc.fill(e[:n]);g,_=sc.fill(g[:n])
    ef=sc.bp(e,fs,.5,40); r=sc.r_peaks(ef,fs); e1=sc.to_fs(ef,fs); up=sc.ppg_upstrokes(sc.to_fs(sc.bp(g,fs,.5,8),fs),FS)
    rm,dl=sc.match(r,up,row["lag0_ms"]/1000,sc.MATCH_TOL); rng=np.random.default_rng(row["caseid"]); W=[]
    v=bl[bl.valid]
    for i in rng.permutation(len(v))[:12]:
        t0=v.iloc[i].t_min*60-30; m=(rm>=t0)&(rm<t0+60)
        if m.sum()<20: continue
        D=np.median(dl[m]); s=t0+rng.uniform(0,56); j=int(s*FS); w=e1[j:j+512]
        if len(w)<512 or w.std()<1e-9: continue
        W.append(((w-w.mean())/w.std(), r[(r>=s)&(r<s+4)]-s, up[(up-D>=s-.6)&(up-D<s+4.6)]-D-s))
    B=[]
    for x in rm[::20]:
        q=int(round((x-.25)*FS)); 
        if q>0 and q+90<len(e1): z=e1[q:q+90]; B.append(z/ (e1[max(q-256,0):q+256].std()+1e-9))
    return row["caseid"],W,np.median(B,0)
if __name__=="__main__":
    with ProcessPoolExecutor(6) as ex: R=[x for x in ex.map(one,sorted(glob.glob("vitaldb/.smoke/[0-9]*.npz"))) if x]
    p=pd.read_csv("../../../local_results/exp09/pred_val.csv"); pm=p.groupby("caseid").delay_ms.transform("median")
    err={"mean delay":p["median"]-p.delay_ms,"predicted (net)":p.net-p.delay_ms,"personal median":pm-p.delay_ms,"true minute delay":0*p.net}
    rng=np.random.default_rng(0); t=np.arange(512)/FS; out=[]
    for c,W,_ in R:
        T=np.mean([b for k,_,b in R if k!=c],0)
        for w,r,h in W:
            ix=rng.integers(len(p),size=20)
            for name,E in err.items():
                for x in E.to_numpy()[ix]/1000:
                    q=h-x; y=np.zeros(512)
                    for a in q: y+=np.interp(t,a-.25+np.arange(90)/FS,T,left=0,right=0)
                    qq=q[(q>=0)&(q<4)]; f={}
                    for tol in(.025,.05):
                        hit=sum(np.min(np.abs(r-a))<=tol for a in qq) if len(r) else 0; f[tol]=2*hit/max(len(r)+len(qq),1)
                    out.append((c,name,np.corrcoef(y,w)[0,1] if y.std()>0 else 0,f[.05],f[.025]))
    o=pd.DataFrame(out,columns=["case","delay","r","f1_50","f1_25"]); print(len(R),"people",sum(len(x[1]) for x in R),"windows")
    print(o.groupby(["delay","case"]).mean().groupby("delay").mean().round(3))
    d=o.groupby(["case","delay"]).mean().unstack(); 
    for m in("r","f1_50","f1_25"): print(m,"predicted - mean, SD over people",(d[m]["predicted (net)"]-d[m]["mean delay"]).agg(["mean","std"]).round(3).tolist())
