# One number, the exact answer known: p | q is N(q, 6). Does the adaptive weight of MeanFlow shrink the spread? (laptop, 1 min)
#   cd experiments; python exp11_meanflow_why/one_number.py mf|mfplain|mfU SEED
import sys,torch,math; sys.path.insert(0,'exp11_meanflow_why'); import toy11 as T
kind,seed=sys.argv[1],int(sys.argv[2]); torch.set_num_threads(1); torch.manual_seed(seed)
if 'plain' in kind: T.MF_C=1e6
v='mfU' if 'U' in kind else 'mf'
class C(torch.nn.Module):
    def __init__(s):
        super().__init__(); f=torch.nn; s.f=f.Sequential(f.Linear(20,192),f.SiLU(),f.Linear(192,192),f.SiLU(),f.Linear(192,192),f.SiLU(),f.Linear(192,1)); s.register_buffer('k',torch.arange(1,5)*1.5)
    def forward(s,z,c,r,t):
        e=[r[:,None],t[:,None]]+[g(q[:,None]*s.k) for q in(r,t) for g in(torch.sin,torch.cos)]; return s.f(torch.cat([z,c,*e],1))
def draw():
    p=24+80*torch.rand(512); q=p+6*torch.randn(512); return ((p-64)/23)[:,None],((q-64)/23)[:,None]
net,ema=C(),C(); scale=1e6 if 'plain' in kind else 1
loss=T.loss_of; T.loss_of=lambda *a: loss(*a)*scale
T.train(v,net,ema,draw,12000,1e-3)
q,_=T.cues('cpu',2000); c=((q-64)/23)[:,None]; o=[]
for st in(1,2):
    P=torch.stack([T.sample(v,ema,c,st,torch.randn(2000,1))[:,0]*23 for _ in range(20)]); o.append(f"{st}: {P.std(0).mean():.2f}")
print('RESULT',kind,seed,*o)
