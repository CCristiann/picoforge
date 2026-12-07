import os,struct,glob,hashlib,time
B=65536
d=os.path.expanduser('~/.picoforge/kv-cache')
def scan(p):
    t=time.time()
    with open(p,'rb',buffering=8<<20) as f:
        magic,cap,mtp,n,mid,last=struct.unpack('<8sIIQQQ',f.read(40)); f.seek(4*n,1)
        sh=f.read(64); m,ver,nb,mtp2,pad=struct.unpack('<8sIIII',sh[:24])
        lens=struct.unpack('<%dQ'%nb,f.read(8*nb))
        out=[]; hist=0
        for L in lens:
            hs=[]
            for at in range(0,L,B):
                fl=f.read(1)[0]
                if fl:
                    ln=min(B,L-at); hs.append(hashlib.blake2b(f.read(ln),digest_size=8).digest()); hist+=ln+1
                else: hs.append(None); hist+=1
            out.append(hs)
        rest=os.path.getsize(p)-f.tell()
    return n,lens,out,hist,rest,time.time()-t
E={}
for p in glob.glob(d+'/*.pfc'):
    n,lens,out,hist,rest,dt=scan(p); E[n]=(lens,out,hist,rest)
    print(n,"buffers",len(lens),"histories %.0f MiB"%(hist/2**20),"rest %.1f MiB"%(rest/2**20),"read %.1fs"%dt,flush=True)
def cmp(a,b):
    la,oa,_,_=E[a]; lb,ob,hb,rb=E[b]; same=diff=0
    for x,y in zip(oa,ob):
        for i,h in enumerate(y):
            if h is None: continue
            if x[i]==h: same+=1
            else: diff+=1
    print(f"{a} -> {b}: nonzero blocks {same+diff}, same as parent {same} ({100*same/(same+diff):.1f}%), delta file ~{(diff*B+rb)/2**20:.0f} MiB vs {(hb+rb)/2**20:.0f}")
for a,b in [(10480,13914),(13914,25728),(25728,41491),(13619,36431),(36431,43234),(43234,57813),(10480,13619)]: cmp(a,b)
lens=E[10480][0]
import collections
print("buffer sizes MiB:",collections.Counter(round(l/2**20,1) for l in lens).most_common(12))
