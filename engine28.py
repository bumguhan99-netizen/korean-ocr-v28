"""v28 한국어 페이지 읽기 엔진. 검출 1회 → 글줄 중심선 → 원본에서 펼치기 → 인식 → 가짜 글자 제거 → 읽기 순서.
사용: python engine28.py 사진또는폴더 --out 결과.jsonl [--device cuda]"""
from pathlib import Path
import argparse,collections,json,math,re,time,unicodedata
import numpy as np,cv2,onnxruntime as ort
cv2.setNumThreads(1)
ROOT=Path(__file__).resolve().parent
SR=.32            # 학습 때 쓴 핵심 영역 축소량: D = SR*L*h/(L+h)
MEAN=np.array([.485,.456,.406],'f');STD=np.array([.229,.224,.225],'f')

def sess(file,device,threads=4):
    o=ort.SessionOptions();o.log_severity_level=3;o.intra_op_num_threads=threads;o.inter_op_num_threads=1
    o.add_session_config_entry('session.intra_op.allow_spinning','0')
    p=['CPUExecutionProvider']
    if device=='cuda':p.insert(0,('CUDAExecutionProvider',{'use_tf32':0,'cudnn_conv_algo_search':'HEURISTIC','gpu_mem_limit':3400000000}))
    s=ort.InferenceSession(str(file),o,providers=p)
    if device=='cuda' and 'CUDAExecutionProvider' not in s.get_providers():raise RuntimeError('CUDA provider unavailable')
    return s
def read_bgr(file):
    x=cv2.imdecode(np.frombuffer(Path(file).read_bytes(),np.uint8),1)
    if x is None:raise ValueError('Cannot decode '+str(file))
    return x
def annotated(im):
    """화면 갈무리에 덧그린 순수 빨강·초록 표시를 지운다(선택)."""
    b,g,r=cv2.split(im.astype('int16'));m=((g>174)&(g-r>115)&(g-b>105))|((r>182)&(r-b>105)&(r-g>115))
    if not m.any() or m.mean()>.08:return im.copy()
    return cv2.inpaint(im,np.uint8(m),2,cv2.INPAINT_TELEA)

# ---------- 검출 ----------
def heatmap(s,img,side):
    h,w=img.shape[:2];sw,sh=[max(32,round(side*k/max(h,w)/32)*32) for k in (w,h)]
    x=cv2.resize(img,(sw,sh),interpolation=cv2.INTER_AREA if sw<w else cv2.INTER_LINEAR)
    x=((x.astype('f')/255.-MEAN)/STD).transpose(2,0,1)[None]
    return s.run(None,{s.get_inputs()[0].name:np.ascontiguousarray(x)})[0][0,0]
def smooth(v,s):return cv2.GaussianBlur(np.asarray(v,'f').reshape(1,-1),(0,1),max(.35,float(s)),borderType=cv2.BORDER_REPLICATE).ravel().astype('float64')
def ribbon(path,h):
    t=np.gradient(path,axis=0);t/=np.maximum(.01,np.linalg.norm(t,axis=1)[:,None]);n=np.column_stack([-t[:,1],t[:,0]])*h*.5
    return np.vstack([path-n,(path+n)[::-1]]).astype('f')
def arclen(p):return np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
def mk(path,h,conf,src='det'):
    path=np.asarray(path,'f');d=arclen(path);L=float(d[-1]);v=path[-1]-path[0];c=float(np.linalg.norm(v));poly=ribbon(path,h)
    u=v/max(c,.01);dev=(path-path[0])@np.array([-u[1],u[0]]);bend=float(np.ptp(dev)/h)
    return dict(path=path,h=float(h),conf=float(conf),length=L,angle=math.atan2(float(v[1]),float(v[0])),bend=bend,poly=poly,bbox=(*poly.min(0),*poly.max(0)),source=src)
def trace(xs,ys,conf,scale):
    """핵심 영역 화소(망 좌표) → 중심선과 글자 띠 높이(원본 좌표)."""
    P=np.column_stack([xs,ys]).astype('float64');m=P.mean(0);Q=P-m;ax=np.linalg.eigh(Q.T@Q)[1][:,1]
    if ax[0]<0:ax=-ax
    if abs(ax[0])<.09 and ax[1]<0:ax=-ax
    nr=np.array([-ax[1],ax[0]]);x,y=Q@ax,Q@nr;lo,hi=x.min()-.5,x.max()+.5;W=hi-lo
    t0=len(P)/W
    if W<3 or t0<1.2:return None
    n=int(min(260,max(8,W/2)));k=np.clip(((x-lo)/W*n).astype(int),0,n-1);s=max(1.,min(W*.12,t0*1.35)*n/W)
    c=smooth(np.bincount(k,minlength=n),s)+1e-6;xx=lo+(np.arange(n)+.5)*W/n
    X=smooth(np.bincount(k,weights=x,minlength=n),s)/c;Y=smooth(np.bincount(k,weights=y,minlength=n),s)/c
    vr=np.maximum(.05,smooth(np.bincount(k,weights=x*x,minlength=n),s)/c-X*X);a=np.clip((smooth(np.bincount(k,weights=x*y,minlength=n),s)/c-X*Y)/(vr+.3),-1.8,1.8)
    yy=Y+a*(xx-X);sl=np.gradient(yy,xx);arc=float(np.sum(np.sqrt(1+sl**2))*W/n);t=len(P)/arc
    res=np.abs(y-np.interp(x,xx,yy))/np.sqrt(1+np.interp(x,xx,sl)**2)
    if W>4*t and np.quantile(res,.97)>1.25*t:return 'split'
    if arc<t:return None
    # t = h-2D, arc = L-2D, D = SR*L*h/(L+h) 를 푼다
    D=.5*t
    for _ in range(25):
        L,h=arc+2*D,t+2*D;D=.5*D+.5*SR*L*h/(L+h)
    h=t+2*D
    if W<2.2*t:  # 짧은 줄은 직선으로
        co=np.polyfit(xx,yy,1);yy=np.polyval(co,xx);sl=np.full(n,co[0])
    e=max(1,int(round(1.2*t/W*n)));s0,s1=float(np.median(sl[:e])),float(np.median(sl[-e:]));m0=max(12,min(120,int(arc/h*4)))
    ex0,ex1=D/math.sqrt(1+s0*s0),D/math.sqrt(1+s1*s1);g=np.linspace(lo-ex0,hi+ex1,m0)
    v=np.interp(g,xx,yy)+np.minimum(0,g-xx[0])*s0+np.maximum(0,g-xx[-1])*s1
    p=(m+g[:,None]*ax+v[:,None]*nr+.5)*scale-.5
    return mk(p,h*float(np.mean(scale)),conf)
def components(H,shape,th=.30,box=.50):
    scale=np.array([shape[1]/H.shape[1],shape[0]/H.shape[0]]);out=[]
    def walk(sub,x0,y0,th,depth):
        n,lab,st,_=cv2.connectedComponentsWithStats(np.uint8(sub>th),connectivity=8)
        for i in 1+np.argsort(-st[1:,4])[:1500]:
            x,y,w,h,a=st[i]
            if a<8:break
            r,c=np.nonzero(lab[y:y+h,x:x+w]==i);cf=float(sub[y:y+h,x:x+w][r,c].mean())
            if cf<box:continue
            q=trace(c+x+x0,r+y+y0,cf,scale)
            if isinstance(q,str):
                if depth<3:walk(np.where(lab[y:y+h,x:x+w]==i,sub[y:y+h,x:x+w],0),x0+x,y0+y,th+.17,depth+1)
            elif q is not None and q['h']>=5:out.append(q)
    walk(H,0,0,th,0);return out
def inside(a,b):
    """a의 중심선 가운데 b의 띠 안에 든 비율."""
    x,y,u,v=a['bbox'];X,Y,U,V=b['bbox']
    if x>=U or u<=X or y>=V or v<=Y:return 0.
    p=a['path'][::max(1,len(a['path'])//13)];return sum(cv2.pointPolygonTest(b['poly'],(float(i),float(j)),False)>=0 for i,j in p)/len(p)
def unit(v):return v/max(.01,float(np.linalg.norm(v)))
def joinable(a,b,gap=.62):
    """a의 끝과 b의 시작이 같은 글줄로 이어지면 간격을, 아니면 None."""
    if max(a['h'],b['h'])>1.45*min(a['h'],b['h']):return None
    h=.5*(a['h']+b['h']);p,q=a['path'],b['path'];d=q[0]-p[-1]
    if abs(d[0])>1.3*h or abs(d[1])>1.3*h:return None
    k=max(1,min(len(p)-1,int(len(p)*min(1.,1.5*h/a['length']))));u=unit(p[-1]-p[-1-k])
    k=max(1,min(len(q)-1,int(len(q)*min(1.,1.5*h/b['length']))));w=unit(q[k]-q[0])
    g=float(d@u);o=abs(float(d@np.array([-u[1],u[0]])))
    return g if float(u@w)>=.92 and -.5*h<g<gap*h and o<=.3*h else None
def join(a,b):
    p=np.vstack([a['path'],b['path']]).astype('float64');p=p[np.r_[True,np.diff(arclen(p))>.05]];d=arclen(p);t=np.linspace(0,d[-1],max(14,min(160,int(d[-1]/a['h']*4))))
    z=np.column_stack([smooth(np.interp(t,d,p[:,c]),1.6) for c in (0,1)]);z[0],z[-1]=p[0],p[-1];w=a['length']+b['length'];f=lambda k:(a[k]*a['length']+b[k]*b['length'])/w
    return mk(z,f('h'),f('conf'),'link')
def link(L,gap=.62):
    """흐림 때문에 끊긴 같은 줄 조각을 잇는다. 끝점 간격·방향·높이가 모두 맞을 때만."""
    L=sorted(L,key=lambda a:-a['length']);i=0
    while i<len(L):
        c=[(g,j) for j,b in enumerate(L) if j!=i for g in [joinable(L[i],b,gap)] if g is not None]
        if c:
            j=min(c)[1];n=join(L[i],L[j]);L=[x for k,x in enumerate(L) if k not in (i,j)];L.append(n);i=0
        else:i+=1
    return L

def chains(A,ar=2.75,limit=24):
    """지도의 ‘티 그 리 스 강’처럼 자간이 벌어져 끊긴 조각을 매끄러운 호로 이은 후보. 채택은 인식기가 확인한 뒤에만 한다."""
    S=[a for a in A if a['length']<ar*a['h'] and a['h']>=8];n=len(S);out=[];seen=set()
    if n<3 or n>400:return []
    F=np.zeros((n,2));B=np.zeros((n,2));H=np.array([a['h'] for a in S])
    for k,a in enumerate(S):  # 첫 글자와 마지막 글자의 가운데. 한 글자 조각은 두 점이 같다
        p=a['path'].astype('float64');v=p[-1]-p[0]
        if v[0]<-.35*abs(v[1]) or (abs(v[0])<=.35*abs(v[1]) and v[1]<0):p=p[::-1]
        if a['length']<2.75*a['h']:F[k]=B[k]=p[len(p)//2]
        else:d=arclen(p);F[k],B[k]=[[np.interp(z,d,p[:,c]) for c in (0,1)] for z in (.5*a['h'],d[-1]-.5*a['h'])]
    G=F[None]-B[:,None];D=np.linalg.norm(G,axis=2);W=.5*(H[:,None]+H[None]);ok=(np.maximum(H[:,None],H[None])<1.9*np.minimum(H[:,None],H[None]))&(D>.7*W)&(D<3.2*W);np.fill_diagonal(ok,False)
    def step(c):
        j=c[-1];v=B[j]-F[j] if np.any(B[j]!=F[j]) else F[j]-B[c[-2]];b=None
        for k in np.flatnonzero(ok[j]):
            if k in c:continue
            w=G[j,k];cs=float(v@w)/(np.linalg.norm(v)*D[j,k])
            if cs<.80 or (np.any(B[k]!=F[k]) and float(w@(B[k]-F[k]))<.75*D[j,k]*np.linalg.norm(B[k]-F[k])):continue
            z=D[j,k]/W[j,k]+3*(1-cs)
            if b is None or z<b[0]:b=(z,int(k))
        return None if b is None else b[1]
    for i in range(n):
        for j in np.flatnonzero(ok[i]):
            v=G[i,j]
            if v[0]<-.35*abs(v[1]) or (abs(v[0])<=.35*abs(v[1]) and v[1]<0):continue
            if np.any(B[i]!=F[i]) and float(v@(B[i]-F[i]))<.75*D[i,j]*np.linalg.norm(B[i]-F[i]):continue
            c=[i,int(j)]
            while len(c)<12:
                k=step(c)
                if k is None:break
                c.append(k)
            key=frozenset(c)
            if len(c)<3 or key in seen:continue
            seen.add(key);out.append(c)
    out=[c for c in out if not any(len(d)>len(c) and set(c)<set(d) for d in out)];out.sort(key=lambda c:-len(c));R=[]
    out=[(k,s) for k,c in enumerate(out[:limit]) for s in ([c,c[1:],c[:-1]] if len(c)>3 else [c])]  # 끝에 잘못 붙은 조각을 뺀 경우도 본다
    for k,c in out:
        q=np.vstack([[F[k]] if np.all(F[k]==B[k]) else [F[k],(F[k]+B[k])/2,B[k]] for k in c]);h=float(np.average(H[c],weights=[S[k]['length'] for k in c]));q=np.vstack([q[0]+unit(q[0]-q[1])*.62*h,q,q[-1]+unit(q[-1]-q[-2])*.62*h]);d=arclen(q)
        g=np.linspace(0,d[-1],max(16,int(d[-1]/h*5)));z=np.column_stack([smooth(np.interp(g,d,q[:,k]),2.) for k in (0,1)]);z[0],z[-1]=q[0],q[-1];m=mk(z,h*1.05,float(np.mean([S[k]['conf'] for k in c])),'chain');m['parts']=[S[z] for z in c];m['root']=(ar,k);R.append(m)
    return R

# ---------- 펼치기·인식 ----------
def crop(img,a,hs=1.,normal=1.,pad=0.):
    p=a['path'].astype('float64');h=a['h'];v=unit(p[-1]-p[0]);d=arclen(p);w=max(16,min(2400,round((d[-1]+2*h*pad)*48/(h*hs))));g=np.linspace(-pad*h,d[-1]+pad*h,w)
    m=np.column_stack([np.interp(g,d,q) for q in p.T])
    for row,j,z in ((g<0,0,0.),(g>d[-1],-1,d[-1])):
        if row.any():m[row]+=(g[row,None]-z)*v
    u=np.gradient(m,axis=0);u/=np.maximum(np.linalg.norm(u,axis=1)[:,None],1e-4);q=u*normal+v[None]*(1-normal);n=np.column_stack([-q[:,1],q[:,0]]);y=(np.arange(48)+.5-24)*h*hs/48
    xy=m[None]+y[:,None,None]*n[None];sc=h*hs/48;src=img
    if sc>1.6:  # 큰 글자는 먼저 줄여 계단 현상을 막는다
        x0,y0=np.clip(np.floor(m.min(0)-h),0,None).astype(int);x1,y1=np.minimum(img.shape[1::-1],np.ceil(m.max(0)+h).astype(int)+1)
        if x1>x0 and y1>y0:
            src=cv2.resize(img[y0:y1,x0:x1],(max(1,round((x1-x0)/sc)),max(1,round((y1-y0)/sc))),interpolation=cv2.INTER_AREA);xy=(xy-[x0,y0]+.5)*[src.shape[1]/(x1-x0),src.shape[0]/(y1-y0)]-.5
    return cv2.remap(src,xy.astype('f'),None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
_SG=np.linspace(-.7,.7,15)
def slant(im):
    """편 줄에서 글자가 옆으로 쏠린 정도를 위치별로 잰다. 세로 획이 가장 또렷하게 모이는 쏠림을 구간마다 찾고 완만한 곡선으로 맞춘다.
    돌려주는 값은 열마다의 쏠림(양수면 오른쪽으로 누운 글자)이다."""
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype('f');bg=cv2.blur(cv2.morphologyEx(cv2.GaussianBlur(g,(0,0),1),cv2.MORPH_CLOSE if np.median(g)>110 else cv2.MORPH_OPEN,np.ones((25,25),np.uint8)),(31,31))
    k=np.abs(bg-g);k=np.clip(k/max(12.,float(np.percentile(k,97))),0,1);k[:5]=0;k[-5:]=0;h,w=k.shape;S=[]
    for s in _SG:
        q=cv2.warpAffine(k,np.float32([[1,-s,s*h/2],[0,1,0]]),(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP).sum(0);S.append(np.diff(q,prepend=q[0])**2)
    S=np.array(S);n=int(np.clip(round(w/190),1,8));X=(np.arange(n)+.5)/n;y=np.zeros(n);c=np.zeros(n)
    for i,x in enumerate(X):
        v=S[:,max(0,int((x-.75/n)*w)):int((x+.75/n)*w)+1].sum(1);v=v/max(float(v.mean()),1e-6);m=int(v.argmax());y[i]=_SG[m];c[i]=max(0.,float(v[m])-1)+1e-3
        if 0<m<len(_SG)-1:y[i]+=(v[m-1]-v[m+1])/min(-1e-9,2*(v[m-1]+v[m+1]-2*v[m]))*(_SG[1]-_SG[0])
    if n<3:return np.full(w,float((y*c).sum()/c.sum()),'f')
    B=lambda x:np.column_stack([np.ones_like(x),2*x-1]+([(2*x-1)**2-1/3] if n>=5 else []));A=B(X);R=np.diag([.0,.08,.12][:A.shape[1]]);q=c
    for _ in range(4):b=np.linalg.lstsq(np.vstack([A*np.sqrt(q)[:,None],R]),np.r_[y*np.sqrt(q),np.zeros(len(R))],rcond=None)[0];q=c/(.10+np.abs(y-A@b))
    return np.clip(B((np.arange(w)+.5)/w)@b,-.75,.75).astype('f')
def skew(im,s,z=1.):
    """쏠린 글자를 열마다 세우고(s), 납작하게 늘어난 글자는 가로를 z배로 줄인다."""
    h,w=im.shape[:2];s=np.broadcast_to(np.asarray(s,'f'),(w,));p=int(np.abs(s).max()*h/2)+4;x=np.arange(-p,w+p,dtype='f');y=np.arange(h,dtype='f')[:,None]
    o=cv2.remap(im,x[None]-np.interp(x,np.arange(w),s).astype('f')[None]*(y-h/2),np.repeat(y,len(x),1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return o if z==1 else cv2.resize(o,(max(16,round(o.shape[1]*z)),h),interpolation=cv2.INTER_AREA)
def stretch(im,l,r,span=4.):
    """책등이나 종이 끝에서 눌린 글자를 가로로 늘린다. l,r은 양 끝의 배율이며 글자 높이의 span/2배쯤에서 풀린다."""
    h,w=im.shape[:2];x=np.arange(w);q=span*h/2;c=np.cumsum(1+(l-1)*np.exp(-x/q)+(r-1)*np.exp(-(w-1-x)/q));n=int(c[-1]);g=np.interp(np.arange(n),c-c[0],x).astype('f')
    return cv2.remap(im,np.repeat(g[None],h,0),np.repeat(np.arange(h,dtype='f')[:,None],n,1),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
def rot(im,k):return np.ascontiguousarray(np.rot90(im,k))
def directions(s,ims):
    """조각마다 네 방향 점수(0,90,180,270도)."""
    B=[];W=[]
    for im in ims:
        g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);h,w=g.shape;c=min(w,max(10,round(h*1.9)));xs=np.linspace(0,w-c,min(5,math.ceil(w/c))).round().astype(int)
        x=np.stack([cv2.resize(g[:,i:i+c],(32,32),interpolation=cv2.INTER_AREA) for i in xs]).astype('f');x-=x.mean((1,2),keepdims=True);sd=x.std((1,2),keepdims=True);x=np.clip(x/np.maximum(sd,8.),-3.,3.)
        B.append(np.stack([np.rot90(x,k,axes=(-2,-1)) for k in range(4)]).reshape(-1,1,32,32));W.append(sd.ravel())
    if not B:return []
    D=np.ascontiguousarray(np.concatenate(B));R=np.concatenate([s.run(None,{'patches':x})[0] for x in np.array_split(D,max(1,math.ceil(len(D)/320)))]);out=[];i=0
    for sd in W:
        raw=R[i:i+len(sd)*4].reshape(4,-1,4);i+=4*len(sd);z=np.average(np.mean([np.roll(p,-k,axis=1) for k,p in enumerate(raw)],axis=0),weights=np.clip(sd,1.,40.),axis=0);z=np.exp(z-z.max());out.append(z/z.sum())
    return out
def read_rows(s,chars,ims):
    ans=[None]*len(ims);bk=collections.defaultdict(list);name=s.get_inputs()[0].name
    for i,im in enumerate(ims):
        h,w=im.shape[:2];rw=min(2048,math.ceil(48*w/h));rh=min(48,max(1,round(2048*h/w)));bk[((max(320,rw)+31)//32)*32].append((i,cv2.resize(im,(rw,rh)) if (rh,rw)!=(h,w) else im))
    for size,it in bk.items():
        bs=min(24,10000//size)
        for j in range(0,len(it),bs):
            part=it[j:j+bs];x=np.zeros((len(part),3,48,size),'f')
            for u,(_,im) in enumerate(part):h,w=im.shape[:2];q=(48-h)//2;x[u,:,q:q+h,:w]=im.transpose(2,0,1).astype('f')/127.5-1.
            I,P=s.run(None,{name:x})
            for (ix,im),p,r in zip(part,I,P):
                T=[];C=[];prev=-1
                for a,b in zip(p[:im.shape[1]//8],r[:im.shape[1]//8]):
                    a=int(a)
                    if a>0:
                        if a!=prev:T.append(chars[a-1]);C.append(float(b))
                        else:C[-1]=max(C[-1],float(b))
                    prev=a
                t=unicodedata.normalize('NFC',''.join(T)).strip();ans[ix]=(t,float(np.mean(C)) if C else 0.,float(np.mean(np.log(np.maximum(C,1e-4)))) if C else -10.)
    return ans
def bare(t):return ''.join(t.split())
_JOSA='(?:을|를|은|는|와|과|의|에|에서|에게|로|으로|라는|이라는|라고|이라고|라며|이라며|란|이란|처럼|까지|부터|보다)'
_GAP=[re.compile('(?<=[가-힣A-Za-z0-9)%][’”]) (?='+_JOSA+'(?:[ .,]|$))'),re.compile('(?<=(?<=[가-힣A-Za-z0-9)])·) (?=[가-힣A-Za-z0-9(])'),re.compile('(?<=[가-힣A-Za-z0-9)]) (?=·[가-힣A-Za-z0-9(])')]
def tidy(t):
    """글자는 바꾸지 않고 빈칸만 지운다: 닫는 따옴표와 조사 사이(‘평화’ 를), 한쪽만 벌어진 가운뎃점(경제· 사회), 한글과 한글 사이의 가운뎃점(경제 · 사회)."""
    for p in _GAP:t=p.sub('',t)
    return re.sub('(?<=[가-힣]) · (?=[가-힣])','·',t)
def energy(im):
    """눕힌 세로 글에서 읽는 방향을 따라 획이 끊기는 정도. 낮을수록 글자 사이일 가능성이 높다."""
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);e=smooth(np.abs(cv2.Sobel(g,cv2.CV_32F,0,1)).mean(0),1.35);return e/max(1.,float(np.percentile(e,80)))
def cutn(e,h,n):
    """칸 n개로 나누는 자리와 점수(낮을수록 좋음)."""
    w=len(e);L=w/n;c=[0]
    for i in range(1,n):
        xs=np.arange(round((i-.32)*L),round((i+.32)*L))
        if len(xs)==0:return None
        c.append(int(xs[np.argmin(e[xs]+((xs-i*L)/L)**2*2.1)]))
    c.append(w);dl=np.diff(c)/L
    if dl.max()>1.55 or dl.min()<.47:return None
    return float(e[c[1:-1]].mean()+dl.std()*1.8+abs(math.log(L/h))*.44),c
def tiles(im,c,turn):
    """나눈 칸을 바로 세워 48x48로 가로로 붙인다."""
    q=[rot(im[:,l:r],-turn) for l,r in zip(c,c[1:])];return np.concatenate([cv2.resize(x,(48,48)) for x in (q[::-1] if turn==3 else q)],axis=1)
def stacked(im,turn,top=4):
    """세로로 쌓은 글자(간판)를 글자마다 돌려 가로로 다시 붙인 후보들."""
    h,w=im.shape[:2];e=energy(im);T=[q for n in range(max(2,round(w/h*.69)),min(23,round(w/h*2.28)+1)) if .4<w/n/h<1.65 for q in [cutn(e,h,n)] if q]
    for _,c in sorted(T)[:top]:yield tiles(im,c,turn)

def cutnet(ses,I):
    """눕힌 띠들(높이 48)을 작은 신경망에 넣어 4px마다 [글자 사이 경계, 글자 있음] 점수를 받는다."""
    out=[None]*len(I);O=sorted(range(len(I)),key=lambda i:I[i].shape[1])
    for s in range(0,len(O),16):
        J=O[s:s+16];w=-(-max(I[i].shape[1] for i in J)//32)*32;X=np.zeros((len(J),3,48,w),'f')
        for k,i in enumerate(J):X[k,:,:,:I[i].shape[1]]=I[i].transpose(2,0,1)/127.5-1
        for i,y in zip(J,ses.run(None,{ses.get_inputs()[0].name:X})[0]):out[i]=y[:,:-(-I[i].shape[1]//4)]
    return out
def cells(y,w,top=4):
    """경계 점수의 봉우리로 칸을 나눈 후보들 [(가장 그럴듯한 나눔과의 점수 차, 칸 목록)]. 애매한 봉우리는 넣은 것과 뺀 것을 모두 낸다."""
    b,t=y;k=np.flatnonzero(t>0)
    if len(k)<3:return []
    lo,hi=max(0,int(k[0])*4-3),min(w,int(k[-1])*4+7);P=[i for i in range(1,len(b)-1) if b[i]>-3.2 and b[i]>=b[i-1] and b[i]>b[i+1] and lo+9<i*4+1.5<hi-9];Q=[]
    for i in sorted(P,key=lambda i:-b[i]):
        if all(abs(i-j)>=4 for j in Q):Q.append(i)
    if not Q:return []
    base=frozenset(i for i in Q if b[i]>0);U=sorted(Q,key=lambda i:abs(b[i]))[:4];S={}
    for m in range(1<<len(U)):
        z=[U[j] for j in range(len(U)) if m>>j&1];c=base.symmetric_difference(z)
        if c:S[c]=float(sum(abs(b[i]) for i in z))
    out=[]
    for c,d in sorted(S.items(),key=lambda x:x[1]):
        x=[lo]+[i*4+2 for i in sorted(c)]+[hi];L=[[p,q] for p,q in zip(x,x[1:])];md=float(np.median([q-p for p,q in L]))
        if d>4.5 or not 14<md<110 or len(L)>24:continue
        for r in L:  # 단어 사이처럼 넓게 빈 칸은 글자 둘레만 남긴다
            u=np.flatnonzero(t[r[0]//4:-(-r[1]//4)]>0)
            if r[1]-r[0]>1.3*md and len(u):
                p,q=r[0]//4*4+int(u[0])*4-4,r[0]//4*4+int(u[-1])*4+8;e=max(0.,.85*md-(q-p))/2;r[0],r[1]=int(max(r[0],p-e)),int(min(r[1],q+e))
        out.append((d,L))
        if len(out)>=top:break
    return out
def words(y,L):
    """칸 사이 간격이 눈에 띄게 넓은 자리(그 앞 칸의 번호). 세로 글의 띄어쓰기로 쓴다."""
    h=[]
    for p,q in L:
        u=np.flatnonzero(y[1][p//4:-(-q//4)]>0);h.append((p//4+int(u[0]),p//4+int(u[-1])) if len(u) else (p//4,q//4))
    g=np.array([max(0,b[0]-a[1]-1)*4. for a,b in zip(h,h[1:])]);c=float(np.median([(b-a+1)*4. for a,b in h]));m=float(np.median(g)) if len(g)>2 else 0.;return [i for i,v in enumerate(g) if v>.3*c and v>1.5*m+2]
def tiles2(im,L,turn):
    """칸 목록([왼, 오])을 바로 세워 48x48로 가로로 붙인다. turn==3이면 im은 이미 180도 돌린 것이다."""
    return np.concatenate([cv2.resize(rot(im[:,p:q],-1),(48,48)) for p,q in L if q-p>3],axis=1)

def straight(a):
    """중심선을 가장 잘 맞는 직선으로 바꾼 글줄."""
    p=a['path'].astype('float64');m=p.mean(0);u=np.linalg.svd(p-m,full_matrices=False)[2][0];u=u if u@(p[-1]-p[0])>=0 else -u;t=(p-m)@u;return dict(a,path=(m+np.linspace(t.min(),t.max(),len(p))[:,None]*u).astype('f'))
def plumb(a):
    """거의 세로로 선 짧은 글줄의 중심선을 사진의 세로축에 맞춘다. 글자가 몇 개뿐인 덩어리는 중심선이 대각선으로 잡히기 쉽다."""
    p=a['path'].astype('float64');u=p[-1]-p[0];s=1. if u[1]>=0 else -1.;y=np.linspace(p[:,1].min(),p[:,1].max(),len(p))[::int(s)];return dict(a,path=np.column_stack([np.full(len(p),p[:,0].mean()),y]).astype('f'))
def facing(A):
    """페이지의 글이 향한 방향(0~3, 시계 방향 90도 단위), 그 비중, 근거가 된 긴 줄 수."""
    v=np.zeros(4);n=0
    for a in A:
        if a['style'].startswith('stack') or a['length']<2*a['h']:continue
        v[quarter(a)]+=a['length']*a['prob'];n+=a['length']>=4*a['h'] and a['prob']>.8
    k=int(np.argmax(v));return k,float(v[k]/max(1e-6,v.sum())),n
def quarter(a):return int(round((math.degrees(a['angle'])-90*a['turn'])/90))%4
def upright(A):
    """옆이나 거꾸로 찍은 페이지도 바로 세운 기준으로 순서를 정하도록 줄마다 읽는 방향으로 세운 중심선(view)을 붙인다. 원본 좌표는 그대로 둔다."""
    if not A:return A
    k,w,_=facing(A);k=k if w>.6 else 0;c,s=[(1,0),(0,1),(-1,0),(0,-1)][k];M=np.array([[c,-s],[s,c]],float)
    for a in A:a['view']=a['path']@M
    return A
def level(A):
    """페이지 기울기(길이로 가중한 줄 방향의 중앙값)를 뺀 중심선들. 세로줄이 주를 이루면 None."""
    V=[q.get('view',q['path']) for q in A];d=[p[-1]-p[0] for p in V];a=np.array([(math.atan2(y,x)+math.pi/2)%math.pi-math.pi/2 for x,y in d]);w=np.array([q['length'] for q in A]);i=np.argsort(a);t=float(a[i][np.searchsorted(np.cumsum(w[i]),w.sum()/2)])
    if abs(t)>1.:return None
    c,s=math.cos(t),math.sin(t);return [p@np.array([[c,-s],[s,c]]) for p in V]
def columns(A):
    """단 사이의 빈 골을 찾아 [(가로지르는 줄, [왼쪽, 오른쪽] 또는 [전체])…]로 나눈다. 단이 없으면 None.
    표와 구별하려고 양쪽 모두 긴 줄이 네 줄 이상이고 그 줄이 단 폭을 대부분 채울 때만 나눈다."""
    w=np.array([a['length'] for a in A]);hh=np.array([a['h'] for a in A]);P=level(A)
    if P is None:return None
    x0=np.array([p[:,0].min() for p in P]);x1=np.array([p[:,0].max() for p in P]);y=np.array([p[:,1].mean() for p in P])
    lo,hi=x0.min(),x1.max();best=None;mid=(y.min()+y.max())/2;long=w>=7*hh
    if long.sum()<8:return None
    def above(k,l):
        """줄 k가 가로지르는 줄 l보다 위에 있는가."""
        q=P[l] if P[l][0,0]<=P[l][-1,0] else P[l][::-1];return y[k]<np.interp((x0[k]+x1[k])/2,q[:,0],q[:,1])
    for sl in np.linspace(-.16,.16,17):
        d=sl*(y-mid);u,v=x0-d,x1-d
        for g in np.linspace(lo+.15*(hi-lo),hi-.15*(hi-lo),57):
            L,R=v<=g+.15*hh,u>=g-.15*hh;X=~(L|R)
            nl,nr=int((L&long).sum()),int((R&long).sum())
            if nl<4 or nr<4 or X.sum()>.4*len(A):continue
            m=min((g-v[L&long]).min(),(u[R&long]-g).min());z=min(nl,nr)-2.*float(X.sum())+min(1.,m/float(np.median(hh)))
            if best is None or z>best[0]:best=(z,L,R,X,u,v)
    if best is None:return None
    _,L,R,X,u,v=best;xs=sorted(np.flatnonzero(X),key=lambda k:y[k]);B=[[] for _ in range(len(xs)+1)]
    for k in np.flatnonzero(~X):B[sum(not above(k,l) for l in xs)].append(k)
    out=[];cut=False
    for n,b in enumerate(B):
        l,r=[[k for k in b if S[k]] for S in (L,R)];ok=True
        for q in (l,r):
            f=[k for k in q if long[k]]
            if len(f)<4 or len(f)<.6*len(q) or np.median([v[k]-u[k] for k in f])<.72*(max(v[k] for k in f)-min(u[k] for k in f)):ok=False
        if ok:
            o=min(max(y[k] for k in l),max(y[k] for k in r))-max(min(y[k] for k in l),min(y[k] for k in r));ok=o>.35*min(np.ptp([y[k] for k in l]),np.ptp([y[k] for k in r]))
        cut|=ok;out.append(([A[xs[n-1]]] if n else [],[[A[k] for k in q] for q in ((l,r) if ok else (b,)) if len(q)]))
    if not cut:return None
    m=[]  # 단이 없는 이웃 구간은 한 덩어리로 합쳐 같은 높이 조각의 순서를 지킨다
    for c,band in out:
        if m and len(band)<2 and len(m[-1][1])<2:m[-1]=(m[-1][0],[(m[-1][1][0] if m[-1][1] else [])+c+(band[0] if band else [])])
        elif len(band)<2:m.append(([],[c+(band[0] if band else [])]))
        else:m.append((c,band))
    return m
def spaced(A,free,far=8.,up=False):
    """양식의 ‘성    명’처럼 넓게 벌려 쓴 글: 같은 높이에 나란히 선 한 글자 조각들의 묶음. up이면 위아래로 선 조각들.
    free(앞, 뒤)는 두 조각 사이에 표 선이나 다른 글이 없는지 알려 준다. 간격이 크게 다르면 거기서 나눈다."""
    S=[]
    for a in A:
        x,y,u,v=a['bbox'];h=v-y
        if h>=10 and u-x<1.75*h and h<1.9*(u-x):S.append(dict(a=a,lo=float(y if up else x),hi=float(v if up else u),m=float(x+u if up else y+v)/2,h=float(h),c=(float(x+u)/2,float(y+v)/2)))
    S.sort(key=lambda b:b['lo']);n=len(S);nx={};out=[]
    if not 2<=n<=400:return []
    for i,p in enumerate(S):
        for k in range(i+1,n):
            q=S[k];g=q['lo']-p['hi'];w=.5*(p['h']+q['h'])
            if g>far*w:break
            if g<(.05 if up else .35)*w or abs(p['m']-q['m'])>.30*w or max(p['h'],q['h'])>1.5*min(p['h'],q['h']):continue
            if k not in nx.values() and free(p,q):nx[i]=k
            break
    for i in range(n):
        if i in nx.values() or i not in nx:continue
        c=[i]
        while c[-1] in nx:c.append(nx[c[-1]])
        Q=[[S[k] for k in c]]
        while Q:
            c=Q.pop();d=[(q['lo']+q['hi']-p['lo']-p['hi'])/2 for p,q in zip(c,c[1:])]
            if len(c)<2:continue
            if len(c)>2 and max(d)>1.6*min(d):k=int(np.argmax(d))+1;Q+=[c[:k],c[k:]]
            elif len(c)<=8:out.append(c)
    return out
class Reader:
    def __init__(self,path=ROOT/'models',device='cpu',threads=4,**opt):
        m=Path(path);self.det=sess(m/'det.onnx',device,threads);self.ocr=sess(m/'read.onnx',device,threads);self.dir=sess(m/'direction.onnx',device,threads);self.chars=json.loads((m/'vocab.json').read_bytes());self.cut=sess(m/'cells.onnx',device,threads) if (m/'cells.onnx').exists() else None
        self.opt=dict(th=.30,box=.50,hs=1.08,fine=True,min_prob=.55,gap=.35,chain=True,skew=True,stk_top=4,stk_line=True,stk_vote=.0,cut_top=3,cut_back=2,old_back=0,cut_w=.15,stk_old=0,old_bias=.13,plumb=.42,up=.04,coarse=.5,stk_space=False,wide=1.5,wide_bias=.0,spread=8.,spread_up=5.,spread_p=.80);self.opt.update(opt)
    def detect(self,img,side):
        o=self.opt;f=lambda s:link(components(heatmap(self.det,img,s),img.shape,o['th'],o['box']),o['gap']);A=f(side)
        if o['fine']:
            z=side/max(img.shape[:2]);small=sum(a['h']*z<15 for a in A)
            if small>=3 and small>=.12*len(A):A=self.merge(A,f(min(2400,round(side*1.6))),z)
        if o['coarse']:  # 아주 큰 글자는 줄여 봐야 한 덩어리로 보인다. 첫 결과가 덮지 못한 큰 글줄만 더한다
            z=side/max(img.shape[:2])
            for b in f(round(side*o['coarse'])):
                if b['h']*z>=48 and all(max(inside(a,b),inside(b,a))<.35 for a in A):A.append(b)
        return A
    @staticmethod
    def merge(A,B,z):
        """작은 글자는 확대해서 본 결과를, 큰 글자는 첫 결과를 우선한다."""
        w=lambda a,big:a['conf']*min(1.,a['length']/a['h']/3)+(.25 if (a['h']*z>=15)==big else 0);K=[]
        for _,_,a in sorted([(-w(a,True),i,a) for i,a in enumerate(A)]+[(-w(b,False),len(A)+i,b) for i,b in enumerate(B)]):
            if all(max(inside(a,b),inside(b,a))<.5 for b in K):K.append(a)
        return K
    def decode(self,img,A):
        hs=self.opt['hs'];I=[crop(img,a,hs) for a in A];D=directions(self.dir,I);R=[];K=[];Y=[];G={}
        def add(i,im,turn,bias,style):R.append(rot(im,-turn) if turn else im);K.append((i,turn,bias,style))
        for i,(a,im,p) in enumerate(zip(A,I,D)):
            ar=a['length']/a['h'];long=ar>=1.45;tilt=abs(math.sin(a['angle']))
            if long:k=2 if p[2]>max(p[0],.5 if tilt>=.5 else .9) else 0
            else:k=int(np.argmax(p))
            a['dir']=float(p[k]);add(i,im,k,0.,'line')
            if a['h']<7:continue  # 너무 작은 조각은 한 번만 읽는다
            if tilt>=.5 or p[(k+2)%4]>.35:add(i,im,(k+2)%4,.04,'turn')
            if 1.4<ar<19 and (tilt>.86 or p[1]+p[3]>.6):
                q=1 if p[1]>p[3] else 3
                V=[im]
                if self.opt['stk_line'] and ar<9:V.append(crop(img,straight(a),hs))  # 세로 간판은 대개 곧다. 휘어 잡힌 중심선 대신 곧은 띠로도 읽는다
                if self.opt['plumb'] and ar<7 and .03<abs(math.cos(a['angle']))<self.opt['plumb']:V.append(crop(img,plumb(a),hs)) if len(V)==2 else None
                dn=a['path'][-1][1]>=a['path'][0][1]  # 중심선이 사진 아래쪽으로 향하는가
                for t in (q,4-q):
                    ub=self.opt['up']*((t==1)!=dn)
                    for z,x in enumerate(V):
                        if self.cut:Y.append((i,x if t==1 else rot(x,2),(.004 if t==q else .055)+.002*z+ub,'stack%d'%t+'sp'[z-1]*(z>0),self.opt['cut_top' if t==q else 'cut_back']))
                        for s in stacked(x,t,self.opt['stk_old' if t==q else 'old_back'] if self.cut else self.opt['stk_top']):add(i,s,0,(.004 if t==q else .055)+.002*z+ub+(self.opt['old_bias'] if self.cut else 0),'stack%d'%t+'sp'[z-1]*(z>0))
            if not long and p[k]<.98:
                for t in range(4):
                    if t!=k:add(i,im,t,.05,'short')
        if Y:  # 배운 칸 나눔
            for (i,x,bias,style,top),y in zip(Y,cutnet(self.cut,[v[1] for v in Y])):
                for d,L in cells(y,x.shape[1],top):
                    w=words(y,L) if self.opt['stk_space'] else [];add(i,tiles2(x,L,1),0,bias+self.opt['cut_w']*d,style)
                    if w:G[len(K)-1]=(len(L),w)
        Z=read_rows(self.ocr,self.chars,R)
        for j,(n,w) in G.items():
            t=bare(Z[j][0])
            if len(t)==n:Z[j]=(''.join(c+' '*(k in w) for k,c in enumerate(t)),*Z[j][1:])
        self._pick(A,K,Z);R,K=[],[]
        for a in A:
            if a['style'][-1:] in 'sp' and a['style'].startswith('stack'):b=straight(a) if a['style'][-1:]=='s' else plumb(a);a['path']=b['path'];a['poly']=ribbon(a['path'],a['h']);a['bbox']=(*a['poly'].min(0),*a['poly'].max(0))
        if len(A)>80 and np.mean([a['prob']<.6 for a in A])>.6:return A  # 자갈·천 같은 무늬. 글자가 아닌 조각을 거듭 읽느라 멈추지 않게 한다
        for i,a in enumerate(A):  # 확신이 낮은 줄만 높이와 여백을 바꿔 다시 읽는다
            if a['h']<7 or a['style'].startswith('stack') or a['prob']>.965 or (a['prob']<.3 and a['conf']<.6):continue
            for h2,nm,pad in ((.94,1.,.02),(1.24,1.,.10),(1.08,.35,.04)):add(i,crop(img,a,h2,nm,pad),a['turn'],.010,'retry')
        self._pick(A,K,read_rows(self.ocr,self.chars,R));R,K=[],[]
        if self.opt['wide']:  # 영문은 글자 폭이 좁아 겹글자(ll, tt)나 가는 글자(i, l)를 빠뜨린다. 가로로 늘려 한 번 더 읽는다
            for i,(a,im) in enumerate(zip(A,I)):
                s=bare(a['text']);e=sum(c.isascii() and c.isalpha() for c in s)
                if a['h']<7 or a['turn']%2 or a['style'].startswith('stack') or e<3 or e<.3*len(s) or len(s)*48/im.shape[1]<1.25 or a['prob']<.3:continue
                w=min(2040,round(im.shape[1]*self.opt['wide']))
                if w>1.12*im.shape[1]:add(i,cv2.resize(im,(w,im.shape[0]),interpolation=cv2.INTER_CUBIC),a['turn'],self.opt['wide_bias'],a['style'])
            self._pick(A,K,read_rows(self.ocr,self.chars,R));R,K=[],[]
        if self.opt['skew']:  # 비스듬히 찍혀 쏠리거나 납작해진 긴 줄을 바로 세워 다시 읽는다. 글자 수가 줄면 받지 않는다
            for i,(a,im) in enumerate(zip(A,I)):
                if a['prob']>.995 or a['conf']<.6 or a['turn']%2 or a['length']<5*a['h']:continue
                s=slant(im);V=[(s,1.)] if np.abs(s).max()>.10 else []
                if a['prob']<.92:V+=[(s,.62),(0.,.62),(-.25,1.),(.25,1.)]
                V=[skew(im,q,z) for q,z in V]
                l,r=abs(float(s[0]))>.25,abs(float(s[-1]))>.25
                if a['prob']<.975 and (l or r):V.append(stretch(V[0],1.5 if l else 1.,1.5 if r else 1.))  # 많이 기운 끝은 눌려 있기도 하다
                for x in V:R.append((i,rot(x,-a['turn']) if a['turn'] else x));K.append((i,a['turn'],.0,'line'))
            if R:
                P=read_rows(self.ocr,self.chars,[im for _,im in R]);ok=[j for j,(i,_) in enumerate(R) if len(bare(P[j][0]))>=.9*len(bare(A[i]['text']))]
                self._pick(A,[K[j] for j in ok],[P[j] for j in ok])
        R,K=[],[];k,w,n=facing(A)
        if n>=4 and w>.75:  # 쪽번호 86을 98로 뒤집어 읽지 않도록, 짧거나 한글이 없는 줄은 페이지가 향한 방향을 우선한다
            for i,(a,im) in enumerate(zip(A,I)):
                s=bare(a['text'])
                if a['style'].startswith('stack') or (quarter(a)-k)%4!=2 or (len(s)>4 and any('가'<=c<='힣' for c in s)):continue
                add(i,im,(a['turn']+2)%4,-.35,'face')
            self._pick(A,K,read_rows(self.ocr,self.chars,R))
        return A
    def bridge(self,img,A):
        """벌어진 낱글자를 이은 후보를 읽어, 조각 수만큼 글자가 나오고 확신이 높을 때만 조각을 대신한다."""
        if not self.opt['chain']:return A
        C=chains(A)+chains(A,7.)
        if not C:return A
        R=[];K=[]
        for i,a in enumerate(C):
            for nm in (1.,.3):R.append(crop(img,a,1.12,nm,.05));K.append(i)
        best={}
        for i,(t,p,lp) in zip(K,read_rows(self.ocr,self.chars,R)):
            if p>best.get(i,('',0.))[1]:best[i]=(t,p,lp)
        top={}
        for i,(t,p,lp) in best.items():
            v=p+.03*len(C[i]['parts']);r=C[i]['root']
            if v>top.get(r,(-1,0))[0]:top[r]=(v,i)
        best={i:best[i] for _,i in top.values()};used=set()
        for i,(t,p,lp) in sorted(best.items(),key=lambda x:-(len(C[x[0]]['parts'])+x[1][1])):
            a=C[i];s=bare(t);ko=sum('가'<=c<='힣' for c in s);q=a['parts'];m=sum(len(bare(b['text'])) for b in q)
            if p<(.70 if p>np.mean([b['prob'] for b in q])+.10 else .82) or ko<.99*len(s) or not len(q)<=len(s)<=max(len(q)*1.5,m+1) or any(id(b) in used for b in q):continue
            if max(len(bare(b['text'])) for b in q)>1 and np.mean([b['prob'] for b in q])>.85:continue  # 따로 읽어도 확실한 이웃 지명은 합치지 않는다
            used|={id(b) for b in q};a.update(text=s,prob=p,score=lp+.10,style='line',turn=0,dir=1.);a['bridge']=True
        return [a for a in A if id(a) not in used]+[a for a in C if a.get('bridge')]
    def spread(self,img,A):
        """벌려 쓴 한 글자 조각들의 빈자리를 좁혀 한 줄로 다시 읽는다. 조각 수만큼 한글이 나오고 확신이 있을 때만 조각을 대신한다."""
        if not self.opt['spread']:return A
        for up in (False,True) if self.opt['spread_up'] else (False,):
            def free(p,q):
                h=1.12*.5*(p['h']+q['h']);a=mk(np.linspace(p['c'],q['c'],14),h,1.,'spread');g=(q['lo']-p['hi'])/h
                if any(b is not p['a'] and b is not q['a'] and max(inside(b,a),inside(a,b))>.12 for b in A):return False
                if g<.15:return True
                m=min(.25,.2*g);x=lambda v:(np.array([p['m'],v]) if up else np.array([v,p['m']+(q['m']-p['m'])*(v-p['hi'])/(q['lo']-p['hi'])]));z=cv2.cvtColor(crop(img,mk(np.linspace(x(p['hi']+m*h),x(q['lo']-m*h),14),h,1.),1.7),cv2.COLOR_BGR2GRAY).astype('f')
                T=cv2.cvtColor(crop(img,a,1.),cv2.COLOR_BGR2GRAY).astype('f');bg=float(np.median(z));e=np.abs(z-bg)>max(22.,.35*float(np.percentile(np.abs(T-bg),97)));e&=~(e.mean(1,keepdims=True)>.6)
                return float((cv2.GaussianBlur(e.astype('f'),(5,1),0)>.15).mean(0).max(initial=0))<=.72 and float(e[14:34].mean())<=.10
            J=[]
            for c in spaced(A,free,self.opt['spread'] if not up else self.opt['spread_up'],up):
                h=1.12*float(np.median([b['h'] for b in c]));p,q=c[0],c[-1];x=lambda b,v:(b['c'][0],v) if up else (v,b['c'][1])
                a=mk(np.linspace(x(p,p['lo']),x(q,q['hi']),max(14,int((q['hi']-p['lo'])/h*4))),h,min(b['a']['conf'] for b in c),'spread');P=[]
                for b in c:
                    l,_,r,_=b['a']['bbox'];P.append(crop(img,mk(np.linspace((l-.08*h,b['c'][1]),(r+.08*h,b['c'][1]),14),h,1.),1.))
                J.append((a,c,np.hstack(P)))
            used=set();new=[]
            for (a,c,_),(t,p,lp) in zip(J,read_rows(self.ocr,self.chars,[j[2] for j in J]) if J else []):
                t=bare(t);q=[b['a'] for b in c];same=t==''.join(bare(b['text']) for b in q)
                if len(t)!=len(c) or not all('가'<=x<='힣' for x in t) or p<self.opt['spread_p']+.08*up-(.1 if same else 0.):continue
                used|={id(b) for b in q};a.update(text=t,prob=p,score=lp+.10,style='stack1' if up else 'line',turn=0,dir=1.);new.append(a)
            A=[a for a in A if id(a) not in used]+new
        return A
    def _pick(self,A,K,Z):
        C=collections.Counter()
        if self.opt['stk_vote']:  # 칸을 다르게 나눠도 같은 글로 읽히면 더 믿는다
            for (i,_,_,style),(t,_,_) in zip(K,Z):C[i,bare(t)]+=style.startswith('stack')
        for (i,turn,bias,style),(t,pr,lp) in zip(K,Z):
            a=A[i];ar=a['length']/a['h'];n=len(bare(t));q=n/max(.5,ar);v=lp-bias+.10*min(1.,q)-.5*max(0.,.55-q)-.05*max(0.,q-2.4)
            if style.startswith('stack'):
                if pr<.67 or n<2 or q<.51:v-=1.4
                elif pr>.96 and .55<=q<=1.3:v+=.017
                v+=self.opt['stk_vote']*min(3,C[i,bare(t)]-1)
            if not n:v=-30.
            if v>a.get('score',-1e9):a.update(text=t,prob=pr,score=v,style=style,turn=turn)
    def keep(self,a):
        """지도 선·무늬를 글자로 읽은 결과를 버린다."""
        t=bare(a['text']);n=len(t);p=a['prob'];ar=a['length']/a['h'];ko=any('가'<=c<='힣' for c in t);dg=any(c.isdigit() for c in t)
        if not n or p<self.opt['min_prob'] or n/max(ar,.6)<.22:return False
        if a['h']<7 and p<.95:return False  # 원본에서 7px보다 낮은 줄은 획이 남아 있지 않다
        if n==1:return p>.80 and a['conf']>.62 if ko or dg else p>.93 and a['conf']>.75 and t.isalnum()
        if not ko and n<=(2 if dg else 4):return p>(.75 if dg else .86) and a['conf']>.66
        return p*a['conf']>.42
    @classmethod
    def order(cls,A,depth=0):
        """단이 나뉘면 왼쪽 단을 끝까지 읽고 오른쪽 단으로 간다. 단을 가로지르는 제목·그림 설명은 위아래를 나누는 경계로 쓴다."""
        s=columns(A) if depth<4 and len(A)>=8 else None
        if s is None:return cls.rows(A)
        out=[]
        for c,band in s:
            if c:out+=cls.rows(c)
            for part in band:out+=cls.order(part,depth+1)
        return out
    @staticmethod
    def rows(A):
        """위에서 아래, 같은 높이는 왼쪽에서 오른쪽. 같은 줄로 이어지는 조각끼리 묶는다."""
        if not A:return []
        P=level(A) or [a.get('view',a['path']) for a in A];Q=[(p if p[0,0]<=p[-1,0] else p[::-1],a) for p,a in zip(P,A)];rows=[]
        for p,a in sorted(Q,key=lambda q:float(q[0][:,1].mean())):
            for r in rows[-6:]:
                q,b=r[-1];(lo,_),(hi,_)=sorted(((p,a),(q,b)),key=lambda z:float(z[0][:,0].min()));gap=float(hi[:,0].min()-lo[:,0].max())
                if gap>-.5*a['h'] and abs(hi[0,1]-lo[-1,1])<.5*min(a['h'],b['h']):r.append((p,a));break
            else:rows.append([(p,a)])
        return [a for r in rows for _,a in sorted(r,key=lambda z:float(z[0][:,0].min()))]
    def __call__(self,img,mode='accurate',side=1280,raw=False):
        if img is None or img.ndim!=3 or img.dtype!=np.uint8 or img.shape[2]!=3 or min(img.shape[:2])<8:raise ValueError('Need a BGR uint8 image, both sides at least 8 pixels')
        A=self.decode(img,self.detect(img,side));A=[a for a in self.spread(img,self.bridge(img,A)) if self.keep(a)];K=[]
        for a in sorted(A,key=lambda a:-(a['score']*.6+.3*a['conf']+.25*math.log(1+len(bare(a['text']))))):
            if all(max(inside(a,b),inside(b,a))<.55 for b in K):K.append(a)
        K=self.order(upright(K))
        return K if raw else self.output(img,K)
    @staticmethod
    def output(img,K):
        H,W=img.shape[:2];o=[];f=lambda p:np.round(np.clip(p,[0,0],[W-1,H-1]),2).tolist()
        for a in K:
            t=a['turn'];p=a['path'][::-1] if t==2 or a['style'].startswith('stack3') else a['path']
            o.append(dict(polygon=f(a['poly']),centerline=f(p),height=round(a['h'],2),text=tidy(a['text']),layout='stacked' if a['style'].startswith('stack') else 'line',confidence=round(a['prob'],5),detection_score=round(a['conf'],5),curvature=round(a['bend'],3),direction_cw_deg=round((math.degrees(a['angle'])-90*t+180)%360-180,2),needs_review=bool(a['prob']<.85 or len(bare(a['text']))==1)))
        return o
def main():
    ap=argparse.ArgumentParser(description='한국어 사진·문서 페이지 읽기');ap.add_argument('input',type=Path);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');ap.add_argument('--side',type=int,default=1280);ap.add_argument('--threads',type=int,default=4);ap.add_argument('--marked',action='store_true',help='화면에 덧그린 빨강·초록 표시를 지우고 읽기');ap.add_argument('--models',type=Path,default=ROOT/'models');z=ap.parse_args()
    if not 320<=z.side<=3072:ap.error('--side 는 320~3072')
    P=[z.input] if z.input.is_file() else sorted(p for p in z.input.iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff'))
    if not P:ap.error('사진이 없습니다')
    if z.out.exists():raise FileExistsError('이미 있는 결과 파일입니다. 새 이름을 쓰세요: '+str(z.out))
    r=Reader(z.models,z.device,z.threads);z.out.parent.mkdir(parents=True,exist_ok=True)
    with z.out.open('x',encoding='utf8') as f:
        for p in P:
            t=time.time();im=read_bgr(p);L=r(annotated(im) if z.marked else im,'accurate',z.side);f.write(json.dumps(dict(file=p.name,width=im.shape[1],height=im.shape[0],lines=L),ensure_ascii=False)+'\n');f.flush();print(p.name,len(L),'줄',round(time.time()-t,2),'초',flush=True)
if __name__=='__main__':main()
