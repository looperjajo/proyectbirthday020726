import cv2, numpy as np
from skimage.morphology import skeletonize
from scipy import ndimage as ndi
m=cv2.imread('work/logo_mask.png',0)>127
sk=skeletonize(m).astype(np.uint8)
def neighbors(sk):
    k=np.ones((3,3),np.uint8); k[1,1]=0
    return cv2.filter2D(sk,-1,k,borderType=cv2.BORDER_CONSTANT)*sk
def prune(sk,n):
    sk=sk.copy()
    for _ in range(n):
        nb=neighbors(sk)
        ends=(nb<=1)&(sk>0)
        sk[ends]=0
    return sk
# podar espolones cortos (prune n, luego regrow no necesario: re-extender extremos reales)
sk0=sk.copy()
pr=prune(sk,25)
# re-crecer: recuperar solo lo que cuelga de extremos que quedaron (aprox: dilatación condicionada 25 iteraciones desde extremos)
nb=neighbors(pr); ends=((nb<=1)&(pr>0)).astype(np.uint8)
grow=ends.copy()
cur=ends.copy()
for _ in range(25):
    cur=cv2.dilate(cur,np.ones((3,3),np.uint8))&sk0&(1-pr)
    grow|=cur
sk=(pr|grow).astype(np.uint8)
# conectar extremos cercanos (huecos)
for it in range(3):
    nb=neighbors(sk); ys,xs=np.where((nb<=1)&(sk>0))
    pts=np.stack([xs,ys],1)
    lab,_=ndi.label(sk,structure=np.ones((3,3)))
    used=set()
    for i in range(len(pts)):
        best=None;bd=1e9
        for j in range(len(pts)):
            if i==j: continue
            d=np.hypot(*(pts[i]-pts[j]))
            if lab[pts[i][1],pts[i][0]]==lab[pts[j][1],pts[j][0]] and d<200: 
                pass
            if d<bd and d<110 and (lab[pts[i][1],pts[i][0]]!=lab[pts[j][1],pts[j][0]] or d>60):
                bd=d;best=j
        if best is not None and (i,best) not in used and (best,i) not in used:
            used.add((i,best))
            cv2.line(sk,tuple(int(x) for x in pts[i]),tuple(int(x) for x in pts[best]),1,1)
    print('iter',it,'endpoints',len(pts))
sk=skeletonize(sk>0).astype(np.uint8)
np.save('work/skel.npy',sk)
# render
tube=cv2.dilate(sk,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(25,25)))
tube=cv2.GaussianBlur(tube.astype(np.float32)*255,(0,0),2.5)
tube=(tube>110).astype(np.uint8)*255
cv2.imwrite('work/logo_tube.png',tube)
vis=cv2.cvtColor(tube,cv2.COLOR_GRAY2BGR)
nb=neighbors(sk); ys,xs=np.where((nb<=1)&(sk>0))
for x,y in zip(xs,ys): cv2.circle(vis,(int(x),int(y)),14,(0,0,255),3)
print('final endpoints',len(xs))
cv2.imwrite('work/logo_tube_vis.png',cv2.resize(vis,None,fx=0.5,fy=0.5))
