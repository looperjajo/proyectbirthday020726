import cv2, numpy as np
im=cv2.imread('work/sign_crop.png')
v=im.max(2); mn=im.min(2)
mask=((v>170)&((v-mn)<45)).astype(np.uint8)*255
# quitar el destello de la luz y rehacer el tubo que tapaba
poly=np.array([(225,378),(346,372),(352,470),(343,562),(225,562)],np.int32)
cv2.fillPoly(mask,[poly],0)
pts=np.array([(349,368),(330,413),(308,457),(281,517),(252,566)],np.int32)
cv2.polylines(mask,[pts],False,255,thickness=12,lineType=cv2.LINE_AA)
# quitar reflejos finos
k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,k)
n,lab,st,_=cv2.connectedComponentsWithStats(mask,8)
keep=np.zeros_like(mask)
for i in range(1,n):
    if st[i,4]>1500: keep[lab==i]=255
mask=keep
# suavizar bordes (x2 y umbral)
big=cv2.resize(mask,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
big=cv2.GaussianBlur(big,(0,0),2.0)
big=(big>127).astype(np.uint8)*255
ys,xs=np.where(big>0)
x0,x1,y0,y1=xs.min(),xs.max(),ys.min(),ys.max()
pad=8
big=big[y0-pad:y1+pad,x0-pad:x1+pad]
print('logo mask',big.shape)
cv2.imwrite('work/logo_mask.png',big)
