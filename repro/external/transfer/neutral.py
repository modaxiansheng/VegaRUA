"""N changes the marks only. Preserve every measured object pixel and every crop."""
import numpy as np
from PIL import Image,ImageOps

def dilated(mask):
    a=np.pad(mask,1)
    h,w=mask.shape
    return np.logical_or.reduce([a[i:i+h,j:j+w] for i in range(3) for j in range(3)])

def available(mask,height,width):
    if height>mask.shape[0] or width>mask.shape[1]:return np.zeros((0,0),bool)
    a=np.pad(mask,((1,0),(1,0))).cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)
    area=a[height:,width:]-a[:-height,width:]-a[height:,:-width]+a[:-height,:-width]
    return area==0

def locate(blocked,mask,h,w):
    ok=available(blocked,h,w)
    if not ok.any():return None
    r,c=np.nonzero(mask)
    # Prefer a centered badge immediately above the region, then the nearest empty patch.
    y0=int(r.min())-h-3
    x0=int(np.rint((c.min()+c.max()+1-w)*.5))
    rows,cols=ok.shape
    if 0<=y0<rows and 0<=x0<cols and ok[y0,x0]:return y0,x0
    rr,cc=np.where(ok)
    cy,cx=r.mean(),c.mean()
    # A smaller weight for deviation from the original top-center breaks ties consistently.
    cost=(rr+(h-1)/2-cy)**2+(cc+(w-1)/2-cx)**2+.12*((rr-y0)**2+(cc-x0)**2)
    best=int(np.argmin(cost))
    return int(rr[best]),int(cc[best])

def marked(rgb,masks,numbers,renderer):
    assert 2<=len(masks)<=5 and sorted(numbers)==list(range(1,len(masks)+1))
    masks=np.asarray(masks,bool)
    src=np.asarray(rgb)
    assert masks.shape[1:]==src.shape[:2] and len(numbers)==len(masks)
    scene=src.copy()
    protected=masks.any(axis=0)
    inner=dilated(protected)
    outer=dilated(inner)
    scene[outer & ~inner]=255
    scene[inner & ~protected]=0
    labels=[ImageOps.expand(renderer.tag_of(str(i),(0,0,0)),1,fill='white') for i in range(1,len(masks)+1)]
    # Badge occupancy and order never depend on the displayed number.
    w=max(t.width for t in labels);h=max(t.height for t in labels)
    occupied=outer.copy()
    omitted=0
    for i,mask in enumerate(masks):
        assert mask.any()
        pos=locate(occupied,mask,h,w)
        if pos is None:
            omitted+=1
            continue
        y,x=pos
        tag=labels[numbers[i]-1]
        yy=y+(h-tag.height)//2;xx=x+(w-tag.width)//2
        scene[yy:yy+tag.height,xx:xx+tag.width]=np.asarray(tag)
        occupied[y:y+h,x:x+w]=True
    assert np.array_equal(scene[protected],src[protected])
    assert all(np.array_equal(scene[...,0][z],scene[...,c][z]) for c in (1,2)
               for z in [np.any(scene!=src,axis=2)])
    return Image.fromarray(scene),omitted

def montage(rgb,masks,numbers,renderer,cell=168,columns=4):
    order=sorted(range(len(masks)),key=lambda i:numbers[i])
    rows=-(-len(order)//columns)
    sheet=Image.new('RGB',(min(columns,len(order))*cell,rows*(cell+30)),(255,255,255))
    for j,i in enumerate(order):
        x=j%columns*cell;y=j//columns*(cell+30)
        tag=ImageOps.expand(renderer.tag_of(str(numbers[i]),(0,0,0)),1,fill='white')
        assert tag.height+1<=30
        sheet.paste(tag,(x+3,y+1))
        sheet.paste(renderer.crop_of(rgb,masks[i],side=cell-8),(x+4,y+30))
    return sheet
def render(rgb,masks,numbers,renderer):
    marks,omitted=marked(rgb,masks,numbers,renderer)
    return [marks,montage(rgb,masks,numbers,renderer)],omitted
