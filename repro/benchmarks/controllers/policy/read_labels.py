"""Frozen model, multiple text readings and camera orientations, with batched embeddings."""
from pathlib import Path
import sys,os,hashlib,json,re
from functools import lru_cache
import numpy as np
from PIL import Image
import torch
from retrieve import Retrieve,views_of,parse,observe,components

def phrases(s):
    return [s,'a photo of '+s+'.','a package of '+s+'.',
            'a package with the label "'+s+'".',
            'The word "' + s.split()[-1] + '" printed on the label.']
def rotated(p):
    yield p
    for a in (Image.Transpose.ROTATE_90,Image.Transpose.ROTATE_180,Image.Transpose.ROTATE_270):
        yield p.transpose(a)
def signature(s):
    return hashlib.sha256(s).hexdigest()

class ReadLabels(Retrieve):
    @torch.inference_mode()
    def score(self,texts,views,objects):
        ids,img=views_of(views,objects)
        positions=[];rot=[]
        for (k,name),p in zip(ids,img):
            extras=(name=='wrist' or (name=='head' and objects[k].height<objects[k].length*.65))
            for angle,im in enumerate(rotated(p) if extras else [p]):
                rot.append(im)
                positions.append([k,name,angle])
        reference=['a photo of an object.', 'a packaged product.', 'the label on an item.']
        captions=[h for w in texts for h in phrases(w)]+reference
        ids_t=self.processor.tokenizer(text=captions,return_tensors='pt',padding='max_length',truncation=True,max_length=64)
        lang=self.model.get_text_features(**ids_t)
        vals=[]
        for j in range(0,len(rot),12):
            image=self.processor(images=rot[j:j+12],return_tensors='pt')
            vis=self.model.get_image_features(**image)
            logits=torch.nn.functional.normalize(vis)@torch.nn.functional.normalize(lang).T
            vals.append((logits*self.model.logit_scale.exp()+self.model.logit_bias).numpy())
        matrix=np.vstack(vals)
        query=matrix[:,:-3].reshape(len(rot),len(texts),-1)
        generic=matrix[:,-3:].mean(1)
        adv=query-.45*generic[:,None,None]
        cap=adv[:,:,:3].mean(2)
        read=adv[:,:,3:].mean(2)
        joined=.65*cap+.35*read
        score=np.full((len(texts),len(objects)),-1.e5)
        for i in range(len(objects)):
            who=[ix for ix,(k,c,a) in enumerate(positions) if i==k]
            base=[ix for ix,(k,c,a) in enumerate(positions) if i==k and c in ('head','isolated') and a==0]
            assert len(base)==2
            score[:,i]=.35*joined[base].mean(0)+.65*joined[who].max(0)
        self.debug=dict(positions=positions,captions=captions,logits=matrix.round(5).tolist())
        return score,score[:,:,None]
