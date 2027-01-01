"""Within-process encoding cache. Keys contain only frozen text token ids and masks."""
from pathlib import Path
from functools import wraps
import torch,os,sys
import compete
def memoize(call):
    text={}
    @wraps(call)
    def fetch(**kwargs):
        n=kwargs['input_ids'].shape[0]
        assert all(isinstance(t,torch.Tensor) and t.shape[0]==n and t.device.type=='cpu' for t in kwargs.values())
        names=sorted(kwargs.keys())
        keys=[tuple((name,kwargs[name][i].numpy().tobytes()) for name in names) for i in range(n)]
        idx=[i for i,k in enumerate(keys) if k not in text]
        if idx:
            # Leave identical rows for co-encoded captions in place. No image is a key.
            for start in range(0,len(idx),64):
                part=idx[start:start+64]
                features=call(**{name:t[part] for name,t in kwargs.items()})
                assert features.ndim==2 and features.shape[0]==len(part)
                for r,i in enumerate(part):text[keys[i]]=features[r].detach().clone()
        return torch.stack([text[k] for k in keys])
    return fetch
class FastSpecific(compete.Specific):
    def __init__(self,root):
        super().__init__(root)
        self.model.get_text_features=memoize(self.model.get_text_features)
