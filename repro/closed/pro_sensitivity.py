"""Post hoc paired check excluding complete perturbation-state blocks that had technical reruns."""
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import audit

def sensitivity():
    table=audit.load(Path(__file__).with_name('pro.jsonl.gz'),'pro')
    reruns={('swap',0),('object',2),('swap',4)}
    keys=sorted(table['text'])
    kept=[k for k in keys if (audit.PRO_SUITES[k[0]][1],k[2]) not in reruns]
    if len(kept)!=680: raise ValueError('unexpected sensitivity subset')
    corrected={('libero_10_object',4),('libero_10_task',2),('libero_spatial_task',3),('libero_spatial_task',7)}
    return {'omit_corrected':audit.compare(table,[k for k in keys if k[:2] not in corrected]),
            'omit_both':audit.compare(table,[k for k in kept if k[:2] not in corrected]),'all_pairs':audit.compare(table,keys),'post_hoc_omit_three_blocks':audit.compare(table,kept)}
if __name__=='__main__': print(json.dumps(sensitivity(),indent=1))
