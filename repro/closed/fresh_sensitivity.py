"""Supplementary check. Drop a state index from all five conditions if any arm there was retried."""
import json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import audit

def exclude_retries(table, log):
    omit=set()
    seen=set()
    for group in log:
        key=(group["seed"], group["cell"])
        if (key in seen or key[0] not in audit.STATES["fresh"] or key[1] not in table or
                group["accepted_attempt"] not in (2,3)):
            raise ValueError("invalid retry record")
        seen.add(key)
        omit.add(key[0])
    if len(omit)>=24:
        raise ValueError("no complete original blocks")
    kept={c:{k:v for k,v in rows.items() if k[2] not in omit} for c,rows in table.items()}
    if any(len(rows)!=40*(24-len(omit)) for rows in kept.values()):
        raise ValueError("missing control in sensitivity set")
    out=audit.audit(kept,"fresh")
    out.pop("states")
    out["retained_indices"]=sorted(set(audit.STATES["fresh"])-omit)
    out["removed_indices"]=sorted(omit)
    return out

if __name__=="__main__":
    data=audit.load(HERE/"fresh.jsonl.gz","fresh")
    retries=json.loads((HERE/"fresh_retries.json").read_text())
    print(json.dumps(exclude_retries(data,retries),indent=2))
