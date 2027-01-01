"""A one-time native screen per seed, action checkpoints and replay data. No outcome analysis."""
import os,fcntl,json,io,hashlib,tempfile
from pathlib import Path
from contextlib import contextmanager
def sha(blob):return hashlib.sha256(blob).hexdigest()
def read(file):return json.loads(file.read_bytes())
def serial(rec):return json.dumps(rec,ensure_ascii=False,allow_nan=False,sort_keys=True,default=lambda x:x.tolist()).encode()
def put(file,data):
    file.parent.mkdir(parents=True,exist_ok=True)
    if file.exists():
        assert file.read_bytes()==data, 'inconsistent checkpoint'
        return sha(data)
    with tempfile.NamedTemporaryFile(dir=file.parent,delete=False,prefix='.pending-') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    assert not file.exists()
    os.replace(stream.name,file)
    return sha(data)
def persist(file,record):return put(file,serial(record))
def arrayfile(path,**fields):
    import numpy as np
    buf=io.BytesIO()
    np.savez_compressed(buf,**fields)
    return put(path,buf.getvalue())

@contextmanager
def lock(path,wait=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as fh:
        fcntl.flock(fh.fileno(),fcntl.LOCK_EX|(0 if wait else fcntl.LOCK_NB))
        yield
