"""The five upstream Backend methods, sent over a single inherited local stream.
No imports of the native host in the policy process. JSON + bounded binary, never pickle.
"""
import base64,hashlib,json,threading,re,socket,struct
import numpy as np
def sha(b):return hashlib.sha256(b).hexdigest()
def recover(x):
    if isinstance(x,dict):
        if set(x)=={'__rgb_blob__'}:return data(x['__rgb_blob__'])
        return {k:recover(v)for k,v in x.items()}
    if isinstance(x,list):return [recover(v) for v in x]
    return x
def cast(x):
    if isinstance(x,(bytes,bytearray)):return {'__rgb_blob__':b64(x)}
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)
def pack(x):
    return json.dumps(x,allow_nan=False,ensure_ascii=False,default=cast,separators=(',',':')).encode()
def send(conn,x):
    b=pack(x)
    if not 0<len(b)<=96<<20:raise ValueError('oversize response')
    conn.sendall(struct.pack('!I',len(b))+b)
def take(rd,max_size=96<<20):
    h=rd.read(4)
    if not h:raise EOFError()
    if len(h)!=4:raise ValueError('short packet')
    n,=struct.unpack('!I',h)
    if not 0<n<=max_size:raise ValueError('bad size')
    b=rd.read(n)
    if len(b)!=n:raise ValueError('truncated')
    x=json.loads(b)
    if not isinstance(x,dict) or pack(x)!=b:raise ValueError('not a canonical request')
    return x
def b64(blob):return base64.b64encode(blob).decode('ascii')
def data(blob):return base64.b64decode(blob,validate=True)
def require_conn(c):
    if c.family!=socket.AF_UNIX or c.type!=socket.SOCK_STREAM or not c.gettimeout():raise ValueError('connection')
    c.getpeername()
class Proxy:
    def __init__(self,conn):
        require_conn(conn)
        self.peer=conn;self.rd=conn.makefile('rb');self.seq=0
        self.lock=threading.RLock()
    def ask(self,op,**arguments):
        with self.lock:
            self.seq+=1
            send(self.peer,dict(id=self.seq,op=op,arguments=arguments))
            reply=take(self.rd)
            if set(reply)!={'id','ok','result'} or reply['id']!=self.seq or type(reply['ok']) is not bool:
                raise RuntimeError('mismatched command reply')
            if not reply['ok']:raise RuntimeError(reply['result'])
            return recover(reply['result'])
    def execute_tool(self,name,input_dict):return self.ask('execute_tool',name=name,input_dict=input_dict)
    def artifact(self,name,step=-1):return data(self.ask('artifact',name=name,step=step))
    def solved(self):return self.ask('solved')
    def env_steps(self):return self.ask('env_steps')
    def cancel(self):return self.ask('cancel')
    def close(self):self.rd.close();self.peer.close()

