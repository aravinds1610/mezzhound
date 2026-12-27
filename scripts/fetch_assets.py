"""fetch.py DEST list|get PREFIX... : mirror public NVIDIA asset folders, keeping their paths."""
import sys,os,re,html,urllib.request,urllib.parse,concurrent.futures as cf
H="https://omniverse-content-production.s3.us-west-2.amazonaws.com/"; R="Assets/Isaac/6.2/"
dest,mode,*pre=sys.argv[1:]
def ls(p):
    out=[];tok=None
    while True:
        q={"list-type":"2","prefix":R+p}; 
        if tok:q["continuation-token"]=html.unescape(tok)
        r=urllib.request.urlopen(H+"?"+urllib.parse.urlencode(q),timeout=30).read().decode()
        out+=[(html.unescape(k),int(s)) for k,s in re.findall(r"<Key>([^<]*)</Key>.*?<Size>(\d+)</Size>",r)]
        t=re.search(r"<NextContinuationToken>([^<]*)",r)
        if not t: return out
        tok=t.group(1)
def load(k):
    for i in range(5):  # a stalled connection is dropped after 10 s and tried again
        try: return urllib.request.urlopen(H+urllib.parse.quote(k),timeout=10).read()
        except Exception:
            if i==4: raise
def get(ks):
    k,s=ks; o=os.path.join(dest,k[len(R):])
    if k.endswith("/") or ".thumbs" in k or (os.path.exists(o) and os.path.getsize(o)==s): return 0
    os.makedirs(os.path.dirname(o),exist_ok=True); b=load(k); open(o+".part","wb").write(b); os.replace(o+".part",o); return len(b)
allk=[]
for p in pre:
    l=[x for x in ls(p) if ".thumbs" not in x[0]]; print(p,len(l),"files",round(sum(s for _,s in l)/1e6,1),"MB"); allk+=l
if mode=="get":
    with cf.ThreadPoolExecutor(48) as ex: n=sum(ex.map(get,allk))
    print("downloaded",round(n/1e6,1),"MB")
