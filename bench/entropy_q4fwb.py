import struct, sys, math, random, collections, heapq, mmap

def ru32(b,o): return struct.unpack_from('<I',b,o)[0]
def ru64(b,o): return struct.unpack_from('<Q',b,o)[0]

class Cur:
    def __init__(s,b): s.b=b; s.p=0
    def u8(s):  v=s.b[s.p]; s.p+=1; return v
    def u32(s): v=ru32(s.b,s.p); s.p+=4; return v
    def u64(s): v=ru64(s.b,s.p); s.p+=8; return v
    def f32(s): s.p+=4
    def take(s,n): v=s.b[s.p:s.p+n]; s.p+=n; return v

def parse_slab_header(b):
    c=Cur(b); n_layers=c.u64()
    for _ in range(8): c.u32()
    c.f32(); c.f32()
    for _ in range(3): c.u32()
    c.f32(); c.u8(); c.f32()
    for _ in range(5): c.u32()
    for _ in range(5): c.u32()
    c.u8(); c.u32()
    total_slab=c.u64(); embd_raw_len=c.u64()
    n_ls=c.u32()
    for _ in range(n_ls):
        c.u8();c.u8();c.u8();c.u32();c.u8();c.u8();c.u8();c.u8();c.u8();c.u8()
    n_toc=c.u32(); toc=[]
    for _ in range(n_toc):
        nl=c.u32(); name=c.take(nl).decode(); off=c.u64(); ln=c.u64()
        toc.append((name,off,ln))
    return total_slab, embd_raw_len, toc

def entropy(hist):
    n=sum(hist.values()); return -sum((v/n)*math.log2(v/n) for v in hist.values() if v)

def huff_lengths(hist):
    items=[(v,[s]) for s,v in hist.items() if v]
    if len(items)==1: return {items[0][1][0]:1}
    heap=[(v,i,[s]) for i,(v,s) in enumerate(items)]; heapq.heapify(heap)
    depth=collections.Counter(); idx=len(heap)
    while len(heap)>1:
        v1,_,s1=heapq.heappop(heap); v2,_,s2=heapq.heappop(heap)
        for sym in s1+s2: depth[sym]+=1
        heapq.heappush(heap,(v1+v2,idx,s1+s2)); idx+=1
    return dict(depth)

path=sys.argv[1]
f=open(path,'rb')
hdr=f.read(128); assert hdr[:4]==b'FWB1'
flags=ru32(hdr,8); data_off=ru64(hdr,112)
f.seek(data_off); pre=f.read(24)
if pre[:4]!=b'FWC3': print('NO SLAB'); sys.exit(0)
ver,hdr_len,slab_rel=struct.unpack_from('<IIQ',pre,4)
total_slab,embd_raw_len,toc=parse_slab_header(f.read(hdr_len))
slab_base=data_off+slab_rel
mm=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
print(f"ver={ver} slab={total_slab/1e9:.3f}GB toc={len(toc)}", flush=True)

def cls(n):
    for k in ('wqkv','wdown','wgu','lm_head'):
        if n.endswith('.'+k) or n.endswith('.'+k+'.weight'): return k
    if n.endswith('.wo') or n.endswith('.wo.weight'): return 'wo'
    return 'other'
by=collections.defaultdict(list)
for n,o,l in toc:
    for st in (576,1152):
        if l%st==0 and l>4096: by[cls(n)].append((n,o,l,st)); break
for k,v in sorted(by.items()): print(f"  {k}: {len(v)} tensors", flush=True)

rng=random.Random(1234)
NH=collections.defaultdict(collections.Counter)
SC=collections.Counter(); SCH=collections.Counter(); SCL=collections.Counter()
STREAMS=collections.defaultdict(list); CAP=30000

for k,lst in by.items():
    for name,off,ln,st in lst[:8]:
        ng=ln//st; want=min(ng,250)
        if want<=0: continue
        for g in rng.sample(range(ng),want):
            blk=mm[slab_base+off+g*st : slab_base+off+(g+1)*st]
            scl=st//9; nib=blk[:st-scl]; sc=blk[st-scl:]
            SC.update(sc); SCH.update(sc[::2]); SCL.update(sc[1::2])
            for r in range(4):
                for sb in range(st//72):
                    stream=[]
                    for lane in range(4*(sb&7),4*(sb&7)+4):
                        u=ru32(nib,lane*16+r*4)
                        for jj in range(8):
                            stream.append((u>>(4*jj))&0xF)
                    NH[k].update(stream)
                    if len(STREAMS[k])<CAP: STREAMS[k].append(tuple(stream))
    print(f"  sampled {k}", flush=True)

print("\n=== NIBBLE ENTROPY ===")
allh=collections.Counter()
for k in sorted(NH):
    h=NH[k]; allh.update(h)
    print(f"{k:7s} n={sum(h.values()):>9d} H0={entropy(h):.3f} top={h.most_common(5)}")
print(f"ALL     n={sum(allh.values())} H0={entropy(allh):.3f} top={allh.most_common(6)}")

print("\n=== CODED BITS PER 32-NIBBLE STREAM ===")
for k in sorted(STREAMS):
    lengths=huff_lengths(NH[k])
    bits=sorted(sum(lengths[q] for q in s) for s in STREAMS[k])
    n=len(bits)
    for capb,slot in ((104,'13B'),(112,'14B'),(96,'12B')):
        fit=sum(1 for b in bits if b<=capb)/n
        print(f"{k:7s} {slot}: mean={sum(bits)/n:.1f} p50={bits[n//2]} p95={bits[int(n*.95)]} p99={bits[int(n*.99)]} fit={fit*100:.1f}%")

print("\n=== SCALE REGION ===")
print(f"H0 all={entropy(SC):.3f} hi={entropy(SCH):.3f} lo={entropy(SCL):.3f}")
print(f"top: {SC.most_common(8)}")
print("DONE")
