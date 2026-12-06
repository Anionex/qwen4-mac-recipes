"""Separate remote BF16 and local MLX exporters. Compare only identical token blocks."""
import argparse, csv, hashlib, importlib.metadata as pkg, json, math, os, platform, sys
from pathlib import Path
import numpy as np

V=248320
BF='Qwen/Qwen4-35B-A3B'
REV='849378c8db0d4537b7c6731738147378729d8920'
TOK='56ca6598031f546fdcc96fe408ca07831404490b236b4b4c82c7e3e0f8bd8308'
BLOCKS='07c0e9f9344e723b3f28e8100df0207aede7a83da18818156796edff2a626a69'
ROOT=Path(__file__).resolve().parents[2]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,obj):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');t.replace(p)
def arrays(x):
    if x.dtype==np.uint16:return (x.astype(np.uint32)<<16).view(np.float32)
    if x.dtype!=np.float32:raise ValueError(x.dtype)
    return x
def logsoft(x):
    x=np.array(x,dtype=np.float64); x-=x.max(axis=1,keepdims=True)
    return x-np.log(np.exp(x).sum(axis=1,keepdims=True))
def score(teacher,student,labels):
    t,q=map(logsoft,(teacher,student));i=np.arange(len(labels))
    return np.stack(((np.exp(t)*(t-q)).sum(axis=1),t.argmax(axis=1)==q.argmax(axis=1),-t[i,labels],-q[i,labels]),axis=1)
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('mode',choices=['teacher','hybrid','compare']);p.add_argument('--run',type=Path,required=True);p.add_argument('--model',type=Path);p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int,default=32);a=p.parse_args()
    run=a.run.resolve(); f=run/'blocks.npy';assert sha(f)==BLOCKS
    ids=np.load(f,allow_pickle=False);assert ids.shape==(32,2048) and int(ids.min())>=0 and int(ids.max())<V
    if a.mode=='compare':
        assert a.start==0 and a.stop==32
        results=[]
        for b,row in enumerate(ids):
            chunks=[]
            for side in ['teacher','hybrid']:
                fp=run/side/f'{b:02}.npy';md=json.loads(fp.with_suffix('.json').read_text())
                assert md['input']==BLOCKS and md['block']==b and md['side']==side and md['sha256']==sha(fp)
                arr=np.load(fp,mmap_mode='r'); assert arr.shape==(1024,V)
                chunks.append(arr)
            for i in range(0,1024,8): results.append(score(*(arrays(k[i:i+8]) for k in chunks),row[1024+i:1032+i]))
        out=np.concatenate(results);assert out.shape==(32768,4) and np.isfinite(out).all() and out[:,0].min()>-1e-10
        with (run/'per-token.csv').open('w') as outcsv:
            wr=csv.writer(outcsv);wr.writerow(['block','target_position','token_id','kl_bf16_to_q4_nats','top1_match','nll_bf16','nll_q4'])
            for i,(kl,match,bl,ql) in enumerate(out):
                b,j=divmod(i,1024);wr.writerow([b,1024+j,int(ids[b,1024+j]),kl,int(match),bl,ql])
        summary=dict(tokens=len(out),vocab=V,mean_kl_nats=out[:,0].mean(),p99_kl_nats=np.quantile(out[:,0],.99,method='linear'),top1_agreement=out[:,1].mean(),bf16_ppl=math.exp(out[:,2].mean()),hybrid_ppl=math.exp(out[:,3].mean()))
        dump(run/'summary.json',summary);print(summary);return
    assert 0<=a.start<a.stop<=32
    outdir=run/a.mode;outdir.mkdir(exist_ok=True)
    if a.mode=='teacher':
        if platform.system()=='Darwin': raise SystemExit('Run the BF16 teacher on the remote GPU only.')
        import torch,transformers
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        from transformers import AutoModelForMultimodalLM
        m=AutoModelForMultimodalLM.from_pretrained(BF,revision=REV,dtype=torch.bfloat16,device_map={'':'cuda:0'}).eval()
        assert m.config.text_config.vocab_size==V
        versions={'model':BF,'revision':REV,'torch':torch.__version__,'transformers':transformers.__version__,'device':torch.cuda.get_device_name()}
        def forward(row):
            with torch.inference_mode():
                y=m(input_ids=torch.as_tensor(row[:-1].astype('int64'),device='cuda')[None],use_cache=False,logits_to_keep=1024).logits[0]
                if y.dtype==torch.bfloat16:return y.view(torch.uint16).cpu().numpy()
                assert y.dtype==torch.float32;return y.cpu().numpy()
    else:
        if not a.model:p.error('--model is required for hybrid')
        source=a.model.resolve(); assert sha(source/'tokenizer.json')==TOK
        hashes=json.loads((ROOT/'sources/merged-sha256.json').read_text())
        for name,h in hashes.items():assert sha(source/name)==h,name
        os.environ['QWEN4_MODEL']=str(source);sys.path.insert(0,str(ROOT))
        from local_reference import Store,forward as mlx_forward
        import mlx.core as mx
        mx.set_cache_limit(32<<20);st=Store()
        assert st.cfg.text_config.vocab_size==V
        versions={'mlx':pkg.version('mlx'),'mlx_vlm':pkg.version('mlx-vlm'),'original_shards':hashes}
        def forward(row):
            _,logits,_=mlx_forward(st,row[:-1])
            y=logits[0,1023:2047]
            if y.dtype==mx.bfloat16:return np.asarray(y.view(mx.uint16))
            assert y.dtype==mx.float32;return np.asarray(y)
    for b in range(a.start,a.stop):
        fp=outdir/f'{b:02}.npy';meta=fp.with_suffix('.json')
        if meta.exists():
            j=json.loads(meta.read_text())
            if j['versions']==versions and j['input']==BLOCKS and j['sha256']==sha(fp):continue
            raise RuntimeError(f'Stale results in {outdir}')
        logits=forward(ids[b]);assert logits.shape==(1024,V)
        tmp=fp.with_suffix('.tmp')
        with tmp.open('wb') as out:np.save(out,logits)
        tmp.replace(fp)
        nll=[]
        for j in range(0,1024,8):
            lp=logsoft(arrays(logits[j:j+8]));nll.extend(-lp[np.arange(8),ids[b,1024+j:1032+j]])
        assert np.isfinite(nll).all()
        dump(meta,dict(versions=versions,side=a.mode,block=b,input=BLOCKS,sha256=sha(fp),nll_sum=sum(nll),tokens=1024))
        print(a.mode,b,'ppl',math.exp(np.mean(nll)),flush=True);del logits
    if all((outdir/f'{i:02}.json').exists() for i in range(32)):
        rows=[json.loads((outdir/f'{i:02}.json').read_text()) for i in range(32)]
        assert all(v['versions']==versions and v['input']==BLOCKS and v['block']==i for i,v in enumerate(rows))
        dump(outdir/'ppl.json',dict(tokens=32768,ppl=math.exp(sum(v['nll_sum'] for v in rows)/32768)))
if __name__=='__main__':main()
