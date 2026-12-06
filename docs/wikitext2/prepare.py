"""Freeze the 32 contiguous blocks used by both machines."""
from pathlib import Path
import argparse, ast, base64, hashlib, json
import tiktoken
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

REV='b08601e04326c79dfdd32d625aee71d232d685c3'
PARQUET_SHA='5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91'
def sha(file): return hashlib.sha256(file.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(); p.add_argument('model',type=Path); p.add_argument('parquet',type=Path); p.add_argument('out',type=Path); a=p.parse_args()
    assert sha(a.parquet)==PARQUET_SHA
    tok=a.model/'tokenizer.json'
    text='\n\n'.join(pq.read_table(a.parquet,columns=['text'])['text'].to_pylist())
    ids=Tokenizer.from_file(str(tok)).encode(text,add_special_tokens=False).ids
    ranks=a.model/'tiktoken.model'
    assert sha(ranks)=='0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315'
    cls=next(t for t in ast.parse((a.model/'tokenization_qwen4.py').read_text()).body if isinstance(t,ast.ClassDef) and t.name=='Qwen4Tokenizer')
    pat=next(ast.literal_eval(n.value) for n in cls.body if isinstance(n,ast.Assign) and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str) and r'\p{L}' in n.value.value)
    rank={base64.b64decode(w):int(i) for line in ranks.read_bytes().splitlines() for w,i in [line.split()]}
    official=tiktoken.Encoding(name='official-qwen4',pat_str=pat,mergeable_ranks=rank,special_tokens={})
    assert ids==official.encode_ordinary(text), 'Tokenizer disagrees with official BPE on the test corpus'
    assert len(ids)>=32*2048
    a.out.mkdir(exist_ok=True,parents=True)
    file=a.out/'blocks.npy';np.save(file,np.array(ids[:32*2048],dtype='<i4').reshape(32,2048))
    info=dict(dataset='Salesforce/wikitext',revision=REV,subset='wikitext-2-raw-v1',split='test',parquet_sha256=PARQUET_SHA,tokenizer_sha256=sha(tok),stream_tokens=len(ids),separator='\n\n',blocks_sha256=sha(file),block_selection='first 32 consecutive nonoverlapping blocks, no BOS or chat template',targets_zero_based=[1024,2047],predictions_zero_based=[1023,2046])
    (a.out/'inputs.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info))
if __name__=='__main__':main()
