import time,os,json,random,pathlib,argparse
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from logic import prompt
def load(base,ad=None):
 tok=AutoTokenizer.from_pretrained(base,padding_side='left')
 model=AutoModelForCausalLM.from_pretrained(base,dtype=torch.bfloat16,attn_implementation='sdpa',device_map='cuda')
 chain=[]
 while ad:
  assert ad not in chain
  chain.append(ad)
  ad=json.load(open(pathlib.Path(ad)/'recipe.json'))['ad']
 for layer in chain[::-1]:
  from peft import PeftModel
  model=PeftModel.from_pretrained(model,layer).merge_and_unload()
 return model.eval(),tok
def wrap(t,e):
 return t.apply_chat_template(prompt(e),tokenize=False,add_generation_prompt=True,enable_thinking=False)
@torch.inference_mode()
def run(m,t,ds,out,n,k=1,batch=80,temp=0,seed=721,limit=512,offset=0):
 torch.manual_seed(seed);p=pathlib.Path(out);p.parent.mkdir(parents=True,exist_ok=True)
 rows=json.load(open('data/'+ds+'.json'))[offset:offset+n]
 seen=set()
 if p.exists():
  with open(p,'rb+') as f:
   while True:
    a=f.tell();line=f.readline()
    if not line:break
    if not line.endswith(b'\n'):f.seek(a);f.truncate();break
    v=json.loads(line);seen.add((v['id'],v['j']))
 work=[(wrap(t,e),e['id'],j) for e in rows for j in range(k) if (e['id'],j) not in seen]
 work.sort(key=lambda a:len(a[0]))
 start=time.time();count=0
 with open(p,'a') as h:
  for i in range(0,len(work),batch):
   pack=work[i:i+batch];x=t([v[0] for v in pack],return_tensors='pt',padding=True).to('cuda')
   z=m.generate(**x,max_new_tokens=limit,do_sample=temp>0,temperature=temp or 1.,top_p=.95 if temp else 1.,top_k=0 if temp else 50,pad_token_id=t.pad_token_id,use_cache=True)
   tails=z[:,x.input_ids.shape[1]:].cpu()
   for (_,rid,j),ids,text in zip(pack,tails,t.batch_decode(tails,skip_special_tokens=True)):
    length=int((ids!=t.pad_token_id).sum());count+=length
    print(json.dumps(dict(id=rid,j=j,text=text,length=length,truncated=length>=limit and ids[-1].item()!=t.eos_token_id)),file=h)
   h.flush()
   print(out,i+len(pack),'/',len(work),'sec',round(time.time()-start,1),'tokens/s',round(count/(time.time()-start)),'peakGB',round(torch.cuda.max_memory_allocated()/1e9,1),flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser()
 for key,default in dict(base='models/Qwen3-1.7B',ad='',ds='dev',out='runs/dev.jsonl',n=60,k=1,batch=64,temp=0.,seed=721,limit=512,offset=0).items():a.add_argument('--'+key,default=default,type=type(default))
 args=vars(a.parse_args());run(*load(args.pop('base'),args.pop('ad')),**args)
