"""One-pass sequence-weighted LoRA SFT. Per-world weights sum to one across sampled strings."""
import os,time,json,math,random,sys,pathlib,shutil
import torch
from peft import LoraConfig,get_peft_model
from generate import load,wrap
from logic import target
def fit(rows,out,base='models/Qwen3-1.7B',ad='',epochs=1,lr=.0001,seed=42,bs=8,rank=16):
 torch.manual_seed(seed);r=random.Random(seed)
 model,t=load(base,ad)
 model.config.use_cache=False
 net=get_peft_model(model,LoraConfig(r=rank,lora_alpha=rank*2,lora_dropout=0.,bias='none',task_type='CAUSAL_LM',target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
 net.train();net.print_trainable_parameters()
 opt=torch.optim.AdamW([a for a in net.parameters() if a.requires_grad],lr=lr,fused=True,weight_decay=0.01)
 data=[]
 for e,txt,w in rows:
  pre=t.encode(wrap(t,e),add_special_tokens=False)
  comp=t.encode(txt,add_special_tokens=False)+[t.eos_token_id]
  data.append((pre+comp,len(pre),w))
 steps=math.ceil(len(data)/bs)*epochs
 step=0;start=time.time()
 for epoch in range(epochs):
  r.shuffle(data)
  for off in range(0,len(data),bs):
   d=data[off:off+bs];L=max(len(a) for a,_,_ in d)
   ids=torch.tensor([a+[t.pad_token_id]*(L-len(a)) for a,_,_ in d],device='cuda')
   b=torch.arange(L,device='cuda')[None,:]
   mask=b<torch.tensor([len(a) for a,_,_ in d],device='cuda')[:,None]
   act=(mask & (b>=torch.tensor([i for _,i,_ in d],device='cuda')[:,None]))
   # Right padding only. Causal attention cannot see any padding in the scored positions.
   h=net.get_base_model().model(input_ids=ids[:,:-1],use_cache=False).last_hidden_state
   pos=act[:,1:]
   z=net.get_base_model().lm_head(h[pos])
   token_loss=torch.nn.functional.cross_entropy(z.float(),ids[:,1:][pos],reduction='none')
   w=torch.tensor([w for _,_,w in d],device='cuda')/pos.sum(1)
   loss=(token_loss*w[:,None].expand_as(pos)[pos]).sum()/len(d)
   if not torch.isfinite(loss):raise ValueError('Loss nonfinite')
   loss.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
   opt.param_groups[0]['lr']=lr*min(1,(step+1)/max(1,steps*.05))*(1-.80*step/steps)
   opt.step();opt.zero_grad(set_to_none=True);step+=1
   if step==1 or step%10==0 or step==steps:print(json.dumps(dict(step=step,total=steps,loss=round(loss.item(),4),norm=round(grad.item(),4),seconds=round(time.time()-start,2),peakGB=round(torch.cuda.max_memory_allocated()/1e9,1))),flush=True)
   del z,h,token_loss,loss
 d=pathlib.Path(out+'.tmp');net.save_pretrained(d)
 (d/'recipe.json').write_text(json.dumps(dict(base=base,ad=ad,epochs=epochs,lr=lr,seed=seed,bs=bs,rank=rank,n=len(rows),steps=steps)))
 d.rename(out)
if __name__=='__main__':
 import argparse
 a=argparse.ArgumentParser()
 for key,val in dict(ds='train',n=48,out='runs/warm',epochs=4,base='models/Qwen3-1.7B',lr=.0002,seed=42,bs=8,rank=16,ad='',file='').items():a.add_argument('--'+key,default=val,type=type(val))
 args=vars(a.parse_args());tr=json.load(open('data/'+args.pop('ds')+'.json'));idx={e['id']:e for e in tr}
 f=args.pop('file');n=args.pop('n')
 rows=[(idx[v['id']],v['text'],v.get('w',1.)) for v in json.load(open(f))] if f else [(e,target(e),1.) for e in tr[:n]]
 fit(rows,**args)
