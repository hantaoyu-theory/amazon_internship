import json, concurrent.futures, requests, pathlib, sys, time, hashlib
model=sys.argv[1]; folder=pathlib.Path('models',model.split('/')[-1]);folder.mkdir(exist_ok=True, parents=True)
rev=json.load(open('revisions.json')).get(model,'main')
meta=requests.get('https://huggingface.co/api/models/'+model+'/revision/'+rev+'?blobs=true',timeout=25).json()
(folder/'revision.json').write_text(json.dumps(meta))
def fetch(f):
 name=f['rfilename']
 if name not in ('tokenizer.json','tokenizer_config.json','vocab.json','merges.txt','config.json','generation_config.json','model.safetensors.index.json','LICENSE') and not name.endswith('.safetensors'):return
 path=folder/name
 if path.exists() and path.stat().st_size==f['size']:return
 for i in range(5):
  try:
   url='https://huggingface.co/'+model+'/resolve/'+meta['sha']+'/'+name
   print('fetch',name, f['size'],flush=True)
   with requests.get(url,stream=True,timeout=80) as r:
    r.raise_for_status()
    h=hashlib.sha256()
    with open(str(path)+'.tmp','wb') as out:
     for b in r.iter_content(2**20):out.write(b);h.update(b)
   assert pathlib.Path(str(path)+'.tmp').stat().st_size==f['size']
   if f.get('lfs'):assert h.hexdigest()==f['lfs']['sha256']
   pathlib.Path(str(path)+'.tmp').replace(path);print('ok',name,flush=True);return
  except Exception as e:print(str(e)[:120],flush=True);time.sleep(3*(1+i))
 raise RuntimeError(name)
with concurrent.futures.ThreadPoolExecutor(5) as p:list(p.map(fetch,meta['siblings']))
