"""Fetch and verify only pinned public model assets, without opening audio."""
import concurrent.futures,hashlib,json,os,sys,urllib.request
from pathlib import Path
r=Path(__file__).resolve().parents[2]/'automation';sys.path.insert(0,str(r))
import english_voxcpm_v7_observe as old
import english_qwen_asr_real_once as q
import english_parakeet_real_once as p
import english_whisper_real_once as w
import english_kokoro_context32_mask_observe as n
target=Path(sys.argv[1]).resolve();target.mkdir(exist_ok=True)
jobs=[]
for provider in old.PROVIDERS:
 d=target/provider;d.mkdir(exist_ok=True)
 (d/'model').mkdir(exist_ok=True) if provider=='qwen' else None
 for k,h in old._asset_expectations(provider).items():
  if provider=='qwen': url='https://huggingface.co/'+q.MODEL+'/resolve/'+q.REV+'/'+k.removeprefix('model/')+'?download=true'
  if provider=='whisper':url=w.MODEL_URL
  if provider=='phoneme':url='https://huggingface.co/'+n.OBSERVERS[provider]['model_id']+'/resolve/'+n.OBSERVERS[provider]['model_revision']+'/'+k+'?download=true'
  if provider=='parakeet':
   if k==p.RUNTIME_FILE:continue
   url='https://huggingface.co/'+p.MODEL+'/resolve/'+p.MODEL_COMMIT+'/'+k+'?download=true'
  jobs.append((provider,k,url,h))
def fetch(item):
 provider,k,url,pin=item
 path=target/provider/k
 if path.exists() and hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==pin['sha256']:return
 tmp=path.with_suffix(path.suffix+'.partial')
 req=urllib.request.Request(url,headers={'User-Agent':'pinned-synthetic-kws-v7'})
 with urllib.request.urlopen(req,timeout=120) as result,tmp.open('wb') as f:
  for chunk in iter(lambda:result.read(1024*1024),b''):f.write(chunk)
 h=hashlib.file_digest(tmp.open('rb'),'sha256').hexdigest()
 if h!=pin['sha256'] or tmp.stat().st_size!=pin.get('bytes',tmp.stat().st_size):raise ValueError((k,h,tmp.stat().st_size,pin))
 tmp.rename(path);print(provider,k,path.stat().st_size,flush=True)
def unpack():
 if not (target/'parakeet'/p.RUNTIME_FILE).exists():
  b,_=p.verify_runtime(target/'parakeet')
  print('native executable',b,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
 fs=[pool.submit(unpack)]+[pool.submit(fetch,i) for i in jobs]
 for f in concurrent.futures.as_completed(fs):
  f.result()
