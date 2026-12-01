"""Verify the public matrix, or project private sealed captures into safe booleans."""
import argparse
import array
import hashlib
import itertools
import json
from pathlib import Path
import re
import sys
import wave

PROVIDERS=('qwen','whisper','parakeet','phoneme')
WORDS=('M','V')
TEXT={'M':'hey mero','V':'hey vosen'}
CELLS=('M','M_i','M_n','V','V_b','V_z')
NEAR={'M':('M_i','M_n'),'V':('V_b','V_z')}
ENGINES={'espeakng':('en-us+f3','en-us+m3'),'kokoro':('blend13','blend31')}
HERE=Path(__file__).resolve().parent


def check(test,msg):
    if not test: raise ValueError(msg)


def read(p): return json.loads(p.read_bytes())


def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def put(p,v):
    with p.open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2,sort_keys=True);f.write('\n')


def norm(text):return re.sub(r'[^a-z0-9]+',' ',text.lower()).strip()


def phone(text):return ''.join(text).translate(str.maketrans({'ˈ':'','ˌ':'','/':'','.':'',' ':'','ɹ':'r'}))


def summary(rows):
    check(len(rows)==24 and len({x['id'] for x in rows})==24 and len({x['pcm_sha256'] for x in rows})==24,'distinct denominators')
    found={(x['engine'],x['style'],x['cell']) for x in rows}
    check(found=={(e,s,c) for e,ss in ENGINES.items() for s in ss for c in CELLS},'complete design')
    for x in rows:
        check(re.fullmatch('[0-9a-f]{32}',x['id']) and re.fullmatch('[0-9a-f]{64}',x['pcm_sha256']) and
              all(type(x['hits'][p][w]) is bool for p in PROVIDERS for w in WORDS),'per-input result types')
    for p in PROVIDERS:
        pins=[x['capture_sha256'][p] for x in rows]
        check(len(set(pins))==len(rows) and all(re.fullmatch('[a-f0-9]{64}',pin) for pin in pins),p+' unique native captures')
    def is_hit(x,w):return all(x['hits'][p][w] for p in PROVIDERS)
    result={}
    for w in WORDS:
        other='V' if w=='M' else 'M'
        def count(pool):return sum(is_hit(x,w) for x in pool)
        pos=[x for x in rows if x['cell']==w]
        hard=[x for x in rows if x['cell'] in NEAR[w]]
        cross=[x for x in rows if x['cell']==other]
        engines={e:count([x for x in pos if x['engine']==e]) for e in ENGINES}
        result[w]={'positive':{'supported':count(pos),'n':len(pos),'by_engine':engines,
            'by_observer':{p:sum(x['hits'][p][w] for x in pos) for p in PROVIDERS},
            'three_asr':sum(all(x['hits'][p][w] for p in PROVIDERS[:3]) for x in pos)},
            'own_near_false':{'supported':count(hard),'n':len(hard),
                'per_cell':{c:count([x for x in hard if x['cell']==c]) for c in NEAR[w]}},
            'opposite_word_false':{'supported':count(cross),'n':len(cross)},
            'gate_passed':count(pos)>=3 and all(engines.values()) and count(hard)==0 and count(cross)==0}
    per_cell={engine:{cell:{'matches':sum(r['requested_segments'] for r in rows if r['engine']==engine and r['cell']==cell),'n':len(ENGINES[engine])} for cell in CELLS} for engine in ENGINES}
    observations=sum(len(r['capture_sha256']) for r in rows)
    return {'independent_waveforms':len(rows),'native_attempts':observations,'native_returns':observations,'persisted_captures':observations,
            'requested_segment_support_by_engine_and_cell':per_cell,
            'candidates':result,'decision':'PASS' if all(r['gate_passed'] for r in result.values()) else 'STAGE_A_NOT_PASSED',
            'training_permitted':False,'product_promotion_permitted':False}


def project(root,public):
    manifest=root/'controls/blind/manifest.json'
    records=read(manifest)['rows']
    obs=root/'observations'
    seals={}
    for p in PROVIDERS:
        seals[p]=read(obs/p/'sealed.json')['rows']
        check([r['id'] for r in seals[p]]==[r['id'] for r in records],p+' sealed ordering')
        pre=read(obs/p/'preflight.json')
        check(pre['manifest']==digest(manifest) and pre['network_connect_denied'] and pre['rows']==24,'sealed identity')
        check(all(len(list((obs/p).glob('*.'+typ+'.json')))==24 for typ in ('started','returned','capture')),p+' missing calls')
    # The unblinder opens the intent mapping only after all four seals exist.
    mapping=read(root/'controls/mapping.json')
    plan=read(HERE/'protocol.json')
    intended={c['id']:phone(c['ipa']) for c in plan['cells']}
    vocab={v:k for k,v in read(root/'weights/phoneme/vocab.json').items()}
    rows=[]
    for i,r in enumerate(records):
        u=r['id']; eng,style,cell=mapping['mapping'][u]; by={};pins={}
        audio=manifest.parent/(u+'.wav')
        check(digest(audio)==r['wav_sha256'],'source WAV changed')
        with wave.open(str(audio),'rb') as f: pcm=f.readframes(f.getnframes())
        check(hashlib.sha256(pcm).hexdigest()==r['pcm_sha256'],'source PCM changed')
        for p in PROVIDERS:
            d=obs/p;cap=d/(u+'.capture.json');out=read(cap);pins[p]=digest(cap)
            check(seals[p][i]=={'id':u,'input':r['pcm_sha256'],'capture':pins[p]},p+' seal mismatch')
            check(read(d/(u+'.started.json'))=={'input':r['pcm_sha256'],'attempts':1} and
                  read(d/(u+'.returned.json'))=={'input':r['pcm_sha256'],'native_return':True} and out['input']==r['pcm_sha256'],p+' ledger mismatch')
            if p=='phoneme':
                logits=d/(u+'.f32')
                check(digest(logits)==out['logits_sha256'],'raw logits SHA')
                v=array.array('f');v.frombytes(logits.read_bytes())
                if sys.byteorder!='little':v.byteswap()
                k=len(vocab);check(len(v)%k==0,'logit geometry')
                frames=[max(range(k),key=lambda j:v[off+j]) for off in range(0,len(v),k)]
                check(frames==out['frame_ids'],'argmax readback')
                tokens=[vocab[j] for j,_ in itertools.groupby(frames) if j not in {0,1,2,3}]
                check(tokens==out['tokens'],'CTC readback')
                decoded=phone(tokens);by[p]={w:decoded==intended[w] for w in WORDS}
                requested_segments=decoded==intended[cell]
            else:
                decoded=norm(out['transcript']);by[p]={w:decoded==TEXT[w] for w in WORDS}
        rows.append({'id':u,'pcm_sha256':r['pcm_sha256'],'wav_sha256':r['wav_sha256'],'samples':r['samples'],
            'engine':eng,'style':style,'cell':cell,'hits':by,'requested_segments':requested_segments,'capture_sha256':pins})
    public.mkdir(exist_ok=False)
    put(public/'rows.json',{'schema':1,'rows':rows,'registration':mapping['registration'],'blind_manifest_sha256':digest(manifest),
        'manifest_by_observer':{p:{'seal_sha256':digest(obs/p/'sealed.json'),'preflight_sha256':digest(obs/p/'preflight.json'),
                                   'model_lock_sha256':digest(obs/p/'model-lock.json')} for p in PROVIDERS}})
    put(public/'result.json',{'rows_file_sha256':digest(public/'rows.json'),**summary(rows)})


def main():
    a=argparse.ArgumentParser();subs=a.add_subparsers(dest='mode',required=True)
    p=subs.add_parser('project');p.add_argument('root',type=Path);p.add_argument('public',type=Path)
    p=subs.add_parser('verify');p.add_argument('public',type=Path)
    args=a.parse_args()
    if args.mode=='project':project(args.root,args.public)
    rows=args.public/'rows.json';actual=read(args.public/'result.json')
    expected={'rows_file_sha256':digest(rows),**summary(read(rows)['rows'])}
    check(actual==expected,'result differs from public per-item signals')
    print(json.dumps(actual,sort_keys=True))
if __name__=='__main__':main()
