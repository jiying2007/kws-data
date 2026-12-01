"""Register ordinary English development controls without opening a synthesizer."""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "auxiliary-c"
BASE = ROOT / "repo/research/final-ipa-sources"
SEED = "ordinary-english-C-7158-v1"
ES = {"ae":"a","ah":"V","ay":"aI","eh":"E","ey":"eI","ih":"I","iy":"i:","ng":"N","ow":"oU","r":"r","uw":"u:"}
IPA = {"ae":"æ","ah":"ʌ","ay":"aɪ","eh":"ɛ","ey":"eɪ","ih":"ɪ","iy":"i","ng":"ŋ","ow":"oʊ","r":"ɹ","uw":"u"}
AXES = {
    "v_b": ["vat/bat", "veil/bail", "very/berry"],
    "s_z": ["ice/eyes", "loose/lose", "lacy/lazy"],
    "m_n": ["met/net", "mice/nice", "sum/sun"],
    "i_eh": ["feed/fed", "feel/fell", "seat/set"],
    "r_m": ["road/mode", "roast/most", "rope/mope"],
    "suffix": ["bear/bearing", "rose/roses", "ice/icing"],
}
CARRIERS = ["say {} twice", "{} came next"]
def read(p):
    return json.loads(p.read_bytes())
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def fixed(path, obj):
    data = (json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode()
    if path.exists():
        assert path.read_bytes()==data
    else:
        path.write_bytes(data)
def uid(*parts):
    return hashlib.sha256('|'.join((SEED,*map(str,parts))).encode()).hexdigest()[:32]
def make():
    OUT.mkdir(mode=0o700,exist_ok=True)
    history=ROOT/'backup/post-B-exclusion-pcm.json'
    assert digest(history)=='2c8241b6def8a8bea36f148271731c5ad5d99602110fba450f59838dd9b1fd8d' and len(set(read(history)))==7158
    lexfile=ROOT/'contingency/auxiliary-explicit-inputs-v2.json'
    assert digest(lexfile)=='0fdff4359ff1e6d8016316dbc00b32786c9ca9d745f7945a9c7acba184afd7c0'
    words={}
    for word,entry in read(lexfile)['rows'].items():
        cmu=entry['cmu']
        words[word]=dict(cmu=cmu,kokoro=entry['kokoro_explicit'],
                         espeak=[("'" if p.endswith("1") else "")+ES.get(p.rstrip("01"),p.rstrip("01")) for p in cmu],
                         ipa=[IPA.get(p.rstrip("01"),p.rstrip("01")) for p in cmu])
    sources=[]
    for inv in ('inventory.json','iteration2/inventory.json','iteration3/inventory.json'):
        for r in read(BASE/inv)['sources']:
            if r['role']=='scorer_calibration':
                sources.append({k:r[k] for k in ('voice','voice_family','engine','asset_sha256','asset_path')})
    kp=read(ROOT/'backup/training-reserve.json')
    for v,p in kp['style_sha256'].items():
        sources.append(dict(voice=v,voice_family='kokoro:'+v,engine='kokoro-82m-v1-quantized',asset_sha256=p,asset_path=v+'.bin'))
    sources.sort(key=lambda s:s['voice_family'])
    assert Counter(s['engine'] for s in sources)=={'espeak-ng-formant':9,'flite-clustergen':9,'kokoro-82m-v1-quantized':4}
    prohibited={r['source_parent'] for n in ('iteration4','iteration4b') for r in read(BASE/n/'inventory.json')['sources']}
    provisional=read(ROOT/'contingency/provisional-parents.json')
    sjson=json.dumps(provisional)
    assert all(s['voice_family'] not in prohibited and ('"'+s['voice_family']+'"') not in sjson for s in sources)
    cells=[]
    for vi,source in enumerate(sources):
        pi=0
        for axis,pairs in AXES.items():
            for pair in pairs:
                carrier=CARRIERS[(vi+pi)%2]
                left,right=pair.split('/')
                ids=uid('pair',source['voice_family'],pair)
                for side,word in [('left',left),('right',right)]:
                    other=right if word==left else left
                    cmu=words[word]['cmu'];opp=words[other]['cmu']
                    if axis=='suffix':
                        j=min(len(cmu),len(opp)); assert cmu[:j]==opp[:j]
                        end=len(cmu)
                    else:
                        diff=[i for i,(a,b) in enumerate(zip(cmu,opp)) if a!=b]
                        assert len(cmu)==len(opp) and len(diff)==1
                        j=diff[0];end=j+1
                    cells.append(dict(id=uid('row',source['voice_family'],pair,side),pair_id=ids,pair=pair,axis=axis,
                        word=word,side=side,carrier=carrier,phrase=carrier.format(word),engine=source['engine'],
                        voice_family=source['voice_family'],voice=source['voice'],seed=int(ids[:7],16),
                        target_phone_begin=j,target_phone_end=end))
                pi+=1
    cells.sort(key=lambda x:x['id'])
    assert len({r['id'] for r in cells})==792 and len({r['pair_id'] for r in cells})==396
    assert set(Counter(x['carrier'] for x in cells).values())=={396}
    design=OUT/'design.json';fixed(design,cells)
    inventory=read(BASE/'inventory.json')
    reg=dict(schema='kws-ordinary-segment-development-precommit-v1',role='ordinary synthetic English phoneme supervision, development only',
        g1_authority=False,kws_training_authority=False,holdout_status='existing supervised development source parents only',
        historical_pcm_count=7158,historical_pcm_sha256=digest(history),seed=SEED,axes=AXES,carriers=CARRIERS,lexicon=words,sources=sources,
        source_ledger_sha256=digest(ROOT/'backup/source-parent-only.json'),rights={
            'classical':read(BASE/'iteration4/inventory.json')['attribution'],'kokoro':kp['rights']},
        engines={'procedural':{key:inventory['engines'][key] for key in ('flite-clustergen','espeak-ng-formant')},'kokoro_model_sha256':kp['model_sha256'],'tokenizer_sha256':kp['tokenizer_sha256'],
                 'kokoro_duration_predictor_sha256':digest(ROOT/'backup/duration-predictor.onnx')},
        source_parameters={'espeak-ng-formant':{'rate_wpm':181},'flite-clustergen':{'duration_stretch':0.97},
                           'kokoro-82m-v1-quantized':{'speed':1.0,'style_row':32,'duration_unit_ms':25}},
        same_pair_controls=['voice parameters','speaking rate','carrier','source RNG seed','Kokoro style row'],
        assignment='Sort sources by voice_family, use the six axes in v_b,s_z,m_n,i_eh,r_m,suffix order and listed pair order. For zero-based source and pair indices vi,pi select carrier[(vi+pi)%2].',
        id_rule='First 32 hex chars of SHA256(UTF8(seed | row | voice_family | slash-separated-pair | side)) with literal | delimiters and no surrounding whitespace. Pair ID similarly uses seed | pair | voice_family | slash-separated-pair. RNG seed is the integer encoded by its first seven hex digits.',
        rows=792,paired_conditions=396,parents=22,distinct_ordinary_words=35,carrier_words=4,anon_id_sha256=hashlib.sha256(json.dumps(sorted(x['id'] for x in cells),separators=(',',':')).encode()).hexdigest(),
        design_file_sha256=digest(design),plan_script_sha256=digest(Path(__file__)),base_input_lexicon_sha256=digest(lexfile),
        output_sample_rate=16000,draws_per_row=1,source_validation='Native segment and stress or duration witness. Retain raw native signal and trace, audit prior and within-study PCM equality, align the measured contrast inside the target word. For absent short suffix record its end boundary.',
        observation='Frozen XLSR observation, development only. No formal C enrollment; no access to B blind acoustic outcomes.')
    fixed(OUT/'registration.json',reg)
    print(digest(OUT/'registration.json'),digest(design))
if __name__=='__main__':
    make()
