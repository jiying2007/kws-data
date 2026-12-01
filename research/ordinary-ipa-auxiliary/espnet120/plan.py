"""Plan 120 new explicit-ARPAbet synthetic utterances from the spent default ESPnet development parent."""
import hashlib,hmac,json,secrets
from collections import Counter
from pathlib import Path
from auxiliary_plan import ROOT,read,digest,fixed
from fallback import FAST,FPH,F_REV,F_PIN,fastphones
OUT=ROOT/'espnet-aux120'
HIST=ROOT/'auxiliary-c-v2/post-aux-history.json'
SEED='espnet-default-new-aux120-after8032'
PAIRS={
'v_b':[('van','V AE1 N','ban','B AE1 N'),('vent','V EH1 N T','bent','B EH1 N T'),('veer','V IH1 R','beer','B IH1 R')],
's_z':[('bus','B AH1 S','buzz','B AH1 Z'),('face','F EY1 S','phase','F EY1 Z'),('fussy','F AH1 S IY0','fuzzy','F AH1 Z IY0')],
'm_n':[('seam','S IY1 M','scene','S IY1 N'),('came','K EY1 M','cane','K EY1 N'),('foam','F OW1 M','phone','F OW1 N')],
'i_eh':[('teen','T IY1 N','ten','T EH1 N'),('steep','S T IY1 P','step','S T EH1 P'),('cheek','CH IY1 K','check','CH EH1 K')],
'r_m':[('rind','R AY1 N D','mind','M AY1 N D'),('right','R AY1 T','might','M AY1 T'),('rash','R AE1 SH','mash','M AE1 SH')],
'suffix':[('ring','R IH1 NG','ringing','R IH1 NG IH0 NG'),('dish','D IH1 SH','dishes','D IH1 SH IH0 Z'),('pass','P AE1 S','passing','P AE1 S IH0 NG')]}
WORDS={'i':'AY1','heard':'HH ER1 D','today':'T AH0 D EY1','please':'P L IY1 Z','repeat':'R IH0 P IY1 T',
'hey':'HH EY1','mer':'M EH1 R','vos':'V OW1 S','stack':'S T AE1 K','crates':'K R EY1 T S','soft':'S AO1 F T','wind':'W IH1 N D','blew':'B L UW1'}
NAMES={'MERO':'mero','MIRO':'miro','NERO':'nero','MEMO':'memo','VOSEN':'vosen','BOSEN_S':'bosen','VOZEN':'vozen','BOSEN_Z':'bozen'}
SPEEDS=(.65,.90,1.29,1.49)
CARRIERS=('i heard {} today','please repeat {}')
def uid(*parts):return hmac.new((OUT/'opaque.key').read_bytes(),'|'.join([SEED,*map(str,parts)]).encode(),hashlib.sha256).hexdigest()[:32]
def prepare():
 OUT.mkdir(mode=0o700,exist_ok=True)
 key=OUT/'opaque.key'
 if not key.exists():
    with key.open('xb') as f:f.write(secrets.token_bytes(32))
    key.chmod(0o600)
 voc=read(FAST/'vocab.json');assert digest(FAST/'pytorch_model.bin')==F_PIN
 assert digest(HIST)=='13e0a8978c5e258feaafebde4281ac661577f7bc218cd127cea2bf3cdb8163c0' and len(set(read(HIST)))==8032
 lex=WORDS.copy();lex.update({word:FPH[cls] for cls,word in NAMES.items()});rows=[]
 for ax,examples in PAIRS.items():
    for a,pa,b,pb in examples:
        lex.update({a:pa,b:pb});pair=a+'/'+b;p1=pa.split();p2=pb.split()
        if ax=='suffix':lo=min(len(p1),len(p2));assert p2[:lo]==p1
        else:
            diff=[i for i,(p,q) in enumerate(zip(p1,p2)) if p!=q];assert len(p1)==len(p2) and len(diff)==1;lo=diff[0]
        for carrier in CARRIERS:
            gid=uid('pair',pair,carrier)
            for side,word,phones in [('left',a,p1),('right',b,p2)]:
                rows.append(dict(id=uid('ordinary',gid,side),role='ordinary-pair',pair_id=gid,pair=pair,axis=ax,side=side,word=word,carrier=carrier,
                    phrase=carrier.format(word),duration_multiplier=1.0,target_word_phone_begin=lo,target_word_phone_end=len(phones) if ax=='suffix' else lo+1))
 for i,speed in enumerate(SPEEDS):
    tasks={**{c:'hey '+w for c,w in NAMES.items()},'HEY':'hey','PARTIAL':'hey '+('mer' if i%2==0 else 'vos'),'OPEN_HEY':'hey stack crates','OPEN_PLAIN':'soft wind blew'}
    for c,phrase in tasks.items():
        rows.append(dict(id=uid('full',speed,c),role='eight-names-and-open',label=c,phrase=phrase,duration_multiplier=speed))
 for r in rows:
    words=r['phrase'].split();tokens=[p for w in words for p in lex[w].split()]
    native=fastphones(' '.join(tokens),voc);r.update(native)
    r['sentence_words']=words;r['word_token_counts']=[len(lex[w].split()) for w in words]
    r['input_signature_sha256']=hashlib.sha256(json.dumps([r['input_ids'],r['duration_multiplier']],separators=(',',':')).encode()).hexdigest()
    assert max(r['input_ids'])<78 and min(r['input_ids'])>1
 rows.sort(key=lambda r:r['id'])
 assert Counter(r['role'] for r in rows)=={'ordinary-pair':72,'eight-names-and-open':48}
 assert len({r['id'] for r in rows})==len({r['input_signature_sha256'] for r in rows})==120
 assert set(SPEEDS).isdisjoint((.83,1.,1.18)) and len({w for ps in PAIRS.values() for a,_,b,_ in ps for w in (a,b)})==36
 fixed(OUT/'design.json',rows)
 grammar={'HEY':['heɪ'],'PARTIAL':['heɪmɛr','heɪvoʊs'],'OPEN_HEY':['heɪstækkr eɪts'.replace(' ','')],'OPEN_PLAIN':['sɔftwɪndblu']}
 fixed(OUT/'open-phones.json',grammar)
 reg=dict(schema='new-ESPnet-default-explicit-ARPAbet-auxiliary-120',role='Additional fourth-generator synthetic development or post-freeze external diagnostic. No use in current C/B model selection. No G1 or wake-word training authority.',
     source_parent='espnet-fastspeech2conformer:default',source_parents=1,model_revision=F_REV,model_sha256=F_PIN,source_plan_code_sha256=digest(Path(__file__)),
     source='espnet/fastspeech2_conformer_with_hifigan',rights='Apache-2.0 fixed model card',card_sha256=digest(FAST/'README.md'),
     source_model_config_sha256=digest(FAST/'config.json'),native_tokenizer_sha256=digest(FAST/'vocab.json'),model_interface_readback_sha256=digest(ROOT/'contingency/espnet-aux-readiness.json'),
     model_interface='Direct 78-entry stress-bearing ARPAbet vocabulary with period and EOS. Default fixed speaker, no speaker id or external embeddings. Objective receives waveform, duration_outputs, pitch_outputs and energy_outputs in one original forward. Effective native duration is torch.round(raw * duration_multiplier).long(), 256 native samples per duration frame at 22,050 Hz; zero durations are retained.',
     reference_checkpoint='Earlier once-used diagnostic ESPnet36 excluded entirely from development, fitting, features and tuning. Only the same released model and its standard native dictionary are used. One default parent is counted once, never as new independent people.',
     history_count=8032,history_pcm_sha256=digest(HIST),source_seed=SEED,anonymous_id_hmac_key_sha256=digest(key),draws_each=1,rows=120,ordinary_minimal_pair_utterances=72,ordinary_lexical_pairs=18,ordinary_base_words=36,ordinary_carriers=CARRIERS,axes=PAIRS,
     complete_name_or_open_rows=48,canonical_name_cases=32,open_cases=16,new_native_duration_multipliers=SPEEDS,
     old_native_duration_multipliers_excluded_for_complete_names=[.83,1.,1.18],
     source_failure='Each source engine forward is attempted exactly once. Preserve all raw returns; no replacement or redraw of missing, invalid or duplicated PCM. Normalize once; exclude all 8032 prior and all within-population identical PCM.',
     shared_open_dictionary_sha256=digest(OUT/'open-phones.json'),normalized_rate=16000,native_rate=22050,private_design_raw_sha256=digest(OUT/'design.json'),
     anonymous_id_sha256=hashlib.sha256(json.dumps(sorted(r['id'] for r in rows),separators=(',',':')).encode()).hexdigest())
 fixed(OUT/'registration.json',reg)
 print(digest(OUT/'registration.json'),digest(OUT/'design.json'))
if __name__=='__main__':prepare()
