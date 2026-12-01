"""Prepare or run one independent Pico source challenge without accessing formal-batch labels."""
import argparse,hashlib,json,os,secrets,subprocess,wave
from pathlib import Path
from auxiliary_plan import ROOT,read,digest,fixed
from fallback import save
R=ROOT/'pico-c';B=ROOT/'backup-official';P=B/'pico';LING=P/'oldbinfiles'
RES=[LING/'en-US_ta.bin',LING/'en-US_lh0_sg.bin']
HISTORY=ROOT/'auxiliary-c-v2/post-aux-history.json'
NAMED={'MERO':'mero','MIRO':'miro','NERO':'nero','MEMO':'memo','VOSEN':'vosen','BOSEN_S':'bosen','VOZEN':'vozen','BOSEN_Z':'bozen'}
LEX={'hey':'h e_I','mero':'m E r\\ o_U','miro':'m i: r\\ o_U','nero':'n E r\\ o_U','memo':'m E m o_U','vosen':'v o_U s @ n','bosen':'b o_U s @ n','vozen':'v o_U z @ n','bozen':'b o_U z @ n','mer':'m E r\\','vos':'v o_U s','pack':'p { k','bags':'b { g z','cats':'k { t s','run':'r\\ V n','fast':'f { s t'}
IPA={'e_I':'eɪ','E':'ɛ','r\\':'ɹ','o_U':'oʊ','i:':'i','@':'ə','{':'æ','V':'ʌ'}
def canonical(rows):return hashlib.sha256(json.dumps(rows,separators=(',',':'),sort_keys=True).encode()).hexdigest()
def run(args):return subprocess.run(args,check=True,text=True,stdout=subprocess.PIPE).stdout
def controls():
 return {'HEY':['hey'],'PARTIAL':['hey mer','hey vos'],'OPEN_HEY':['hey pack bags'],'OPEN_PLAIN':['cats run fast']}
def preflight():
 assert digest(HISTORY)=='13e0a8978c5e258feaafebde4281ac661577f7bc218cd127cea2bf3cdb8163c0' and len(set(read(HISTORY)))==8032
 assets=read(B/'pico-verification.json')
 for f in RES:assert digest(f)==next(a['sha256'] for a in assets if a['name']==f.name)
 mode=run([R/'native','check',*RES])
 assert mode.splitlines()==['RESOURCE\ten-US_ta_1.1.0.0-0-2','RESOURCE\ten-US_lh0_sg_1.1.0.0-0-2','PAUSE\t87','EXIT\t0']
 def convert(strings):
    out=run([B/'pico_probe',*RES,*sorted(strings)]);items={}
    for line in out.splitlines():
        w,rc,raw=line.split('\t');assert rc=='0' and raw;items[w]=list(bytes.fromhex(raw))
    return items
 words={w:'"'+p.replace(' ','') for w,p in LEX.items()}
 tokens={t for p in LEX.values() for t in p.split()}|{'"'}
 single=convert(tokens);whole=convert(set(words.values()))
 assert all(len(v)==1 for v in single.values()) and len(set(x[0] for x in single.values()))==len(single)
 lex={}
 for w,s in words.items():
    atoms=LEX[w].split();actual=whole[s]
    assert actual==[single['"'][0]]+[single[t][0] for t in atoms]
    lex[w]=dict(xsampa=s,ipa=''.join(IPA.get(t,t) for t in atoms),native_fst_ids=actual)
 assert len({lex[w]['ipa'] for w in NAMED.values()})==8
 fixed(R/'parameter-check.json',dict(engine_initialize=mode.splitlines(),synthesis_calls=0,independent_source_parents=1,source_parent='svox-pico:en-US-lh0',
     native_pause_id=87,native_primary_stress_id=single['"'][0],native_binary_sha256=digest(R/'native'),native_source_sha256=digest(R/'native.c'),
     engine_library_sha256=digest(B/'libttspico.so'),pico_source_git_head=run(['git','-C',P,'rev-parse','HEAD']).strip(),lingware={f.name:digest(f) for f in RES},
     pcm_rate=16000,pam_frame_samples=64,observation='Direct live Pico FST callbacks for each forced word and native pre-vocoder five-state duration frames. Final sample count and terminal status logged separately.',
     rng='Acoustic engine initializes a fixed internal noise table and resets iRand=0 for each new process. There is no public acoustic RNG seed; per-row scheduling seed is explicitly separate.',
     assets_rights=read(B/'reserve-v2.json')['rights'],lexicon=lex))
 return lex
def markup(words,lex,speed):
 def esc(s):return s.replace('\\','\\\\').replace('"','\\"')
 chunks=['<phoneme alphabet="xsampa" ph="'+esc(lex[w]['xsampa'])+'"/>' for w in words]
 return f'<speed level="{speed}">'+ ' '.join(chunks)+'.</speed>'
def prepare():
 lex=preflight();restr=R/'reserve.json'
 if restr.exists():return
 rows=[];shared_open={k:[ ' '.join(lex[w]['ipa'] for w in text.split()) for text in vals] for k,vals in controls().items()}
 for ix,speed in enumerate((84,100,119)):
    tasks={**{k:'hey '+w for k,w in NAMED.items()},**{k:v[ix%len(v)] for k,v in controls().items()}}
    for cls,phrase in tasks.items():
        ident=secrets.token_hex(16)
        rows.append(dict(id=ident,class_name=cls,phrase=phrase,engine='svox-pico-us-HMM',source_parent='svox-pico:en-US-lh0',speed_level=speed,
              scheduling_seed=int(ident[:7],16),words=phrase.split(),native_words=[lex[w] for w in phrase.split()],markup=markup(phrase.split(),lex,speed)))
 secrets.SystemRandom().shuffle(rows)
 assert len(rows)==len({r['id'] for r in rows})==36
 fixed(R/'design.json',dict(rows=rows,open_phones=shared_open));fixed(R/'open-phones.json',shared_open)
 fixed(restr,dict(schema='svox-pico-US-sealed-development-36-v1',source_role='Independent unobserved development challenge, one source across three native speed settings. No formal G1 or wake-word training approval.',
      native_check_sha256=digest(R/'parameter-check.json'),source_implementation_sha256=digest(Path(__file__)),alg='One fresh native engine process, fixed noise-table reset, escaped forced-word X-SAMPA tags, scalar duration per state in 64-sample HMM frames. Stop on failure; preserve every start and return and do not redraw.',
      neutral_or_prior_source_utterances=0,prior_pcm_count=8032,prior_pcm_sha256=digest(HISTORY),rows=36,named=24,open=12,rate_levels=[84,100,119],
      native_speaker_count=1,engine='svox-pico-us-HMM',source_parent='svox-pico:en-US-lh0',within_population_independence='Three rate conditions per cell from one US parameter bank.',
      input_design_sha256=digest(R/'design.json'),anonymous_id_set_sha256=canonical(sorted(r['id'] for r in rows)),open_phones_sha256=digest(R/'open-phones.json'),readiness='No challenge utterance synthesized. Start only after public eligible candidate and acoustic thresholds.'))
 print('registered without speech',digest(restr),digest(R/'design.json'),digest(R/'open-phones.json'))
def pinned_remote(commit,path,local):
 assert len(commit)==40 and path.startswith('research/')
 out=subprocess.check_output(['git','-C',ROOT/'repo','show',commit+':'+path])
 assert out==Path(local).read_bytes()
def execute(a):
 reg=read(R/'reserve.json');pre=read(R/'parameter-check.json');rows=read(R/'design.json')['rows']
 assert digest(R/'design.json')==reg['input_design_sha256'] and digest(Path(__file__))==reg['source_implementation_sha256']
 assert digest(R/'native')==pre['native_binary_sha256'] and digest(B/'libttspico.so')==pre['engine_library_sha256']
 assert all(digest(f)==pre['lingware'][f.name] for f in RES)
 pinned_remote(a.source_commit,a.source_repository_path,R/'reserve.json')
 pinned_remote(a.candidate_commit,a.candidate_repository_path,a.candidate_file)
 pinned_remote(a.candidate_commit,a.threshold_repository_path,a.threshold_file)
 hist=set(read(HISTORY));assert len(hist)==8032 and digest(HISTORY)==reg['prior_pcm_sha256']
 if a.additional_history:
    extra=set(read(a.additional_history));assert hist<=extra
    hist=extra
 root=R/'challenge';root.mkdir(mode=0o700);native=root/'native';native.mkdir();bl=root/'controls/blind';bl.mkdir(parents=True)
 save(root/'execution.json',dict(attempt=1,source_commit=a.source_commit,candidate_commit=a.candidate_commit,
    candidate_sha256=digest(Path(a.candidate_file)),threshold_sha256=digest(Path(a.threshold_file)),pre_history_count=len(hist),
    additional_history_sha256=digest(a.additional_history) if a.additional_history else None,registered_source_sha256=digest(R/'reserve.json')))
 anon=[]
 for r in rows:
    i=r['id'];raw=native/(i+'.s16');log=native/(i+'.log')
    save(native/(i+'.started.json'),dict(id=i,attempt=1,scheduling_seed=r['scheduling_seed'],engine_noise_table_ordinal=0,input_design_sha256=reg['input_design_sha256']))
    with log.open('x') as stream:
        p=subprocess.run([R/'native','render',*RES,r['markup'],raw],stdout=stream,stderr=subprocess.STDOUT)
    lines=log.read_text().splitlines()
    if p.returncode or not lines or lines[-1]!='EXIT\t0':raise ValueError(('native exit',i,p.returncode))
    fst=[l.split('\t') for l in lines if l.startswith('FST\t')];pam=[tuple(map(int,l.split('\t')[1:])) for l in lines if l.startswith('PAM\t')]
    assert len(fst)==len(r['words'])
    expected=[]
    for ev,w in zip(fst,r['native_words']):
        assert ev[1:4]==['0','xsampa',w['xsampa']] and list(bytes.fromhex(ev[4]))==w['native_fst_ids']
        expected.extend(w['native_fst_ids'][1:])
    assert [q[0] for q in pam if q[0]!=pre['native_pause_id']]==expected,(i,expected,pam)
    assert all(len(q)==6 and sum(q[1:])>0 for q in pam)
    term=[v for v in lines if v.startswith('RETURN\t')];assert len(term)==1
    status,ns,loops,nw,np=map(int,term[0].split('\t')[1:])
    data=raw.read_bytes();ph=hashlib.sha256(data).hexdigest()
    assert status==200 and (nw,np)==(len(fst),len(pam)) and len(data)==2*ns and ns>320 and any(data) and ph not in hist
    hist.add(ph);wav=bl/(i+'.wav')
    with wave.open(str(wav),'wb') as f:f.setparams((1,2,16000,0,'NONE','not compressed'));f.writeframes(data)
    rec=dict(id=i,samples=ns,pcm_sha256=ph,wav_sha256=digest(wav));anon.append(rec)
    save(native/(i+'.returned.json'),dict(**rec,native_terminal=status,engine_exit=p.returncode,native_log_sha256=digest(log),pam_frames=[list(x) for x in pam],duration_frame_samples=64))
 fixed(bl/'manifest.json',dict(rows=anon,sample_rate=16000,schema=1))
 print('observational input only',digest(bl/'manifest.json'))
if __name__=='__main__':
 p=argparse.ArgumentParser();sub=p.add_subparsers(dest='op',required=True);sub.add_parser('prepare')
 r=sub.add_parser('render')
 for key in ('source-commit','source-repository-path','candidate-commit','candidate-repository-path','candidate-file','threshold-repository-path','threshold-file'):r.add_argument('--'+key,required=True)
 r.add_argument('--additional-history',type=Path)
 a=p.parse_args();os.umask(0o077)
 if a.op=='prepare':prepare()
 else:execute(a)
