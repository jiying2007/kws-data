"""Offline preview and separately guarded future 72/144 synthetic source acquisition."""
import argparse,hashlib,hmac,json,os,re,secrets,subprocess,tempfile,wave
from collections import Counter
from pathlib import Path
from native import A,E,P,HERE,NEXT,SEVEN,ASSET,CORE,amphion_model,amphion_ids,canonical,check_attention,checked,compile_request,engines_for,finish_trace,hashed,onnx,np,piper_frontend,read,render_native,sha,wav_mono16,write
CAL='scorer_calibration';BLIND='scorer_blind'
ROLES=[(CAL,'calibration',72),(BLIND,'blind',144)]
NAMED=('MERO','MIRO','NERO','MEMO','VOSEN','BOSEN_S','VOZEN','BOSEN_Z')
LABELS=(*NAMED,'OPEN_HEY','OPEN_PLAIN','HEY','PARTIAL')
FLOOR=SEVEN.parent/'history-10706.json'
FLOOR_SHA='98031db742cdfa8841339d10290c1f37ff1a6f322dec84347042a7333ac2d885'
PARENT_SHA='530310f5e2a5377736281e9ba671af8682664372d26d77c786640e70f94e3f8b'
PREVIEW_KEY=hashlib.sha256(b'non-enrolling next-source transport fixture seed v1').digest()
def canon_json(obj):return json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
def history(path):
    checked(FLOOR,FLOOR_SHA);floor=read(FLOOR);cur=read(path)
    if len(floor)!=10706 or cur!=sorted(set(cur)) or not set(floor)<=set(cur) or not all(isinstance(x,str) and re.fullmatch('[a-f0-9]{64}',x) for x in cur):raise ValueError('history must cover every unique canonical mother')
    base=read(NEXT/'native-pilot/post-development-history-9206.json')
    assert len(base)==9206 and set(base)<=set(floor)
    return cur
def roster():
    alt=NEXT/'alternate-calibration-sources16.json';checked(alt,PARENT_SHA);dis=read(alt)
    ap=read(NEXT/'amphion-no-wave.json')['speaker_rows']
    pmeta=read(ASSET/'en_US-libritts-high.onnx.json');cfg=pmeta['speaker_id_map']
    source=onnx.load(ASSET/'en_US-libritts-high.onnx')
    table=onnx.numpy_helper.to_array(next(x for x in source.graph.initializer if x.name=='emb_g.weight'))
    out=[]
    es=dis['voice_data_comparison']['selected_set']
    for role,alias,_ in ROLES:
        for engine,ids in dis['design_unregistered'][alias].items():
            for ref in ids:
                row=dict(role=role,engine=engine)
                if engine==E:row.update(source_parent='espeak-ng-definition:'+ref,voice=ref,asset_path='espeak-ng-data/voices/!v/'+ref,asset_sha256=es[ref]['filename_sha256'])
                elif engine==A:
                    item=ap['hifitts_'+ref];row.update(source_parent='libri-speaker:'+ref,sid=item['row'],embedding_row_sha256=item['weight_sha256'])
                else:
                    sid=cfg['p'+ref];row.update(source_parent='libri-speaker:'+ref,sid=sid,embedding_row_sha256=hashed(table[sid].astype('<f4').tobytes()))
                out.append(row)
    assert len(out)==len({r['source_parent'] for r in out})==18
    assert Counter((p['role'],p['engine']) for p in out)=={(CAL,E):3,(CAL,A):3,(BLIND,A):6,(BLIND,P):6}
    return out
def grammar(lex,role):
    return dict(HEY=[lex['shared']['HEY']['grammar']],PARTIAL=[lex['shared'][i+'_partial']['grammar'] for i in ('MERO','VOSEN')],**{k:[lex[role][k]['grammar']] for k in ('OPEN_HEY','OPEN_PLAIN')})
def cells_for(lex,role):return {**lex['shared'],**lex[role]}
def request_name(row):return row['partial_family']+'_partial' if row['condition_id']=='PARTIAL' else row['condition_id']
def normalize(text):return text.replace(' ','').replace('ˈ','').replace('ˌ','').replace('ɡ','g').replace('ɹ','r')
def lexical_checks(lex):
    base=read(CORE/'cells.json');part=read(CORE/'iteration2/open-conditions.json')['common']
    for k in list(NAMED)+['HEY','MERO_partial','VOSEN_partial']:
        original=base['named'].get(k) or part.get(k) or base['common'][k];cell=lex['shared'][k]
        assert [cell['grammar'],cell['espeak'],cell['piper']]==[original[0],original[1],original[3]]
    endings={'MERO':['m','ɛ','ɹ','oʊ'],'MIRO':['m','i','ɹ','oʊ'],'NERO':['n','ɛ','ɹ','oʊ'],'MEMO':['m','ɛ','m','oʊ'],'VOSEN':['v','oʊ','s','ə','n'],'BOSEN_S':['b','oʊ','s','ə','n'],'VOZEN':['v','oʊ','z','ə','n'],'BOSEN_Z':['b','oʊ','z','ə','n'],'MERO_partial':['m','ɛ','ɹ'],'VOSEN_partial':['v','oʊ','s'],'HEY':[]}
    for k,val in endings.items():assert lex['shared'][k]['amphion']==['h','eɪ',*val]
    # Round-trip explicit eSpeak strings without using any speaker or synth. Tokens
    # are only the native mnemonics in this lexicon (case and stress matter).
    native_map={'h':'h','eI':'eɪ','f':'f','oU':'oʊ','l':'l','d':'d','b':'b','u:':'uː','m':'m','a':'æ','p':'p','s':'s','w':'w','A:':'ɑ','S':'ʃ','t':'t','k':'k','V':'ʌ','E':'ɛ','n':'n','I':'ɪ','v':'v','aI':'aɪ','r':'ɹ','i:':'i','@':'ə','z':'z'}
    pat='|'.join(re.escape(k) for k in sorted(native_map,key=len,reverse=True))
    for role,_,_ in ROLES:
        for k,c in cells_for(lex,role).items():
            assert c['espeak'].startswith('[[') and c['espeak'].endswith(']]');chars=c['espeak'][2:-2].replace("'","").replace(' ','');parts=re.findall(pat,chars)
            assert ''.join(parts)==chars and [native_map[t] for t in parts]==c['amphion'],(role,k)
            assert normalize(''.join(c['amphion']))==normalize(c['grammar'])==normalize(c['piper']),(role,k)
        assert lex[role]['OPEN_HEY']['amphion'][:2]==['h','eɪ'] and lex[role]['OPEN_PLAIN']['amphion'][:2]!=['h','eɪ']
    prev=set()
    for f in ('cells.json','iteration2/open-conditions.json','iteration3/open.json','iteration4/open.json','iteration4b/open.json','iteration6/open.json'):
        ref=read(CORE/f)
        for role,_,_ in ROLES:prev.update(normalize(x[0]) for x in ref[role].values())
    for p in [SEVEN/'official'/r/'open-phones.json' for r,_,_ in ROLES]+list((SEVEN/'source').glob('*panel/shared/open-phones.json'))+list((SEVEN/'piper').glob('open-phones.json')):
        if p.exists():prev.update(normalize(read(p)[k][0]) for k in ('OPEN_HEY','OPEN_PLAIN'))
    # R16 retains the failed R15 explicit phone programs; freshness is enforced
    # against every historical PCM, including all 120 R15 canonical/alias hashes.
    fresh={normalize(lex[r][k]['grammar']) for r,_,_ in ROLES for k in ('OPEN_HEY','OPEN_PLAIN')}
    assert len(fresh)==4 and not prev&fresh
def make_rows(role,parents,key):
    rows=[];engine_counts=Counter()
    for parent in (p for p in parents if p['role']==role):
        eng=parent['engine'];i=engine_counts[eng];engine_counts[eng]+=1
        for cond in LABELS:
            tag='/'.join((role,parent['source_parent'],cond)).encode()
            rid=hmac.digest(key,b'id/'+tag,'sha256')[:16].hex()
            seed=int.from_bytes(hmac.digest(key,b'seed/'+tag,'sha256')[:4],'big')&0x7fffffff
            row=dict(id=rid,parent_id=rid,voice_family=parent['source_parent'],engine=eng,condition_id=cond,seed=seed)
            if cond=='PARTIAL':row.update(partial_family=('MERO','VOSEN')[(i+int(role==CAL and eng==A))%2],truncation='immediately after the consonant following the stressed vowel; final segments omitted')
            rows.append(row)
    return sorted(rows,key=lambda x:x['id'])
def row_checks(role,parents,rows,lex,piper):
    people={r['source_parent']:r for r in parents if r['role']==role}
    n=72 if role==CAL else 144; assert len(rows)==len(people)*12==n
    assert Counter(r['condition_id'] for r in rows)=={k:n//12 for k in LABELS}
    assert Counter(r['partial_family'] for r in rows if r['condition_id']=='PARTIAL')=={'MERO':n//24,'VOSEN':n//24}
    assert len({(r['condition_id'],r['voice_family']) for r in rows})==n
    cells=cells_for(lex,role); compiled=[]
    for r in rows:
        assert r['engine']==people[r['voice_family']]['engine'] and r['id']==r['parent_id'] and 0<r['seed']<2**31
        c=cells[request_name(r)]; req=compile_request(r['engine'],c,piper)
        compiled.append(dict(label=r['condition_id'],engine=r['engine'],source_parent=r['voice_family'],request=req,seed=r['seed']))
    return compiled
def source_files():
    paths={'adapter':Path(__file__),'native-endpoints':HERE/'native.py','source-lexicon':HERE/'lexicon.json','minimum-prior-exposure':FLOOR,'alternate-allocation':NEXT/'alternate-calibration-sources16.json','e-engine':Path(__import__('espeakng_loader').get_library_path()),'e-formant-callback':CORE/'iteration3/espeak_events.py','p-weights':ASSET/'en_US-libritts-high.onnx','p-config':ASSET/'en_US-libritts-high.onnx.json','a-weights':NEXT/'amphion-model.safetensors','a-config':NEXT/'amphion-args.json','a-vocab':NEXT/'amphion-symbols.dict','a-speakers':NEXT/'amphion-spk2id.json','a-infer':NEXT/'amphion/models/tts/vits/vits.py','a-text-collation':NEXT/'amphion/text/text_token_collation.py','a-symbol-table':NEXT/'amphion/text/symbol_table.py','a-g2p-module':NEXT/'amphion/text/g2p_module.py','a-data-utils':NEXT/'amphion/utils/data_utils.py'}
    return {k:sha(p) for k,p in paths.items()}
def analyze_return_contract():
    # Deterministic, unsigned technical fixtures only. No speech and no new study source.
    good=np.repeat(np.eye(3,dtype=np.float32),[2,1,2],axis=0);assert check_attention(good,[0,16,0],1280)==[512,256,512]
    for bad in (good[::-1],good[:,:2],good*0.5):
        try:check_attention(bad,[0,16,0],1280)
        except AssertionError:continue
        raise ValueError('corrupt synthetic attention passed')
    with tempfile.TemporaryDirectory() as tmp:
        for r in (22050,24000):
            test=np.zeros(r//5,dtype=np.float32);test[100]=.75;pcm=canonical(test,r,np.float64);path=Path(tmp)/str(r)
            wav_mono16(path,pcm)
            with wave.open(str(path)) as w:assert w.getparams()[:4]==(1,2,16000,3200) and w.readframes(3200)==pcm
    return dict(anonymous_wav='RIFF mono little-endian PCM16, 16000 Hz',technical_nonvoice_serialization_checks=2,valid_alignment_fixture=1,rejected_invalid_alignment_fixtures=3)
def preflight(hist,deep=True):
    corpus=history(hist);lex=read(HERE/'lexicon.json');lexical_checks(lex);parents=roster();piper=piper_frontend()
    piper_input=read(SEVEN/'piper/registration.json');checked(ASSET/'en_US-libritts-high.onnx',piper_input['weight_sha256']);checked(ASSET/'en_US-libritts-high.onnx.json',piper_input['config_sha256'])
    rows=[];rpts={};aps={}
    for role,_,_ in ROLES:
        r=make_rows(role,parents,PREVIEW_KEY);compiled=row_checks(role,parents,r,lex,piper);rows+=r
        for c in compiled:
            if c['engine']==A:aps[tuple(c['request']['input_ids'])]=1
        rpts[role]=dict(requests=len(r),parents=len({x['voice_family'] for x in r}),per_condition=dict(Counter(x['condition_id'] for x in r)),per_engine=dict(Counter(x['engine'] for x in r)),compiled_fixture_sha256=hashed(canon_json(compiled)),open_phones=grammar(lex,role))
    assert len({r['id'] for r in rows})==len({r['seed'] for r in rows})==216
    enc=0
    if deep:
        torch,model=amphion_model()
        with torch.inference_mode():
            for ids in sorted(aps):
                encoded=model.enc_p(torch.LongTensor([ids]),torch.LongTensor([len(ids)]))
                assert encoded[0].shape[-1]==len(ids) and all(torch.isfinite(a).all() for a in encoded);enc+=1
    return dict(schema='prospective-source-transport-check-v1',preregistered=False,pcm_created_from_prospective_sources=0,speaker_conditioned_calls=0,formal_source_or_scorer_calls=0,physical_parents=parents,expected_roles=rpts,verified_history_count=len(corpus),history_sha256=sha(hist),fixture_key_scope='deterministic dry-run IDs and seeds, not future official secrets',distinct_fixture_seeds=216,amphion_distinct_phone_programs=len(aps),amphion_unconditioned_encoder_readbacks=enc,piper_real_explicit_tokenizer_readbacks=sum(1 for r in rows if r['engine']==P),espeak_explicit_mnemonic_roundtrips=sum(1 for r in rows if r['engine']==E),assets=source_files(),format_checks=analyze_return_contract(),caveats=['Zero candidate waveforms. Acoustic validity, actual returned timing, all four observers and G1 performance of a new candidate remain unmeasured.','Amphion explicit text encoding and trained-state loading ran in the dry test. Original infer produces a same-call attention matrix and waveform. The corrected frontend has not rendered any new speech; three calibration families retain their roles after the disclosed R15 token-ID failure, and all twelve blind sources remain unrendered.','Public admission must use the newly frozen candidate, this source adapter, and an evaluator compatible with its registration schema.'])
def public_bytes(repo,ref):
    rev,sep,path=ref.partition(':')
    if not sep or not re.fullmatch('[0-9a-f]{40}',rev) or path.startswith('/') or '..' in path.split('/'):raise ValueError('immutable commit:path required')
    subprocess.run(['git','-C',repo,'merge-base','--is-ancestor',rev,'refs/remotes/origin/main'],check=True)
    return subprocess.check_output(['git','-C',repo,'show',ref])
def source_digest():
    return hashed(canon_json({n:sha(HERE/n) for n in ('source.py','native.py','lexicon.json')}))
def prepare(a):
    pre=preflight(a.history);cand_data=public_bytes(a.repo,a.candidate_ref);candidate=json.loads(cand_data)
    if candidate.get('source_implementation_sha256')!=source_digest() or candidate.get('history_sha256')!=sha(a.history):raise ValueError('candidate has not committed this new source adapter and current history')
    ids={k:candidate[k] for k in ('scorer_sha256','protocol_sha256','worker_sha256')};assert all(re.fullmatch('[a-f0-9]{64}',v) for v in ids.values())
    key=secrets.token_bytes(32);a.out.mkdir();write(a.out/'private-source-key.json',{'hex':key.hex()})
    parents=pre['physical_parents'];lex=read(HERE/'lexicon.json');tags=dict(**ids,training_authority=False,historical_pcm_count=len(history(a.history)),historical_pcm_sha256=sha(a.history))
    commitments={};allrows=[]
    for role,_,count in ROLES:
        stage=a.out/role;stage.mkdir();rows=make_rows(role,parents,key);row_checks(role,parents,rows,lex,piper_frontend());allrows+=rows
        design=dict(schema='kws-final-ipa-design-v1',batch_id='future-'+role,role=role,rows=rows,open_phones=grammar(lex,role),**tags)
        write(stage/'design.json',design);write(stage/'open-phones.json',design['open_phones'])
        commitments[role]=dict(batch_id=design['batch_id'],planned=count,design_sha256=sha(stage/'design.json'))
    assert len({v['id'] for v in allrows})==len({v['seed'] for v in allrows})==216
    reg=dict(schema='kws-g1-next-source-registration-v1',candidate_ref=a.candidate_ref,candidate_bytes_sha256=hashed(cand_data),source_implementation_sha256=source_digest(),source_parents=parents,history_count=tags['historical_pcm_count'],history_file_sha256=sha(a.history),preregistered=commitments,registered_asset_digests=pre['assets'],secret_key_sha256=hashed(key),**tags)
    write(a.out/'registration.json',reg)
def authorization(a):
    reg=read(a.out/'registration.json');assert (a.out/'registration.json').read_bytes()==public_bytes(a.repo,a.registration_ref)
    cand=public_bytes(a.repo,reg['candidate_ref']);assert hashed(cand)==reg['candidate_bytes_sha256']
    c=json.loads(cand);assert all(c[k]==reg[k] for k in ['scorer_sha256','protocol_sha256','worker_sha256','source_implementation_sha256'])
    assert reg['source_implementation_sha256']==source_digest() and reg['registered_asset_digests']==source_files() and reg['training_authority'] is False
    assert sha(a.history)==reg['historical_pcm_sha256']==reg['history_file_sha256'];ex=set(history(a.history))
    stage=a.out/a.role;checked(stage/'design.json',reg['preregistered'][a.role]['design_sha256']);design=read(stage/'design.json')
    key=bytes.fromhex(read(a.out/'private-source-key.json')['hex']);assert hashed(key)==reg['secret_key_sha256'] and key!=PREVIEW_KEY
    assert reg['source_parents']==roster() and design['rows']==make_rows(a.role,reg['source_parents'],key)
    assert all(reg[k]==design[k] for k in ('scorer_sha256','protocol_sha256','worker_sha256','training_authority','historical_pcm_count','historical_pcm_sha256'))
    if a.role==BLIND:
        if a.thresholds is None or not a.calibration_ref:raise ValueError('blind stage requires earlier public calibration pass and exact threshold lock')
        cp=json.loads(public_bytes(a.repo,a.calibration_ref));thresholds=read(a.thresholds)
        assert cp['calibration']['passed'] is True and cp['threshold_lock_file_sha256']==sha(a.thresholds)
        assert cp['calibration']['design_sha256']==thresholds['calibration_design_sha256']==reg['preregistered'][CAL]['design_sha256'] and len(thresholds['thresholds'])==8
        syn=read(a.out/CAL/'source-returns.json');assert len(syn)==72
        for r in syn:ex.update([r['canonical_16k_ph'],r['alternative_float32_preprocessing_ph']])
    return reg,stage,design,ex
def render(a):
    reg,stage,design,excluded=authorization(a);lex=read(HERE/'lexicon.json');piper=piper_frontend();row_checks(a.role,reg['source_parents'],design['rows'],lex,piper)
    people={r['source_parent']:r for r in reg['source_parents'] if r['role']==a.role}
    controls=stage/'controls';controls.mkdir();native=stage/'native';native.mkdir();blind=controls/'blind';blind.mkdir()
    engines=engines_for(list(people.values()));rows=[];source_rows=[]
    for r in design['rows']:
        k=r['id'];parent=people[r['voice_family']];c=cells_for(lex,a.role)[request_name(r)];req=compile_request(r['engine'],c,piper)
        write(controls/(k+'.started.json'),dict(id=k,attempt=1,design_sha256=sha(stage/'design.json')))
        write(native/(k+'.request.json'),dict(id=k,seed=r['seed'],source_parent=parent['source_parent'],request=req))
        try:
            audio,rate,wit=render_native(parent,c,req,r['seed'],engines)
            raw=native/(k+'.f32')
            with raw.open('xb') as s:s.write(np.asarray(audio,'<f4').tobytes())
            if 'raw_attention' in wit:
                with (native/(k+'.attn.f32')).open('xb') as s:s.write(np.asarray(wit['raw_attention'],'<f4').tobytes())
            wit=finish_trace(r['engine'],req,audio,rate,wit);write(native/(k+'.returned.json'),dict(id=k,rate=rate,samples=len(audio),raw_sha256=sha(raw),**wit))
            pcm=canonical(audio,rate,np.float64);ph=hashed(pcm);alias=hashed(canonical(audio,rate,np.float32))
            assert not {ph,alias}&excluded;excluded.update({ph,alias});path=blind/(k+'.wav');wav_mono16(path,pcm)
            row=dict(id=k,samples=len(pcm)//2,wav_sha256=sha(path),pcm_sha256=ph);write(controls/(k+'.returned.json'),row);rows.append(row)
            source_rows.append(dict(id=k,canonical_16k_ph=ph,alternative_float32_preprocessing_ph=alias,original=sha(raw)))
        except Exception as exc:
            write(native/(k+'.failure.json'),dict(id=k,attempt=1,exception=type(exc).__name__,detail=str(exc)));raise
    assert len(rows)==reg['preregistered'][a.role]['planned'];write(blind/'manifest.json',dict(schema=1,sample_rate=16000,rows=rows));write(stage/'source-returns.json',source_rows)
def cli():
    p=argparse.ArgumentParser();commands=p.add_subparsers(dest='mode',required=True)
    ap=commands.add_parser('check');ap.add_argument('--history',type=Path,default=FLOOR);ap.add_argument('--save',type=Path)
    for mode in ('prepare','render'):
        a=commands.add_parser(mode)
        for k in ('repo','history','out'):a.add_argument('--'+k,type=Path,required=True)
        if mode=='prepare':a.add_argument('--candidate-ref',required=True)
        else:
            a.add_argument('--registration-ref',required=True);a.add_argument('--role',choices=[CAL,BLIND],required=True);a.add_argument('--calibration-ref');a.add_argument('--thresholds',type=Path)
    a=p.parse_args();os.umask(0o077)
    if not __debug__:raise RuntimeError('Python assertion checks required')
    if a.mode=='check':
        result=preflight(a.history);result['source_implementation_sha256']=source_digest()
        if a.save:write(a.save,result)
        print('verified',result['verified_history_count'],'history; 72 and 144 input recipes; zero audio from study sources')
    elif a.mode=='prepare':prepare(a)
    else:render(a)
if __name__=='__main__':cli()
