"""R17 source draft: native first returns; no implicit probes or audio fallbacks."""
import hashlib,importlib.util,json,math,os,sys,wave,zipfile
from dataclasses import fields
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
import onnx,onnxruntime as ort
from piper import PiperVoice,SynthesisConfig
from piper.config import PiperConfig
from piper.patch_voice_with_alignment import add_alignment_output

HERE=Path(__file__).resolve().parent;FORMAL=HERE.parent
SEVEN=FORMAL/'seven';NEXT=SEVEN/'source/next'
CORE=SEVEN/'data/research/final-ipa-sources';ASSET=SEVEN/'source/assets'
P='piper-libritts-high';A='amphion-vits-hifitts';F='coqui-fastpitch-vctk-hifigan-v2'
FP_ASSET=HERE/'assets';FP_CODE=HERE/'upstream/coqui-bdab788d'
VOCODER_CODE=HERE/'upstream/vocoder-bae2ad0f/TTS/vocoder/models/hifigan_generator.py'
FP_ZIP='coqui-vctk-fast-pitch-official.zip';FP_MEMBER='tts_models--en--vctk--fast_pitch/model_file.pth'
V_ZIP='coqui-official-ljspeech-catalog-hifigan-v2.zip';V_MEMBER='vocoder_models--en--ljspeech--hifigan_v2/model_file.pth'
PIPER_NOISE=dict(noise_scale=0.667,noise_w_scale=0.8,length_scale=1.)
AMPHION_NOISE=dict(noise_scale=1.,noise_scale_w=1.,length_scale=1.)
FASTPITCH_RATE=22050;FASTPITCH_HOP=256;VOCODER_PADDING=5
def sha(p):
    with Path(p).open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def hashed(bytes_):return hashlib.sha256(bytes_).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def checked(p,want):
    if sha(p)!=want:raise ValueError('asset digest changed: '+str(p))
def write(p,d):
    with Path(p).open('x',encoding='utf8') as s:json.dump(d,s,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False);s.write('\n')
def verify_environment():
    import importlib.metadata as metadata,platform
    # The original TTS audio module imports pyworld. Its pkg_resources bootstrap
    # exposes setuptools' bundled distributions; normalize that same import
    # state before comparing the effective dependency lock. No model is loaded.
    import pyworld
    lock=read(HERE/'environment-lock.json');actual={}
    for name in sorted({d.metadata['Name'] for d in metadata.distributions()},key=str.lower):
        d=metadata.distribution(name);record=d.read_text('RECORD')
        actual[name.lower().replace('_','-')]=dict(version=d.version,installed_record_sha256=hashed(record.encode()) if record else None)
    assert platform.python_version()==lock['python'] and actual==lock['distributions'],'effective source package lock changed'
    for item in lock['actual_files'].values():
        p=Path(item['path']);assert p.stat().st_size==item['bytes'];checked(p,item['sha256'])
    return len(actual)
def piper_frontend():
    return PiperVoice(session=None,config=PiperConfig.from_dict(read(ASSET/'en_US-libritts-high.onnx.json')))
def piper_source(seed):
    # ORT RandomNormalLike state is initialized per session. Set the registered
    # row seed BEFORE a fresh session; resetting an old session is not sufficient.
    assert type(seed) is int and 0<seed<2**31
    ort.set_seed(seed)
    p=piper_frontend();model=onnx.load(ASSET/'en_US-libritts-high.onnx')
    assert add_alignment_output(model)=='w_ceil'
    opt=ort.SessionOptions();opt.inter_op_num_threads=opt.intra_op_num_threads=1
    p.session=ort.InferenceSession(model.SerializeToString(),sess_options=opt,providers=['CPUExecutionProvider'])
    return p
def fastpitch_text_module():
    # The upstream module eagerly imports Japanese MeCab, though this endpoint
    # uses only explicit IPA and never calls any language G2P or reads reference audio.
    import ipadic
    rc=HERE/'runtime/mecabrc';expected='dicdir = '+ipadic.DICDIR+'\n'
    assert rc.read_text()==expected,'pinned local MeCab dependency setup changed'
    os.environ['MECABRC']=str(rc)
    if str(FP_CODE) not in sys.path:sys.path.insert(0,str(FP_CODE))
    import TTS.tts.utils.text as text_module
    assert Path(text_module.__file__).resolve()==FP_CODE/'TTS/tts/utils/text/__init__.py'
    return text_module
def fastpitch_symbols():
    tm=fastpitch_text_module();cfg=read(FP_ASSET/'checkpoint-embedded-config.json')
    assert cfg['use_phonemes'] and not cfg['add_blank'] and not cfg['enable_eos_bos_chars']
    _,symbols=tm.make_symbols(**cfg['characters'])
    assert len(symbols)==len(set(symbols))==130 and symbols[:3]==['_','~','^'] and symbols[129]==' '
    return symbols
def fastpitch_model():
    import torch,json5
    torch.set_num_threads(2);fastpitch_text_module()
    from TTS.tts.models.forward_tts import ForwardTTS,ForwardTTSArgs
    from TTS.tts.utils.speakers import SpeakerManager
    checked(FP_ASSET/FP_ZIP,'70f6fd3f31c6ed63293777356193222ce4f67a7b16093800c7fb3b442ddb6213')
    checked(FP_ASSET/V_ZIP,'4378dc0afb12ae3f50c1614cb143c4084d066b28fde35b58f45fc6b56b1c75f3')
    checked(FP_ASSET/'speaker_ids.json','60ca24cc3905bf48fd98886b9cd79b2b471dfe207726e6172ddb27854ec678ff')
    checked(VOCODER_CODE,'61e52323b8df8d1a4794aa551ab176f35fd44e2ff3b75dec3f3d6f9f5d83c8d6')
    with zipfile.ZipFile(FP_ASSET/FP_ZIP) as z:
        with z.open(FP_MEMBER) as f:checkpoint=torch.load(f,map_location='cpu',weights_only=True)
    cfg=checkpoint['config'];assert cfg==read(FP_ASSET/'checkpoint-embedded-config.json')
    allowed={f.name for f in fields(ForwardTTSArgs)}
    assert set(cfg['model_args'])-allowed=={'use_d_vector'} and cfg['model_args']['use_d_vector'] is False
    args={k:v for k,v in cfg['model_args'].items() if k in allowed}
    # Same speaker flags propagated by upstream FastPitchConfig.__post_init__.
    # The documented Args constructor avoids its Python-3.12 mutable-default issue.
    args.update(use_speaker_embedding=cfg['use_speaker_embedding'],use_d_vector_file=cfg['use_d_vector_file'],d_vector_dim=cfg['d_vector_dim'])
    assert args['use_speaker_embedding'] and not args['use_d_vector_file'] and args['d_vector_dim']==0
    manager=SpeakerManager(speaker_id_file_path=str(FP_ASSET/'speaker_ids.json'))
    assert manager.speaker_encoder is None and not manager.d_vectors and manager.num_speakers==108
    model=ForwardTTS(ForwardTTSArgs(**args),speaker_manager=manager).eval()
    status=model.load_state_dict(checkpoint['model'],strict=True)
    assert not status.missing_keys and not status.unexpected_keys
    assert list(model.emb_g.weight.shape)==[108,384] and list(model.emb.weight.shape)==[130,384]
    assert all(torch.isfinite(t).all() for t in model.state_dict().values())
    assert hashed(model.emb_g.weight.detach().numpy().astype('<f4').tobytes())=='edd1bf6db2422b5f946261496051214882f928de7c1a252ad886e1ac3eebc31e'
    del checkpoint
    spec=importlib.util.spec_from_file_location('kws_source17_original_hifigan',VOCODER_CODE)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    vcfg=json5.loads((FP_ASSET/'vocoder-config.jsonc').read_text())
    vocoder=module.HifiganGenerator(in_channels=80,out_channels=1,**vcfg['generator_model_params']).eval()
    with zipfile.ZipFile(FP_ASSET/V_ZIP) as z:
        with z.open(V_MEMBER) as f:vc=torch.load(f,map_location='cpu',weights_only=True)
    status=vocoder.load_state_dict(vc['model'],strict=True)
    assert not status.missing_keys and not status.unexpected_keys
    assert all(torch.isfinite(t).all() for t in vocoder.state_dict().values())
    assert vocoder.inference_padding==VOCODER_PADDING and math.prod(vcfg['generator_model_params']['upsample_factors'])==FASTPITCH_HOP
    # Keep native weight normalization hooks. No waveform transform or alternate
    # vocoder is introduced, and its original inference padding stays intact.
    return torch,model,vocoder
def amphion_model():
    # All runtime dependencies are already in the effective source environment.
    # Add only the pinned original model tree; no observer/host dependency fallback.
    path=NEXT/'amphion'
    if str(path) not in sys.path:sys.path.append(str(path))
    import torch,json5
    from safetensors.torch import load_file
    from models.tts.vits.vits import SynthesizerTrn
    lock=read(NEXT/'amphion-no-wave.json')
    for key,file in [('generator_sha256','amphion-model.safetensors'),('args_sha256','amphion-args.json'),('speaker_roster_sha256','amphion-spk2id.json'),('symbol_dict_sha256','amphion-symbols.dict')]:checked(NEXT/file,lock[key])
    torch.set_num_threads(2);cfg=json5.loads((NEXT/'amphion-args.json').read_text());m=cfg['model'];p=cfg['preprocess']
    assert (p['sample_rate'],p['hop_size'],p['add_blank'])==(24000,256,True) and math.prod(m['upsample_rates'])==256
    mod=SynthesizerTrn(m['text_token_num'],p['n_fft']//2+1,p['segment_size']//p['hop_size'],**m).eval()
    state=load_file(NEXT/'amphion-model.safetensors');mod.load_state_dict(state,strict=True)
    assert len(state)==lock['generator_state_tensors'] and torch.isfinite(state['emb_g.weight']).all()
    return torch,mod
def amphion_model_symbols():
    # Exact espeak branch of upstream phoneIDCollation/TextTokenCollator:
    # symbols.dict is a SymbolTable source, not the model embedding ID table.
    # The collator prepends its three specials and re-sorts the source symbols.
    rows=[line.rsplit(' ',1) for line in (NEXT/'amphion-symbols.dict').read_text().splitlines()]
    symbols=[symbol for symbol,index in rows]
    assert len(symbols)==len(set(symbols)) and len({int(index) for symbol,index in rows})==len(rows)
    assert not {'<pad>','<bos>','<eos>'}&set(symbols)
    return ['<pad>','<bos>','<eos>',*sorted(symbols)]
def amphion_ids(tokens):
    vocab={symbol:index for index,symbol in enumerate(amphion_model_symbols())}
    sequence=[vocab['<bos>'],*[vocab[t] for t in tokens],vocab['<eos>']]
    ids=[0]*(2*len(sequence)+1);ids[1::2]=sequence
    assert all(n>0 for n in ids[1::2]);return ids
def amphion_tokens(cell):
    # Restore upstream G2PModule's '_' word separator from the already explicit
    # IPA words. This neither runs a grapheme-to-phone model nor changes a phone.
    def normalized(s):return s.replace('ˈ','').replace('ˌ','').replace('ɡ','g').replace('ɹ','r')
    phones=cell['amphion'];words=cell['piper'].split();cursor=0;out=[]
    assert words and '_' not in phones
    for word in words:
        wanted=normalized(word);group=[]
        while normalized(''.join(group))!=wanted:
            assert cursor<len(phones),'explicit phone word exceeds declared program'
            group.append(phones[cursor]);cursor+=1
            assert wanted.startswith(normalized(''.join(group))),'explicit phone word changes target phones'
        assert group
        if out:out.append('_')
        out.extend(group)
    assert cursor==len(phones) and [t for t in out if t!='_']==phones
    return out
def compile_request(engine,cell,piper):
    if engine==A:
        tokens=amphion_tokens(cell)
        return dict(tokens=tokens,input_ids=amphion_ids(tokens),word_boundary_source='existing_explicit_ipa_words')
    if engine==F:
        # Recover word boundaries from the unchanged explicit IPA program. The
        # original frontend tokenizes each IPA character; it neither inserts
        # BOS/EOS nor blank tokens for this checkpoint.
        separated=amphion_tokens(cell)
        explicit=''.join(' ' if t=='_' else t for t in separated)
        tm=fastpitch_text_module();symbols=fastpitch_symbols()
        tm._phonemes=symbols;tm._phonemes_to_id={s:i for i,s in enumerate(symbols)}
        assert explicit and all(c in tm._phonemes_to_id and c not in '_~^' for c in explicit)
        ids=tm._phoneme_to_sequence(explicit)
        assert len(ids)==len(explicit) and ''.join(symbols[i] for i in ids)==explicit
        assert tm.sequence_to_phoneme(ids,custom_symbols=symbols)==explicit
        return dict(tokens=list(explicit),input_ids=ids,explicit_ipa=explicit,word_boundary_source='existing_explicit_ipa_words',native_tokenizer='original_make_symbols_and__phoneme_to_sequence',added_bos_eos=False,added_blank=False)
    assert engine==P,'unregistered source engine'
    raw=cell['piper'];assert piper.phonemize('[['+raw+']]')==[list(raw)] and all(t in piper.config.phoneme_id_map for t in raw)
    return dict(tokens=list(raw),input_ids=piper.phonemes_to_ids(list(raw)))
def check_attention(attn,ids,native_samples):
    mat=np.asarray(attn); assert mat.ndim==2 and mat.shape[1]==len(ids) and np.isfinite(mat).all()
    assert np.logical_or(mat==0,mat==1).all() and (mat.sum(1)==1).all()
    assert (np.diff(mat.argmax(axis=1))>=0).all() and mat.shape[0]*256==native_samples
    frames=mat.sum(axis=0).astype(np.int64)
    return (frames*256).tolist()
def render_native(parent,cell,request,seed,engines,sink=None):
    engine=parent['engine']; assert 0<seed<2**31
    assert request['native_sid']==parent['sid'] and request['native_seed']==seed
    if engine==P:
        voice=piper_source(seed);ids=request['input_ids']
        audio,spans=voice.phoneme_ids_to_audio(ids,SynthesisConfig(speaker_id=parent['sid'],normalize_audio=False,**PIPER_NOISE),include_alignments=True)
        return audio,22050,dict(native_input_ids=ids,native_sid=parent['sid'],native_duration_samples=spans.tolist(),native_sampling_parameters=PIPER_NOISE,native_seed=seed,seed_transport='set_seed_before_fresh_session_per_row')
    if engine==F:return fastpitch_first_return(parent,request,seed,engines[F],sink)
    assert engine==A
    torch,model=engines[A];ids=request['input_ids']
    torch.manual_seed(seed)
    with torch.inference_mode():
        ret=model.infer(torch.LongTensor([ids]),torch.LongTensor([len(ids)]),sid=torch.LongTensor([[parent['sid']]]),**AMPHION_NOISE)
        wave_out=ret['y_hat'].detach().cpu().numpy()
        attn=ret['attn'][0,0].detach().cpu().numpy()
    assert wave_out.ndim==3 and wave_out.shape[:2]==(1,1)
    audio=wave_out[0,0]
    return audio,24000,dict(native_input_ids=ids,native_sid=parent['sid'],native_phone_symbols=request['tokens'],raw_attention=attn,native_sampling_parameters=AMPHION_NOISE,native_seed=seed,seed_transport='torch_manual_seed_before_native_infer')
def persist_native_tensor(prefix,suffix,tensor):
    arr=np.asarray(tensor,dtype='<f4');path=Path(str(prefix)+suffix)
    with path.open('xb') as f:f.write(arr.tobytes())
    return dict(file=path.name,shape=list(arr.shape),dtype='<f4',sha256=sha(path),samples_or_values=int(arr.size))
def fastpitch_first_return(parent,request,seed,engine,sink):
    # Only the guarded source runner calls this function. Store each original
    # acoustic-model return before vocoding, and each full native vocoder return
    # before validating clocks. Any failure retains the first return and aborts.
    assert sink is not None,'durable native first-return prefix required'
    torch,model,vocoder=engine;ids=request['input_ids'];torch.manual_seed(seed)
    calls=[];original=model.format_durations
    def record_durations(log_values,mask):
        value=original(log_values,mask);calls.append(value.detach().cpu().numpy().copy());return value
    model.format_durations=record_durations
    try:
        with torch.inference_mode():ret=model.inference(torch.LongTensor([ids]),aux_input={'speaker_ids':torch.LongTensor([parent['sid']]),'d_vectors':None})
    finally:model.format_durations=original
    captured={}
    for key,suffix in [('model_outputs','.mel.f32'),('alignments','.attn.f32'),('durations_log','.duration-log.f32'),('pitch','.pitch.f32')]:
        if ret.get(key) is not None:captured[key]=persist_native_tensor(sink,suffix,ret[key].detach().cpu().numpy())
    if calls:captured['formatted_durations']=persist_native_tensor(sink,'.duration-frames.f32',calls[0])
    write(Path(str(sink)+'.acoustic-first-return.json'),dict(schema='kws-source17-fastpitch-acoustic-first-return-v1',native_calls=1,format_duration_calls=len(calls),native_sid=parent['sid'],input_ids=ids,tensors=captured))
    assert len(calls)==1 and calls[0].shape==(1,1,len(ids))
    mel=ret['model_outputs'];assert mel.ndim==3 and mel.shape[0]==1 and mel.shape[2]==80
    # Pass the exact native mel values, transposed only, to the fixed vocoder.
    with torch.inference_mode():wave_out=vocoder.inference(mel.transpose(1,2)).detach().cpu().numpy()
    saved=persist_native_tensor(sink,'.f32',wave_out)
    write(Path(str(sink)+'.vocoder-first-return.json'),dict(schema='kws-source17-hifigan-first-return-v1',native_calls=1,tensor=saved,native_inference_padding_frames_each_side=VOCODER_PADDING,mel_sha256=captured['model_outputs']['sha256']))
    assert wave_out.ndim==3 and wave_out.shape[:2]==(1,1)
    durations=calls[0][0,0];assert np.isfinite(durations).all() and np.array_equal(durations,np.rint(durations))
    ds=durations.astype(np.int64).tolist();samples=[d*FASTPITCH_HOP for d in ds]
    attn=ret['alignments'][0].detach().cpu().numpy()
    assert check_attention(attn,ids,len(wave_out[0,0])-2*VOCODER_PADDING*FASTPITCH_HOP)==samples
    offset=VOCODER_PADDING*FASTPITCH_HOP;cursor=offset;intervals=[]
    for d in samples:intervals.append([cursor,cursor+d]);cursor+=d
    wit=dict(native_input_ids=ids,native_sid=parent['sid'],native_phone_symbols=request['tokens'],native_duration_frames=ds,native_duration_samples=samples,native_token_sample_intervals=intervals,native_sample_rate=FASTPITCH_RATE,native_hop_samples=FASTPITCH_HOP,native_phone_sample_offset=offset,native_vocoder_context_samples={'before':offset,'after':offset},native_context_kind='original_hifigan_replicated_edge_mel_context_not_phone_duration',native_waveform_relation='samples=(sum(native_duration_frames)+2*5)*256;phone_i=[1280+256*sum(d[:i]),1280+256*sum(d[:i+1]))',native_attention_f32_sha256=captured['alignments']['sha256'],attention_frames_tokens=list(ret['alignments'].shape[1:]),native_duration_log_f32_sha256=captured['durations_log']['sha256'],native_duration_frames_f32_sha256=captured['formatted_durations']['sha256'],native_mel_f32_sha256=captured['model_outputs']['sha256'],native_mel_shape=list(mel.shape),native_duration_witness='same_call_original_format_durations_and_native_alignment',native_acoustic_calls=1,native_vocoder_calls=1,native_seed=seed,native_waveform_cropped=False)
    return wave_out[0,0],FASTPITCH_RATE,wit
def finish_trace(engine,request,audio,rate,wit):
    ids=wit['native_input_ids'];assert ids==request['input_ids']
    if engine==A:
        at=wit.pop('raw_attention');wit['native_attention_f32_sha256']=hashed(np.asarray(at,'<f4').tobytes());wit['attention_frames_tokens']=list(at.shape)
        wit['native_duration_samples']=check_attention(at,ids,len(audio))
    durations=wit['native_duration_samples']
    assert len(ids)==len(durations) and all(type(n) is int and n>=0 for n in durations)
    if engine==F:
        assert rate==22050 and wit['native_phone_sample_offset']==1280 and wit['native_vocoder_context_samples']=={'before':1280,'after':1280}
        assert sum(durations)+2560==len(audio) and wit['native_mel_shape']==[1,sum(wit['native_duration_frames']),80]
    else:assert sum(durations)==len(audio)
    return wit
def canonical(audio,rate,dtype):
    common=math.gcd(rate,16000);x=resample_poly(np.asarray(audio,dtype),16000//common,rate//common)
    if not np.isfinite(x).all() or not np.any(x) or not (640<=len(x)<=160000):raise ValueError('invalid canonical native first return')
    return np.rint(np.clip(x,-1,32767/32768)*32768).astype('<i2').tobytes()
def wav_mono16(p,pcm):
    with Path(p).open('xb') as s:
        with wave.open(s,'wb') as w:w.setparams((1,2,16000,0,'NONE','not compressed'));w.writeframes(pcm)
def engines_for(role_parents):
    keys={s['engine'] for s in role_parents};out={}
    assert keys<={A,P,F}
    if P in keys:out[P]='fresh_native_session_after_each_registered_row_seed'
    if A in keys:out[A]=amphion_model()
    if F in keys:out[F]=fastpitch_model()
    return out
