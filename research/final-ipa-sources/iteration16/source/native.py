"""Native first-return endpoints shared by the dry input compiler and the gated source runner."""
import hashlib,json,math,sys,wave
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
import onnx,onnxruntime as ort
from piper import PiperVoice,SynthesisConfig
from piper.config import PiperConfig
from piper.patch_voice_with_alignment import add_alignment_output

HERE=Path(__file__).resolve().parent;NEXT=HERE.parent;SEVEN=NEXT.parents[1]
CORE=SEVEN/'data/research/final-ipa-sources';ASSET=SEVEN/'source/assets'
sys.path[:0]=[str(ASSET/'espeak-wheel'),str(CORE/'iteration3')]
from espeak_events import formant
import espeakng_loader
E='espeak-ng-formant';P='piper-libritts-high';A='amphion-vits-hifitts'
def sha(p):
    with Path(p).open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def hashed(bytes_):return hashlib.sha256(bytes_).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def checked(p,want):
    if sha(p)!=want:raise ValueError('asset digest changed: '+str(p))
def write(p,d):
    with Path(p).open('x',encoding='utf8') as s:json.dump(d,s,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False);s.write('\n')
def piper_frontend():
    return PiperVoice(session=None,config=PiperConfig.from_dict(read(ASSET/'en_US-libritts-high.onnx.json')))
def piper_source():
    p=piper_frontend();model=onnx.load(ASSET/'en_US-libritts-high.onnx')
    assert add_alignment_output(model)=='w_ceil'
    opt=ort.SessionOptions();opt.inter_op_num_threads=opt.intra_op_num_threads=1
    p.session=ort.InferenceSession(model.SerializeToString(),sess_options=opt,providers=['CPUExecutionProvider'])
    return p
def amphion_model():
    # Both frozen, isolated local environments use the same CPython ABI. Prefer
    # the active source environment's NumPy/SciPy/ONNX, append only missing deps.
    import sysconfig
    py_dir='python'+str(sys.version_info.major)+'.'+str(sys.version_info.minor)
    for path in [NEXT/'amphion',NEXT/'amphion-deps',SEVEN/'runtime/phoneme/lib'/py_dir/'site-packages',
                 Path(sys.base_prefix)/'lib'/py_dir/'site-packages']:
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
    if engine==E:return dict(espeak_explicit=cell['espeak'])
    raw=cell['piper'];assert piper.phonemize('[['+raw+']]')==[list(raw)] and all(t in piper.config.phoneme_id_map for t in raw)
    return dict(tokens=list(raw),input_ids=piper.phonemes_to_ids(list(raw)))
def check_attention(attn,ids,native_samples):
    mat=np.asarray(attn); assert mat.ndim==2 and mat.shape[1]==len(ids) and np.isfinite(mat).all()
    assert np.logical_or(mat==0,mat==1).all() and (mat.sum(1)==1).all()
    assert (np.diff(mat.argmax(axis=1))>=0).all() and mat.shape[0]*256==native_samples
    frames=mat.sum(axis=0).astype(np.int64)
    return (frames*256).tolist()
def render_native(parent,cell,request,seed,engines):
    engine=parent['engine']; assert 0<seed<2**31
    if engine==E:
        import ctypes
        srand=ctypes.CDLL(None).srand;srand.argtypes=[ctypes.c_uint];srand(seed)
        api=ctypes.CDLL(espeakng_loader.get_library_path())
        api.espeak_SetParameter.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_int]
        api.espeak_GetParameter.argtypes=[ctypes.c_int,ctypes.c_int]
        controls={1:165,2:100,3:50,4:50,5:0,6:0,7:0}
        for parameter,value in controls.items():
            # This pinned native library rejects setting punctuation/capitals;
            # their unchanged zero defaults are checked below with all controls.
            if parameter not in (5,6):
                assert api.espeak_SetParameter(parameter,value,0)==0,'registered eSpeak control rejected'
        audio,rate,evt=engines[E](parent,[cell['grammar'],request['espeak_explicit']],seed)
        observed={parameter:api.espeak_GetParameter(parameter,1) for parameter in controls}
        assert observed==controls,'eSpeak controls differ from the registered source recipe'
        return audio,rate,dict(native_phone_events=evt,submitted_explicit_phones=request['espeak_explicit'],native_control_parameters={str(k):v for k,v in observed.items()})
    if engine==P:
        voice=engines[P];ids=request['input_ids'];ort.set_seed(seed)
        audio,spans=voice.phoneme_ids_to_audio(ids,SynthesisConfig(speaker_id=parent['sid'],length_scale=1.,noise_scale=0.,noise_w_scale=0.,normalize_audio=False),include_alignments=True)
        return audio,22050,dict(native_input_ids=ids,native_duration_samples=spans.tolist())
    torch,model=engines[A];ids=request['input_ids']
    torch.manual_seed(seed)
    with torch.inference_mode():
        ret=model.infer(torch.LongTensor([ids]),torch.LongTensor([len(ids)]),sid=torch.LongTensor([[parent['sid']]]),noise_scale=0.,noise_scale_w=0.,length_scale=1.)
        wave_out=ret['y_hat'].detach().cpu().numpy()
        attn=ret['attn'][0,0].detach().cpu().numpy()
    assert wave_out.ndim==3 and wave_out.shape[:2]==(1,1)
    audio=wave_out[0,0]
    return audio,24000,dict(native_input_ids=ids,native_phone_symbols=request['tokens'],raw_attention=attn)
def finish_trace(engine,request,audio,rate,wit):
    if engine==E:
        evt=wit['native_phone_events'];assert evt and all(isinstance(e['phone'],str) and 0<=e['at_ms']<=math.ceil(1000*len(audio)/rate)+2 for e in evt)
        assert all(a['at_ms']<=b['at_ms'] for a,b in zip(evt,evt[1:]));return wit
    ids=wit['native_input_ids'];assert ids==request['input_ids']
    if engine==A:
        at=wit.pop('raw_attention');wit['native_attention_f32_sha256']=hashed(np.asarray(at,'<f4').tobytes());wit['attention_frames_tokens']=list(at.shape)
        wit['native_duration_samples']=check_attention(at,ids,len(audio))
    durations=wit['native_duration_samples']
    assert len(ids)==len(durations) and all(isinstance(n,int) and n>=0 for n in durations) and sum(durations)==len(audio)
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
    if E in keys:out[E]=formant([s for s in role_parents if s['engine']==E],read(SEVEN/'source/epanel/shared/registration.json')['source_lock'],checked)
    if P in keys:out[P]=piper_source()
    if A in keys:out[A]=amphion_model()
    return out
