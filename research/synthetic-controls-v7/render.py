"""Render fresh synthetic diagnostic controls and seal a label-free WAV directory."""
import argparse
import ctypes as C
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import secrets
import sys
import wave

import numpy as np
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / 'protocol.json').read_text())
CHECKPOINT = 'kokoro-v1_0.pth'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def put(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, sort_keys=True, indent=2, ensure_ascii=False)
        stream.write('\n')


def formant():
    import espeakng_loader as es
    spec = PROTOCOL['engines']['espeakng']
    if md.version('espeakng-loader') != spec['version']:
        raise ValueError('eSpeak NG wheel version')
    lib = C.CDLL(es.get_library_path())
    lib.espeak_Initialize.argtypes = [C.c_int,C.c_int,C.c_char_p,C.c_int]
    frequency = lib.espeak_Initialize(2,50,os.fsencode(str(Path(es.get_data_path()).parent)),0)
    if frequency <= 0:
        raise ValueError('eSpeak NG initialization')
    handle = C.CFUNCTYPE(C.c_int,C.POINTER(C.c_short),C.c_int,C.c_void_p)
    pieces = []
    @handle
    def capture(samples, count, event):
        if count and samples:
            pieces.append(C.string_at(samples, count*2))
        return 0
    lib.espeak_SetSynthCallback.argtypes = [handle]
    lib.espeak_SetSynthCallback(capture)
    lib.espeak_Synth.argtypes = [C.c_void_p,C.c_size_t,C.c_uint,C.c_int,C.c_uint,C.c_uint,C.c_void_p,C.c_void_p]
    def render(style, cell):
        pieces.clear()
        if lib.espeak_SetVoiceByName(style.encode()) or lib.espeak_SetParameter(1,spec['rate_wpm'],0):
            raise RuntimeError('eSpeak NG style or rate rejected')
        source = cell['espeak'].encode()+b'\0'
        if lib.espeak_Synth(source, len(source), 0, 1, 0, 0x101, None, None) or lib.espeak_Synchronize():
            raise RuntimeError('eSpeak NG synchronous synthesis failed')
        return np.frombuffer(b''.join(pieces), dtype='<i2').astype(np.float32) / 32768, frequency
    # libespeak retains the address until shutdown. Keep the Python trampoline alive.
    render.callback = capture
    return render


def neural(assets):
    import torch
    from kokoro import KModel
    spec = PROTOCOL['engines']['kokoro']
    source = HERE.parents[1] / 'automation'
    sys.path.insert(0,str(source))
    import english_kokoro48_recipe as recipe
    packs = json.loads((source/'english_fresh24_protocol.json').read_text())['voice_groups']
    selected = [next(v for v in packs if v['name']==n) for n in spec['source_packs']]
    expected = {CHECKPOINT:spec['model_sha256'],'config.json':recipe.MODEL['config_sha256']}
    for v in selected:
        if v['role']!='train':
            raise ValueError('unexpected source role')
        expected[v['asset_path']]=v['asset_sha256']
    if any(digest(assets/k)!=v for k,v in expected.items()) or md.version('kokoro')!='0.9.4':
        raise ValueError('Kokoro assets or package mismatch')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(120100)
    torch.use_deterministic_algorithms(True)
    model=KModel(repo_id=spec['upstream'],config=str(assets/'config.json'),
                 model=str(assets/CHECKPOINT), disable_complex=False).cpu().float().eval()
    style_packs=[torch.load(assets/v['asset_path'],weights_only=True,map_location='cpu') for v in selected]
    def render(style, cell):
        index=next(i for i,r in enumerate(spec['styles']) if r['id']==style)
        weights=spec['styles'][index]['ratios']
        phones=cell['kokoro']
        if any(ch not in model.vocab for ch in phones):
            raise ValueError('unknown direct symbol')
        ref=sum(w*p[len(phones)-1] for p,w in zip(style_packs,weights))/sum(weights)
        torch.manual_seed(spec['seeds'][index])
        with torch.inference_mode():
            output=model(phones,ref,speed=1.0,return_output=True)
        return output.audio.detach().reshape(-1).numpy(), 24000
    return render


def render_batch(output, assets, prereg):
    output.mkdir(mode=0o700)
    blind=output/'blind'
    blind.mkdir(mode=0o700)
    spec=PROTOCOL['engines']
    items=[(engine, style if isinstance(style,str) else style['id'], cell)
           for engine in ('espeakng','kokoro') for style in spec[engine]['styles'] for cell in PROTOCOL['cells']]
    mapping={secrets.token_hex(16):(engine,style,cell['id']) for engine,style,cell in items}
    put(output/'mapping.json',{'registration':prereg,'mapping':mapping})
    records=[]
    try:
        for engine, factory in [('espeakng',formant),('kokoro',lambda:neural(assets))]:
            generate=factory()
            for clip_id,(kind,style,cell_id) in mapping.items():
                if kind!=engine:
                    continue
                cell=next(x for x in PROTOCOL['cells'] if x['id']==cell_id)
                put(output/(clip_id+'.started.json'),{'synthesis_started':True})
                values,rate=generate(style,cell)
                from math import gcd
                common=gcd(16000,rate)
                converted=resample_poly(values,16000//common,rate//common)
                if len(converted)<640 or len(converted)>10*16000 or not np.isfinite(converted).all() or np.max(np.abs(converted))==0:
                    raise ValueError('invalid full waveform')
                raw=np.rint(np.clip(converted,-1,32767/32768)*32768).astype('<i2').tobytes()
                path=blind/(clip_id+'.wav')
                with wave.open(str(path),'wb') as f:
                    f.setparams((1,2,16000,0,'NONE','not compressed'));f.writeframes(raw)
                record={'id':clip_id,'wav_sha256':digest(path),'pcm_sha256':hashlib.sha256(raw).hexdigest(),
                        'samples':len(raw)//2}
                records.append(record)
                put(output/(clip_id+'.returned.json'),record)
    finally:
        put(output/'generation-status.json',{'returned':len(records),'planned':24})
    if len(records)!=24 or len({r['pcm_sha256'] for r in records})!=24:
        raise RuntimeError('24 complete distinct control waveforms required')
    secrets.SystemRandom().shuffle(records)
    put(blind/'manifest.json',{'schema':1,'sample_rate':16000,'rows':records})
    return digest(blind/'manifest.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('assets',type=Path)
    parser.add_argument('preregistration')
    a=parser.parse_args()
    print(render_batch(a.output,a.assets,a.preregistration))
