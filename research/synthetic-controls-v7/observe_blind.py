"""Run one pinned native observer exactly once per sealed anonymous waveform."""
import argparse
import ctypes as C
import errno
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import re
import signal
import sys
import wave

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))


def write(path,data):
    with path.open('x') as stream:
        json.dump(data,stream,sort_keys=True,ensure_ascii=False);stream.write('\n')
        stream.flush();os.fsync(stream.fileno())


def hashfile(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def deny_network():
    # Apply before loading libraries, initializing weights, or opening audio.
    lib=C.CDLL('libseccomp.so.2')
    lib.seccomp_init.argtypes=[C.c_uint32];lib.seccomp_init.restype=C.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes=[C.c_char_p];lib.seccomp_syscall_resolve_name.restype=C.c_int
    lib.seccomp_rule_add.argtypes=[C.c_void_p,C.c_uint32,C.c_int,C.c_uint];lib.seccomp_load.argtypes=[C.c_void_p]
    ctx=lib.seccomp_init(0x7fff0000)
    for name in (b'connect',):
        if lib.seccomp_rule_add(ctx,0x00050000|errno.EPERM,lib.seccomp_syscall_resolve_name(name),0):raise RuntimeError('seccomp rule')
    if lib.seccomp_load(ctx):raise RuntimeError('seccomp load')


def verify(provider,weights,manifest,expected_rows=24):
    if platform.python_version()!='3.12.16':raise ValueError('interpreter pin')
    norm=lambda x:re.sub(r'[-_.]+','-',x).lower()
    rows=(BASE/(provider+'.lock')).read_text().splitlines()
    expected={norm(a):b for a,b in (l.split('==') for l in rows if l.strip() and not l.startswith('#'))}
    actual={norm(d.metadata['Name']):d.version for d in md.distributions()}
    if actual!=expected:raise ValueError('complete distribution lock mismatch')
    pins=json.loads((BASE/'pins.json').read_text())[provider]
    for k,v in pins.items():
        f=weights/k
        if f.is_symlink() or hashfile(f)!=v['sha256'] or f.stat().st_size!=v.get('bytes',f.stat().st_size):
            raise ValueError('asset pin: '+k)
    if provider=='parakeet':
        import tarfile
        archive=next(weights.glob('*.tar.gz'))
        with tarfile.open(archive) as tar:
            for m in tar.getmembers():
                if not m.isfile():continue
                native=weights/'extract'/m.name
                with tar.extractfile(m) as f: hd=hashlib.file_digest(f,'sha256').hexdigest()
                if hashfile(native)!=hd: raise ValueError('extracted runtime pin')
    inp=json.loads(manifest.read_text())['rows']
    if len(inp)!=expected_rows or len({r['pcm_sha256'] for r in inp})!=expected_rows or len({r['id'] for r in inp})!=expected_rows:raise ValueError('unique denominator')
    if len(list(manifest.parent.iterdir()))!=expected_rows+1:raise ValueError('unexpected blind inputs')
    for row in inp:
        if set(row)!={'id','pcm_sha256','samples','wav_sha256'} or not re.fullmatch('[a-f0-9]{32}',row['id']):raise ValueError('manifest fields')
        if hashfile(manifest.parent/(row['id']+'.wav'))!=row['wav_sha256']:raise ValueError('input hash preflight')
    return inp


def main():
    parser=argparse.ArgumentParser();parser.add_argument('provider');parser.add_argument('manifest_sha')
    parser.add_argument('--rows',type=int,choices=(8,22,24,32,72,96,144),default=24)
    args=parser.parse_args();p=args.provider
    weights=Path('/weights');manifest=Path('/blind/manifest.json');out=Path('/out')
    if hashfile(manifest)!=args.manifest_sha:raise ValueError('blind manifest hash mismatch')
    for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_DATASETS_OFFLINE'):os.environ[k]='1'
    deny_network()
    rows=verify(p,weights,manifest,args.rows)
    identity=json.loads((BASE/'identities.json').read_text())[p]
    write(out/'preflight.json',{'provider':p,'manifest':args.manifest_sha,'rows':len(rows),
        'identity':identity,'runtime_lock':hashfile(BASE/(p+'.lock')),'network_connect_denied':True,
        'worker_files':{x.name:hashfile(x) for x in BASE.iterdir() if x.is_file()},'training':False})
    if p=='phoneme':
        from native_phone import _load_native
        prep,forward,materialize,lock=_load_native(p,weights,out)
    else:
        from native_text import _load_text
        (prep,forward,materialize),lock=_load_text(p,weights)
    write(out/'model-lock.json',lock)
    for row in rows:
        clip=row['id'];wav=manifest.parent/(clip+'.wav')
        with wave.open(str(wav),'rb') as f:
            if (f.getframerate(),f.getsampwidth(),f.getnchannels(),f.getnframes())!=(16000,2,1,row['samples']):raise ValueError('PCM geometry')
            pcm=f.readframes(f.getnframes())
        if hashlib.sha256(pcm).hexdigest()!=row['pcm_sha256']:raise ValueError('PCM hash')
        geom={'pcm_samples':row['samples'],'full_to_crop_offset_16k':0}
        if p=='phoneme': batch,facts,norm,mask=prep(pcm,geom)
        else: batch=prep(pcm,wav,geom)
        write(out/(clip+'.started.json'),{'input':row['pcm_sha256'],'attempts':1})
        signal.alarm(180)
        try: result=forward(batch)
        finally: signal.alarm(0)
        write(out/(clip+'.returned.json'),{'input':row['pcm_sha256'],'native_return':True})
        if p=='phoneme':
            values,logits=materialize(result,geom)
            (out/(clip+'.f32')).write_bytes(logits)
            value={'normalized_input_sha256':hashlib.sha256(norm).hexdigest(),'mask_sha256':hashlib.sha256(mask).hexdigest(),
                   'logits_sha256':hashlib.sha256(logits).hexdigest(),'tokens':values['phone_tokens'],'frame_ids':values['frame_ids']}
        else:value={'transcript':materialize(result)}
        write(out/(clip+'.capture.json'),{'input':row['pcm_sha256'],**value})
    write(out/'sealed.json',{'rows':[{'id':r['id'],'input':r['pcm_sha256'],'capture':hashfile(out/(r['id']+'.capture.json'))} for r in rows]})


if __name__=='__main__':
    main()
