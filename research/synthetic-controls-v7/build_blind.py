"""Prepare a label-free worker using native decoding functions from the frozen source."""
import ast
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
AUTOMATION = HERE.parents[1]/'automation'
sys.path.insert(0,str(AUTOMATION))
import english_voxcpm_v7_observe as frozen
import english_kokoro_context32_mask_observe as phone
import english_final_ipa_xlsr_once as ctc
import english_whisper_real_once as whisper
import english_parakeet_real_once as parakeet


def functions(module,names):
    return '\n'.join(inspect.getsource(getattr(module,name)) for name in names)


def build(output):
    output.mkdir(mode=0o700)
    p=json.loads((HERE/'protocol.json').read_text())
    for provider in frozen.PROVIDERS:
        path=AUTOMATION/'runtime-locks'/('voxcpm-'+provider+'.txt')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=p['observer_contract']['runtime_locks'][provider]:
            raise ValueError('runtime registration')
        shutil.copyfile(path,output/(provider+'.lock'))
    pinned={n:frozen._asset_expectations(n) for n in frozen.PROVIDERS}
    (output/'pins.json').write_text(json.dumps(pinned))
    (output/'identities.json').write_text(json.dumps({n:frozen.identity(n) for n in frozen.PROVIDERS}))
    preamble='''from pathlib import Path, PurePosixPath
from itertools import groupby
import hashlib
import json
import math
import os
import subprocess
import sys
import importlib.metadata
ROOT=Path(__file__).resolve().parent
HERE=ROOT
'''
    text=preamble+functions(frozen,['need','_file_pin'])+f'WHISPER_SOURCE_FILES={frozen.WHISPER_SOURCE_FILES!r}\n'
    text+=inspect.getsource(frozen._load_text)
    (output/'native_text.py').write_text(text)
    helpers={
        'english_qwen_asr_real_once':"def lock_model(assets):\n    return assets / 'model'\n",
        'english_whisper_real_once':f"MODEL_SOURCE_COMMIT={whisper.MODEL_SOURCE_COMMIT!r}\ndef pinned_model(assets):\n    return assets / 'small.pt'\n",
        'english_parakeet_real_once':f'RUNTIME={parakeet.RUNTIME!r}\nRUNTIME_TAG={parakeet.RUNTIME_TAG!r}\nRUNTIME_SHA256={parakeet.RUNTIME_SHA256!r}\n'+
             "def verify_runtime(assets):\n    matches=list(assets.glob('extract/*/bin/nemo-speech'))\n    if len(matches)!=1: raise ValueError('native executable')\n    return matches[0], {}\n"+
             f"def verify_gguf(assets):\n    return assets/{parakeet.MODEL_FILE!r}, {{}}\n"}
    for name,src in helpers.items(): (output/(name+'.py')).write_text(src)
    # Use the original native checkpoint load, processor preparation, forward and
    # logits/token materialization. The parent supplies verified read-only assets.
    s=inspect.getsource(phone._load_native)
    a=s.index('    need(folder.is_absolute()'); b=s.index('    files = {}',a)
    s=s[:a]+s[b:]
    old="    ctc, function_sha = ctc_function(regular(HERE / \"english_final_ipa_xlsr_once.py\"))"
    original=inspect.getsource(ctc.ctc_tokens).rstrip()
    if old not in s or hashlib.sha256(Path(ctc.__file__).read_bytes()).hexdigest()!=phone.CTC_HELPER_SHA256:raise ValueError('canonical CTC function')
    # An all-special argmax is a valid acoustic return. Preserve the [] and raw
    # logits so that the final classifier can abstain without another forward.
    guard = "1 <= len(tokens) <= 300"
    if original.count(guard) != 1:
        raise ValueError("unexpected native CTC token validation")
    original = original.replace(guard, "0 <= len(tokens) <= 300")
    s=s.replace(old,"    ctc, function_sha = ctc_tokens, "+repr(hashlib.sha256(original.encode()).hexdigest()))
    source=preamble
    for name in ['SCHEMA','CTC_HELPER_SHA256','RUNTIME_VERSIONS','PROCESSOR_SOURCE_FILES','CONV_KERNEL','CONV_STRIDE','DECODE_CONFIG','OBSERVERS','OBSERVER_FILES']:
        source+=f'{name}={getattr(phone,name)!r}\n'
    source+=functions(phone,['need','sha','canonical','within','regular','put','verify_processor_sources','prepare_native_pcm','frame_geometry'])
    (output/'native_phone.py').write_text(source+original+'\n'+s)
    shutil.copyfile(HERE/'observe_blind.py',output/'observe_blind.py')
    for path in output.glob('*.py'):
        if any(x in path.read_text().lower() for x in ('hey mero','hey vosen','mero-direct','vosen-direct')):
            raise ValueError('candidate exposed to observer')
        ast.parse(path.read_text())


if __name__=='__main__':
    build(Path(sys.argv[1]))
