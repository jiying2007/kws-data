"""Independent upstream-ABI and speaker-row parity; no waveform or model forward."""
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import List, Tuple
import ast
import ctypes
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
import numpy as np
import torch
import onnx
from safetensors import safe_open

ROOT=Path(__file__).resolve().parent
NEXT=ROOT/'seven/source/next'
UPSTREAM=NEXT/'amphion'
READY=NEXT/'ready16'
COMMIT='26f6883110181f1dbfe95c70a7c7dbaf4de5f42a'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fetch(path):return subprocess.check_output(['git','-C',str(UPSTREAM),'show',COMMIT+':'+path])
def read(p):return json.loads(Path(p).read_text())
sys.path.insert(0,str(READY))
import native
import source

sym_bytes=fetch('text/symbol_table.py')
coll_bytes=fetch('text/text_token_collation.py')
g2p_bytes=fetch('text/g2p_module.py')
utils_bytes=fetch('utils/data_utils.py')
mod=ModuleType('source16_official_symbol_table')
sys.modules[mod.__name__]=mod
exec(compile(sym_bytes,'official/text/symbol_table.py','exec'),mod.__dict__)
namespace={'Path':Path,'List':List,'Tuple':Tuple,'np':np,'torch':torch,'os':os,'re':re,'SymbolTable':mod.SymbolTable}
names={'TextTokenCollator','get_text_token_collater','phoneIDCollation'}
nodes=[n for n in ast.parse(coll_bytes).body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
assert len(nodes)==3
exec(compile(ast.Module(body=nodes,type_ignores=[]),'official/text/text_token_collation.py','exec'),namespace)
nodes=[n for n in ast.parse(utils_bytes).body if isinstance(n,ast.FunctionDef) and n.name=='intersperse']
exec(compile(ast.Module(body=nodes,type_ignores=[]),'official/utils/data_utils.py','exec'),namespace)
g2p=next(n for n in ast.parse(g2p_bytes).body if isinstance(n,ast.ClassDef) and n.name=='G2PModule')
nodes=[n for n in g2p.body if isinstance(n,ast.FunctionDef) and n.name=='to_list']
assert len(nodes)==1
exec(compile(ast.Module(body=nodes,type_ignores=[]),'official/text/g2p_module.py','exec'),namespace)
cfg=SimpleNamespace(preprocess=SimpleNamespace(phone_extractor='espeak'))
coll=namespace['phoneIDCollation'](cfg,symbols_dict_file=str(NEXT/'amphion-symbols.dict'))
official=coll.text_token_colloator
assert native.amphion_model_symbols()==official.idx2token
all_symbols=mod.SymbolTable.from_file(str(NEXT/'amphion-symbols.dict')).symbols
for symbol in all_symbols:
    assert native.amphion_ids([symbol])==namespace['intersperse'](coll.get_phone_id_sequence(cfg,[symbol]),0)
all_at_once=native.amphion_ids(all_symbols)
assert all_at_once==namespace['intersperse'](coll.get_phone_id_sequence(cfg,all_symbols),0)
try:native.amphion_ids(['__UNREGISTERED_PHONE__'])
except KeyError:pass
else:raise AssertionError('unknown token accepted')
programs=[]
lex=read(READY/'lexicon.json')
norm=lambda s:s.replace('ˈ','').replace('ˌ','').replace('ɹ','r').replace('ɡ','g')
separator=SimpleNamespace(separator=SimpleNamespace(word='_',phone='|',syllable='-'))
for role in ['scorer_calibration','scorer_blind']:
    for label,cell in source.cells_for(lex,role).items():
        tokens=native.amphion_tokens(cell)
        groups=[list(group) for is_word,group in itertools.groupby(tokens,lambda t:t!='_') if is_word]
        assert [norm(''.join(group)) for group in groups]==[norm(w) for w in cell['piper'].split()]
        assert [t for t in tokens if t!='_']==cell['amphion']
        explicit='_'.join('|'.join(group) for group in groups)
        assert namespace['to_list'](separator,explicit)==tokens
        expected=namespace['intersperse'](coll.get_phone_id_sequence(cfg,tokens),0)
        req=native.compile_request(native.A,cell,None)
        assert req['tokens']==tokens and req['input_ids']==expected
        assert expected[1]==1 and expected[-2]==2 and expected[::2]==[0]*len(expected[::2])
        programs.append({'role':role,'condition':label,'target_phones':cell['amphion'],'explicit_ipa_words':cell['piper'].split(),
                         'upstream_tokens':tokens,'model_input_ids':expected,'exact_upstream_collator_match':True})

parents=source.roster()
speaker_map=read(NEXT/'amphion-spk2id.json')
with safe_open(str(NEXT/'amphion-model.safetensors'),framework='pt',device='cpu') as file:
    amp=file.get_tensor('emb_g.weight').cpu().numpy()
piper_config=read(native.ASSET/'en_US-libritts-high.onnx.json')
graph=onnx.load(native.ASSET/'en_US-libritts-high.onnx')
pip=onnx.numpy_helper.to_array(next(v for v in graph.graph.initializer if v.name=='emb_g.weight'))
speaker_rows=[]
for parent in parents:
    if parent['engine']==native.E:continue
    identity=parent['source_parent'].split(':',1)[1]
    if parent['engine']==native.A:
        key='hifitts_'+identity;sid=speaker_map[key];weight=amp
    else:
        key='p'+identity;sid=piper_config['speaker_id_map'][key];weight=pip
    assert type(sid)==int and sid==parent['sid'] and 0<=sid<len(weight)
    row=weight[sid].astype('<f4');actual=hashlib.sha256(row.tobytes()).hexdigest()
    assert np.isfinite(row).all() and actual==parent['embedding_row_sha256']
    speaker_rows.append({'engine':parent['engine'],'role':parent['role'],'source_parent':parent['source_parent'],
                         'upstream_speaker_key':key,'upstream_sid':sid,'submitted_sid':parent['sid'],
                         'embedding_row_sha256':actual,'exact_row_match':True})
for engine,n in [(native.A,9),(native.P,6)]:
    selected=[r for r in speaker_rows if r['engine']==engine]
    assert len(selected)==len({r['upstream_sid'] for r in selected})==len({r['embedding_row_sha256'] for r in selected})==n
assert len({r['source_parent'] for r in speaker_rows})==15
cal={r['source_parent'] for r in speaker_rows if r['role']=='scorer_calibration'}
blind={r['source_parent'] for r in speaker_rows if r['role']=='scorer_blind'}
assert cal.isdisjoint(blind)
api=ctypes.CDLL(native.espeakng_loader.get_library_path())
api.espeak_Initialize.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_char_p,ctypes.c_int]
data=Path(native.espeakng_loader.get_data_path())
assert api.espeak_Initialize(2,50,os.fsencode(data.parent),1)>0
api.espeak_SetVoiceByName.argtypes=[ctypes.c_char_p]
api.espeak_SetParameter.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_int]
api.espeak_GetParameter.argtypes=[ctypes.c_int,ctypes.c_int]
render=next(n for n in ast.parse((READY/'native.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='render_native')
control_assignments=[n for n in ast.walk(render) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='controls' for t in n.targets)]
assert len(control_assignments)==1
controls=ast.literal_eval(control_assignments[0].value)
espeak=[]
for parent in parents:
    if parent['engine']!=native.E:continue
    for parameter,value in controls.items():
        if parameter not in (5,6):assert api.espeak_SetParameter(parameter,value,0)==0
    assert api.espeak_SetVoiceByName(('en-us+'+parent['voice']).encode())==0
    assert api.espeak_SetParameter(1,165,0)==0
    actual={parameter:api.espeak_GetParameter(parameter,1) for parameter in controls}
    assert actual==controls
    espeak.append({'source_parent':parent['source_parent'],'selected_voice':parent['voice'],'parameters':{str(k):v for k,v in actual.items()},'synthesis_calls':0})
source_digests={name:sha(READY/name) for name in ['source.py','native.py','lexicon.json']}
report={'schema':'kws-r16-no-wave-source-parity-v1','new_audio_generated':0,'new_model_forward_calls':0,
        'upstream_commit':COMMIT,'official_code_sha256':{p:hashlib.sha256(b).hexdigest() for p,b in [
            ('text/symbol_table.py',sym_bytes),('text/text_token_collation.py',coll_bytes),
            ('text/g2p_module.py',g2p_bytes),('utils/data_utils.py',utils_bytes)]},
        'checked_dictionary_symbols':len(all_symbols),'all_symbols_at_once_checked':True,
        'unknown_symbol_rejected':True,'program_count':len(programs),'programs':programs,
        'speaker_rows':speaker_rows,'amphion_nine_rows_unique':True,'piper_six_rows_unique':True,
        'espeak_native_control_readbacks':espeak,
        'calibration_blind_speaker_overlap':[],'source_files_sha256':source_digests,
        'source_implementation_sha256':source.source_digest()}
out=ROOT/'source16-no-wave-parity.json';out.write_text(json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
print(json.dumps({'report':str(out),'sha256':sha(out),'dictionary_symbols':len(all_symbols),'programs':len(programs),
                  'amphion_rows':9,'piper_rows':6,'source_implementation_sha256':source.source_digest(),
                  'new_audio_generated':0,'new_model_forward_calls':0},indent=2))
