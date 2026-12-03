"""Recreate a published R17 G1 decision and hand a passing result to the first VoxCPM comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

MODEL_PIN='ccbc4c64392814009219731f3c0234ed1a20af471183cfb3916fce40dd50f291'
PROTOCOL_PIN='536974f7578873aa1179d021050b1d84233dac276d7d52e34727a70df839ffdf'
NAMES={'MERO','MIRO','NERO','MEMO','VOSEN','VOZEN','BOSEN_S','BOSEN_Z'}
TARGETS={'MERO','VOSEN'}

def need(check, message):
    if not check:raise ValueError(message)

def frozen_identity():
    need(type(MODEL_PIN) is str and type(PROTOCOL_PIN) is str and re.fullmatch('[a-f0-9]{64}',MODEL_PIN)
         and re.fullmatch('[a-f0-9]{64}',PROTOCOL_PIN), 'R17 intake template is not frozen')

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def git(repo,*args):
    return subprocess.check_output(['git','-C',str(repo),*args])

def revision(ref):
    rev,separator,name=ref.partition(':')
    need(separator and re.fullmatch('[a-f0-9]{40}',rev) and name and not name.startswith('/') and '..' not in name.split('/'),'fixed main commit:path required')
    return rev

def prior(repo,earlier,later):
    left,right=revision(earlier),revision(later)
    need(left!=right,'calibration and subsequent blind result require separate commitments')
    git(repo,'merge-base','--is-ancestor',left,right)

def public_result(document,gatefile,registration_ref,calibration_ref):
    raw=gatefile.read_bytes()
    if raw==document:return
    public=json.loads(document)
    gate=read(gatefile)
    need(public.get('gate_file_sha256')==hashlib.sha256(raw).hexdigest() and public.get('gate')==gate
         and public.get('registration_commit')==revision(registration_ref)
         and public.get('calibration_commit')==revision(calibration_ref)
         and public.get('threshold_lock_file_sha256')==gate.get('thresholds_sha256')
         and public.get('training_authority') is False,'public summary, cut, or registered decision differs')

def domain_counts(gate,expected_engines):
    need(gate.get('role')=='scorer_blind' and gate.get('passed') is True and
         gate.get('planned_rows')==144 and gate.get('receipt_count')==576,'formal blind scale or verdict')
    need(gate.get('target_non_target_denominator')=={k:132 for k in TARGETS},'non-target denominators')
    counts=gate['counts'];false=counts['target_false_accepts'];eng=counts['by_engine'];own=counts['own_supported']
    need(set(false)==TARGETS and all(type(v)is int and v==0 for v in false.values()),'wrong target acceptance')
    need(set(own)==NAMES and len(expected_engines)==2 and set(eng)==set(expected_engines)
         and all(set(e)==NAMES for e in eng.values()),'registered engines and names')
    for name,actual in own.items():
        each=[v[name] for v in eng.values()]
        need(type(actual)is int and 10<=actual<=12 and all(type(v)is int and 4<=v<=6 for v in each)
             and sum(each)==actual,'per-name total and per-engine floor')
    dec=gate['decisions']
    need(set(dec)<=NAMES|{'UNKNOWN','OTHER'} and all(type(n)is int and n>=0 for n in dec.values())
         and sum(dec.values())==144,'complete decision counts')
    need(all(dec.get(n,0)>=own[n] for n in NAMES) and all(dec.get(n,0)==own[n] for n in TARGETS),
         'aggregate decisions disagree with passing counts')

def bind(gate,registration,thresholds,registration_sha,threshold_sha,protocol,manifest_pin):
    frozen_identity()
    need(gate['protocol_sha256']==registration['protocol_sha256']==PROTOCOL_PIN and
         gate['scorer_sha256']==registration['scorer_sha256']==MODEL_PIN,'different scorer or protocol generation')
    need(thresholds['schema']=='kws-contrast-pronunciation-r17-calibration-v1' and thresholds['scorer']==MODEL_PIN
         and gate['thresholds_sha256']==threshold_sha and gate['source_registration_sha256']==registration_sha,'cohort and cut binding')
    design=registration['preregistered']['scorer_blind']
    need(gate['design_sha256']==design['design_sha256'] and gate['batch_id']==design['batch_id'] and
         gate['source_manifest_sha256']==manifest_pin and gate['worker_sha256']==registration['worker_sha256']==protocol['worker_sha256'],'study input binding')
    need(re.fullmatch('[a-f0-9]{64}',gate.get('upstream_anonymous_sha256','')) is not None, 'original upstream R13 evidence binding')
    engines={p['engine'] for p in protocol['future_parent_roster'] if p['role']=='scorer_blind'}
    domain_counts(gate,engines)

def cli():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('study','history','repo','formal','candidate','weights','english-weights','encoder-python','scorer-python','thresholds','output'):
        p.add_argument('--'+key,type=Path,required=True)
    for key in ('registration-ref','calibration-ref','blind-result-ref'):
        p.add_argument('--'+key,required=True)
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    frozen_identity()
    need(not a.output.exists(),'preexisting admission receipt')
    need(sha(a.formal/'protocol.json')==PROTOCOL_PIN and sha(a.candidate/'MODEL.json')==MODEL_PIN,'unexpected verifier or model identity')
    protocol=read(a.formal/'protocol.json')
    for name,digest in protocol['verification_files'].items():
        need(sha(a.formal/name)==digest,'unregistered verifier source '+name)
    # An arbitrary git checkout is not a trust root. Check a protected origin/main mirror of the data repository.
    url=git(a.repo,'remote','get-url','origin').decode().strip()
    need(url in ('https://github.com/jiying2007/kws-data','https://github.com/jiying2007/kws-data.git','git@github.com:jiying2007/kws-data.git') or
         re.fullmatch(r'https://git\.chatgpt-team\.site/(?:[^/?#]+/)*jiying2007/kws-data(?:\.git)?',url),'expected origin of verified data repository')
    for ref in [a.registration_ref,a.calibration_ref,a.blind_result_ref]:
        git(a.repo,'merge-base','--is-ancestor',revision(ref),'refs/remotes/origin/main')
    prior(a.repo,a.registration_ref,a.calibration_ref)
    prior(a.repo,a.calibration_ref,a.blind_result_ref)
    with tempfile.TemporaryDirectory() as td:
        work=Path(td)/'cold'
        options=['study','history','repo','candidate','weights','english_weights','encoder_python','scorer_python','thresholds','registration_ref','calibration_ref','workers']
        cmd=[sys.executable,'-B',str(a.formal/'verify_g1.py'),'evaluate','--output',str(work),'--verification-attempt',str(a.output.with_name(a.output.name+'.verification-attempt'))]
        for name in options:cmd+=['--'+name.replace('_','-'),str(getattr(a,name))]
        # This reruns both study roles through all four receipt chains and the model's cold inference.
        subprocess.run(cmd,check=True)
        gatefile=work/'GATE.json'
        public_result(git(a.repo,'show',a.blind_result_ref),gatefile,a.registration_ref,a.calibration_ref)
        gate=read(gatefile);regpath=a.study/'registration.json'
        bind(gate,read(regpath),read(a.thresholds),sha(regpath),sha(a.thresholds),protocol,
             sha(a.study/'scorer_blind/controls/blind/manifest.json'))
        receipt=dict(schema='kws-r17-g1-admission-v1',role='scorer_blind',next_roles=['voxcpm_targets','voxcpm_nears'],
                     registration_ref=a.registration_ref,calibration_ref=a.calibration_ref,blind_result_ref=a.blind_result_ref,
                     gate_sha256=sha(gatefile),thresholds_sha256=sha(a.thresholds),scorer_sha256=MODEL_PIN,protocol_sha256=PROTOCOL_PIN,
                     source_manifest_sha256=gate['source_manifest_sha256'],upstream_anonymous_sha256=gate['upstream_anonymous_sha256'],counts=gate['counts'],planned_rows=144,receipt_count=576,training_authority=False)
        with a.output.open('x') as f:json.dump(receipt,f,sort_keys=True,indent=2);f.write('\n')
    return 0
if __name__=='__main__':
    try:raise SystemExit(cli())
    except (ValueError,KeyError,OSError,subprocess.CalledProcessError) as e:
        print(str(e),file=sys.stderr);raise SystemExit(2)
