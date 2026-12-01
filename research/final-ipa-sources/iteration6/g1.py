"""Authenticate a sealed composite score batch and apply the registered synthetic G1 gates."""
from collections import Counter
from importlib.metadata import version
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CAL, BLIND = 'scorer_calibration', 'scorer_blind'

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def canonical(value):
    raw=json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()

def require(value, explanation):
    if not value:
        raise ValueError(explanation)

def save(path, obj):
    with path.open('x',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)
        f.write('\n')

def dependencies():
    old=HERE/'native-verification'
    sys.path[:0]=[str(old/'automation'),str(old/'research/aligned-ipa-v2')]
    spec=importlib.util.spec_from_file_location('g1_native_readback',old/'research/aligned-ipa-v2/evaluate.py')
    native=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    sys.path.insert(0,str(HERE/'core'))
    import cstrict
    return native,cstrict

def verify_registration(a):
    reg=read(a.registration)
    require(sha(a.registration)==a.registration_sha and reg['schema']=='kws-g1-source-registration-v6' and reg['training_authority'] is False,'new source registration')
    require(sha(HERE/'MODEL.json')==reg['scorer_sha256'] and sha(HERE/'protocol.json')==reg['protocol_sha256'],'public model and protocol')
    for name,digest in read(HERE/'MODEL.json')['files'].items():
        require(sha(HERE/name)==digest,'registered component changed: '+name)
    cfg=read(HERE/'protocol.json')
    for name,pin in cfg['verification_files'].items():
        require(sha(HERE/name)==pin,'registered verification dependency: '+name)
    require(all(version(k)==v for k,v in cfg['analysis_runtime'].items()),'numerical runtime')
    require(reg['worker_sha256']==cfg['worker_sha256'],'native worker')
    require(sha(a.prefix)==reg['history_prefix_file_sha256']==cfg['prior_exposure_sha256'],'original exposure prefix')
    prefix=read(a.prefix)
    require(prefix==sorted(set(prefix)) and len(prefix)==reg['history_prefix_count']==cfg['prior_exposure_count'],'original exposure count')
    require(sha(a.challenge)==reg['development_challenge_manifest_sha256'] and reg['development_challenge_design_sha256']==cfg['development_challenge_design_sha256'],'development source identity')
    ch=read(a.challenge)['rows']
    ids=sorted(r['id'] for r in ch); added={r['pcm_sha256'] for r in ch}
    require(len(ch)==len(set(ids))==len(added)==reg['development_challenge_pcm_count']==36 and canonical(ids)==cfg['development_challenge_ids_sha256'],'challenge roster')
    require(set(prefix).isdisjoint(added) and sha(a.history)==reg['historical_pcm_sha256'],'disjoint source history')
    history=read(a.history)
    require(history==sorted(set(prefix)|added) and len(history)==reg['historical_pcm_count']==8190,'complete exposure history')
    jobs=reg['preregistered']
    require(set(jobs)=={BLIND,CAL} and jobs[CAL]['planned']==72 and jobs[BLIND]['planned']==144,'G1 design size')
    designs={q['design_sha256'] for q in jobs.values()}
    require(len(designs)==2 and not designs.intersection(cfg['excluded_designs']),'new design identities')
    return reg,cfg,set(history)

def read_batch(a,role,reg,cfg,history,native):
    run=a.study/role
    path=run/'composite/anonymous.json'
    if role==a.role:
        require(sha(path)==a.predictions_sha,'anonymous output pin')
    scores=read(path)
    manifest=run/'controls/blind/manifest.json'
    grammar=run/'composite/open-phones.json'
    require(scores['manifest_sha256']==sha(manifest) and scores['model_manifest_sha256']==reg['scorer_sha256']
            and scores['common_open_sha256']==sha(grammar),'anonymous inputs, common grammar and model')
    # Recompute measurements from the original four-provider packets. The second
    # encoder view is independently derived from the same hashed acoustic weights.
    # Both subprocesses only receive the anonymous waveform directory.
    with tempfile.TemporaryDirectory(prefix='kws-g1-cold-') as folder:
        cold=Path(folder)
        subprocess.run([run/'runtime/phoneme/bin/python','-IB',HERE/'components/encode_middle.py',
            '--source',manifest.parent,'--weights',run/'weights/phoneme','--manifest-sha',sha(manifest),
            '--output',cold/'middle'],check=True)
        locked_args=[] if role==CAL else ['--thresholds',a.study/CAL/'assessment/THRESHOLDS.json']
        subprocess.run([sys.executable,'-B',HERE/'score.py','score','--manifest',manifest,'--audio-dir',manifest.parent,
            '--emissions',run/'observations/phoneme','--emission-names','id','--middle',cold/'middle',
            '--middle-seal',cold/'middle/sealed.json','--open-phones',grammar,'--workers','2',
            '--output',cold/'score.json',*locked_args],check=True)
        cold_rows=read(cold/'score.json')['rows']
        require(cold_rows==scores['rows'],'cold replay of sealed anonymous scores from originals')

    for provider,pin in cfg['native_initialization_sha256'].items():
        require(sha(run/'observations'/provider/'model-lock.json')==pin,'original initialization')
    pcms,captures,emissions,_=native.verify_native(run,native.ROLES[role],reg['worker_sha256'])
    require(not history.intersection(pcms.values()),'exposed PCM')
    rows=scores['rows'];measurements={r['id']:r for r in rows}
    require(len(rows)==len(measurements)==len(pcms) and set(measurements)==set(pcms),'anonymous score identities')
    for i,r in measurements.items():
        require(r['pcm_sha256']==pcms[i] and r['logits_sha256']==emissions[i],'original native output identity')
        require(r['middle_sha256']==sha(run/'composite/middle'/(pcms[i]+'.f16')),'internal encoder evidence')
        require(r['eligible']==bool(r['core_eligible'] and r['prefix_pass'] and r.get('target_support',{}).get(r['winner'],True)),'composite eligibility')
    require(sha(run/'design.json')==reg['preregistered'][role]['design_sha256'],'pre-enrolled mapping')
    design=read(run/'design.json')
    require(read(grammar)==design['open_phones'],'common anonymous grammar')
    engines,families=native.validated_design(design,role,reg)
    require({r['id'] for r in design['rows']}==set(pcms),'enrolled IDs')
    return dict(design=design,pcms=pcms,captures=captures,measures=measurements,engines=engines,
                families=families,parents=sorted({r['parent_id'] for r in design['rows']}),scores_sha=sha(path))

def calibration(batch,reg,core):
    rows=batch['design']['rows']
    m=[batch['measures'][r['id']] for r in rows]
    cuts,counts=core.fit(rows,m)
    return dict(schema='kws-sixth-calibration-v1',scorer=reg['scorer_sha256'],thresholds=cuts,counts=counts,
                **{k:reg[k] for k in ('scorer_sha256','protocol_sha256','worker_sha256','historical_pcm_sha256')},
                calibration_design_sha256=reg['preregistered'][CAL]['design_sha256'],
                engines=batch['engines'],families=batch['families'],parents=batch['parents'],
                ids=sorted(batch['pcms']),pcm=sorted(batch['pcms'].values()),
                receipt_set_sha256=canonical(batch['captures']),anonymous_sha256=batch['scores_sha'])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('study','registration','prefix','history','challenge','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--registration-sha',required=True);p.add_argument('--predictions-sha',required=True)
    p.add_argument('--role',choices=(CAL,BLIND),required=True)
    p.add_argument('--calibration-lock-sha',help='raw SHA256 independently published before blind synthesis')
    a=p.parse_args()
    reg,cfg,history=verify_registration(a);native,core=dependencies()
    cal=read_batch(a,CAL,reg,cfg,history,native)
    lock=calibration(cal,reg,core)
    if a.role==CAL:
        require(a.calibration_lock_sha is None,'unexpected reused calibration')
        batch=cal
    else:
        locked=a.study/CAL/'assessment/THRESHOLDS.json'
        require(lock['thresholds'] and sha(locked)==a.calibration_lock_sha and read(locked)==lock,'new calibration replay and public threshold pin')
        batch=read_batch(a,BLIND,reg,cfg,history,native)
        for old,new in ((cal['pcms'],batch['pcms']),(cal['pcms'].values(),batch['pcms'].values()),
                        (cal['families'],batch['families']),(cal['parents'],batch['parents'])):
            require(set(old).isdisjoint(new),'source reuse across formal stages')
        require(set(batch['engines'])-set(cal['engines']),'one wholly new blind engine')
    design=batch['design'];rows=design['rows']
    common=dict(role=a.role,batch_id=design['batch_id'],
                **{k:reg[k] for k in ('scorer_sha256','protocol_sha256','worker_sha256')})
    stats=dict(planned_rows=len(rows),receipt_count=4*len(rows),source_registration_sha256=a.registration_sha,
               design_sha256=reg['preregistered'][a.role]['design_sha256'],anonymous_sha256=batch['scores_sha'])
    parent=a.output.parent
    parent.mkdir(parents=True,exist_ok=True)
    require(not a.output.exists(),'assessment already exists')
    with tempfile.TemporaryDirectory(dir=parent) as temp:
        stage=Path(temp)/'verified';stage.mkdir(mode=0o700)
        if a.role==CAL:
            save(stage/'CALIBRATION.json',dict(schema='kws-composite-calibration-v6',passed=lock['thresholds'] is not None,
                 counts=lock['counts'],receipt_set_sha256=lock['receipt_set_sha256'],**stats,**common))
            if lock['thresholds'] is None:
                stage.rename(a.output);return 2
            save(stage/'THRESHOLDS.json',lock)
        evidence=[]
        for truth in rows:
            i=truth['id'];m=batch['measures'][i]
            decision='OTHER' if m['open_id'] is not None else core.decide(m,lock['thresholds'])
            if a.role==BLIND:
                require(decision==m['g1_decision'],'sealed decision versus calibrated operating point')
            evidence.append(dict(id=i,condition_id=truth['condition_id'],acoustic_id=decision,open_condition_id=m['open_id'],
                                 pcm_sha256=batch['pcms'][i],receipt_sha256=batch['captures'][i]))
        packet=dict(schema='kws-composite-evidence-v6',**common,rows=evidence,rows_sha256=canonical(evidence),thresholds_sha256=canonical(lock))
        save(stage/'FINAL_IPA_EVIDENCE.json',packet)
        save(stage/'PRIVATE_CONFUSION.json',native.frozen.private_counts(design,evidence))
        success=True
        if a.role==BLIND:
            gate=native.frozen.gates(design,packet,stats['design_sha256'])
            gate.update(stats);gate.update(schema='kws-composite-gate-v6',worker_sha256=reg['worker_sha256'],condition_denominators=dict(Counter(r['condition_id'] for r in evidence)),
                       target_non_target_denominator=dict.fromkeys(native.s.TARGETS,132),decisions=dict(Counter(r['acoustic_id'] for r in evidence)),missing=0)
            save(stage/'GATE.json',gate);success=gate['passed']
        stage.rename(a.output)
    return 0 if success else 2

if __name__=='__main__':
    raise SystemExit(main())
