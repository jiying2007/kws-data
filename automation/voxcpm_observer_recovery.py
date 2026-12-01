"""One-shot recovery of four blind observers over an already-generated VoxCPM source packet.

The prior observer jobs made zero forward calls because Python -S hid venv packages.
This runner deliberately uses the active venv site-packages and never invokes TTS.
"""
from __future__ import annotations
import argparse, json, os, re, shutil, signal, subprocess, time, platform
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
AUTOMATION=ROOT/"automation"
sys.path.insert(0,str(AUTOMATION))
import english_voxcpm_v7_generate as generate
import english_voxcpm_v7_observe as observe
RECOVERY_PLAN=ROOT/".github/triggers/voxcpm-v7-observer-recovery-plan.json"
PILOT_PLAN=ROOT/".github/triggers/voxcpm-v7-pilot-plan.json"
RUNTIME_PYTHON="3.12.16"
INSTALL_TIMEOUT_SECONDS=900
OBSERVER_TIMEOUT_SECONDS=3000
MIN_DISK_BYTES=10*1024**3
MIN_MEMORY_BYTES=6*1024**3

def bounded_process(command, *, env, log, timeout, check):
    """A deadline owns the complete process group, including native children."""
    with Path(log).open('ab') as stream:
        process=subprocess.Popen(command,env=env,stdout=stream,stderr=subprocess.STDOUT,
                                 start_new_session=True)
        try:
            code=process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            process.wait()
            raise
    if check and code!=0:
        raise subprocess.CalledProcessError(code,command)
    return subprocess.CompletedProcess(command,code)

def resource_snapshot(path):
    memory={}
    for line in Path('/proc/meminfo').read_text().splitlines():
        fields=line.split()
        if fields[0] in ('MemTotal:', 'MemAvailable:'):
            memory[fields[0].rstrip(':')]=int(fields[1])*1024
    return {'cpu_count':os.cpu_count(), 'disk_free_bytes':shutil.disk_usage(path).free,
            'memory_total_bytes':memory.get('MemTotal'),
            'memory_available_bytes':memory.get('MemAvailable')}

def verify_runtime_plan(plan):
    need(plan.get('runtime_python')==RUNTIME_PYTHON
         and plan.get('install_timeout_seconds')==INSTALL_TIMEOUT_SECONDS
         and plan.get('observer_process_timeout_seconds')==OBSERVER_TIMEOUT_SECONDS,
         'FROZEN_RUNTIME_AND_DEADLINES')
    measured={provider:observe.sha(observe.regular(
        AUTOMATION/'runtime-locks'/('voxcpm-'+provider+'.txt'))) for provider in observe.PROVIDERS}
    need(plan.get('runtime_requirements_sha256')==measured,'FROZEN_DEPENDENCY_FILES')
    return measured

def run_all(blind_root, output_root, asset_root, environment_root):
    """Bounded stdlib supervisor; each model runs once in its own pinned venv.

    Installation/model output stays in private logs. This entry point cannot
    regenerate audio, open full source labels or repeat a started observer.
    """
    recovery=json.loads(observe.regular(RECOVERY_PLAN))
    verify_recovery_context(recovery)
    verify_runtime_plan(recovery)
    need(platform.python_version()==RUNTIME_PYTHON,'FIXED_RECOVERY_PYTHON')
    observe.source_check(json.loads(observe.regular(PILOT_PLAN)))
    identity=source_identity(recovery)
    source_root=Path(blind_root).absolute()
    _,rows=generate.validate_blind_source(source_root,identity)
    need(len(rows)==12,'EXACT_REUSED_TWELVE_SOURCE_ROWS')
    # Both representations must contain the same immutable PCM samples.
    for row in rows:
        pcm,_,_=generate.inspect_wav(observe.regular(source_root/row['wav_path']))
        need(pcm==observe.regular(source_root/row['pcm_path']),'WAV_PCM_BYTE_EQUALITY')
    output,assets,environments=(Path(p).absolute() for p in (output_root,asset_root,environment_root))
    roots=(output,assets,environments,source_root)
    for i,path in enumerate(roots):
        need(not any(p.is_symlink() for p in (path,*path.parents)),'NO_RUNTIME_SYMLINK')
        for other in roots[i+1:]:
            need(path!=other and path not in other.parents and other not in path.parents,'SEPARATE_RUNTIME_ROOTS')
    for path in (output,assets,environments):
        need(not path.exists() and path.parent.is_dir(),'FRESH_RUNTIME_ROOT')
        path.mkdir(mode=0o700)
    outcomes={}
    for provider in observe.PROVIDERS:
        work=environments/provider;work.mkdir(mode=0o700)
        log=work/'private-runtime.log'
        venv=work/'venv'
        stage='resource_preflight'
        outcome='UNKNOWN'
        failure_code=None
        code=None
        started=time.monotonic()
        resources=resource_snapshot(work)
        observe.write(work/'ENVIRONMENT_STARTED.json',{
            'schema':'voxcpm-recovery-environment-v1','provider':provider,
            'python_version':platform.python_version(),'resources':resources,
            'install_attempts':1,'install_timeout_seconds':INSTALL_TIMEOUT_SECONDS,
            'observer_timeout_seconds':OBSERVER_TIMEOUT_SECONDS,'automatic_retries':0})
        env=dict(os.environ)
        env.update({'PIP_RETRIES':'0','PIP_TIMEOUT':'60','PIP_DISABLE_PIP_VERSION_CHECK':'1',
                    'PIP_NO_INPUT':'1','PIP_INDEX_URL':'https://pypi.org/simple',
                    'HF_HOME':str(work/'hf'),'HUGGINGFACE_HUB_CACHE':str(work/'hf/hub'),
                    'HF_HUB_DISABLE_XET':'1','HF_HUB_DISABLE_TELEMETRY':'1',
                    'HF_HUB_DOWNLOAD_TIMEOUT':'60','HF_HUB_ETAG_TIMEOUT':'20',
                    'TORCH_HOME':str(work/'torch'),'XDG_CACHE_HOME':str(work/'cache'),
                    'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false'})
        def install(command):
            remaining=INSTALL_TIMEOUT_SECONDS-(time.monotonic()-started)
            need(remaining>0,'DEPENDENCY_INSTALL_DEADLINE')
            bounded_process(command,env=env,log=log,check=True,timeout=remaining)
        try:
            need(resources['disk_free_bytes']>=MIN_DISK_BYTES,'INSUFFICIENT_DISK')
            need(type(resources['memory_available_bytes']) is int
                 and resources['memory_available_bytes']>=MIN_MEMORY_BYTES,'INSUFFICIENT_MEMORY')
            stage='dependency_install'
            install([sys.executable,'-I','-m','venv',str(venv)])
            python=str(venv/'bin/python')
            pip=[python,'-I','-m','pip','install','--no-cache-dir','--no-deps',
                 '--disable-pip-version-check','--no-input','--no-build-isolation']
            install(pip+['pip==25.3','setuptools==78.1.0','wheel==0.45.1'])
            if provider!='parakeet':
                cpu=['torch==2.9.1+cpu']
                if provider in ('qwen','whisper'):cpu.append('torchaudio==2.9.1+cpu')
                install(pip+['--index-url','https://download.pytorch.org/whl/cpu']+cpu)
            lock=AUTOMATION/'runtime-locks'/('voxcpm-'+provider+'.txt')
            # Source builds use these same frozen runtime/build packages. No
            # separate build-isolation resolver can download unfrozen versions.
            if provider in ('qwen','whisper'):
                build=['numpy==2.5.5']
                if provider=='qwen':build.append('cython==3.3.2')
                install(pip+build)
            install(pip+['-r',str(lock)])
            stage='dependency_validation'
            install([python,'-I','-m','pip','check'])
            stage='observer_execution'
            completed=bounded_process([python,'-I','-B',str(Path(__file__).resolve()),
                '--run','--provider',provider,'--blind-source',str(source_root),
                '--output',str(output/provider),'--assets',str(assets/provider)],
                env=env,log=log,check=False,timeout=OBSERVER_TIMEOUT_SECONDS)
            code=completed.returncode
            outcome='PROCESS_RETURNED' if code==0 else 'PROCESS_FAILED'
            failure_code=None if code==0 else 'OBSERVER_PROCESS_FAILED'
        except subprocess.TimeoutExpired:
            outcome='TIMEOUT'
            failure_code='OBSERVER_TIMEOUT' if stage=='observer_execution' else 'DEPENDENCY_INSTALL_TIMEOUT'
        except subprocess.CalledProcessError as exc:
            code=exc.returncode
            outcome='DEPENDENCY_FAILED'
            failure_code='DEPENDENCY_VALIDATION_FAILED' if stage=='dependency_validation' else 'DEPENDENCY_INSTALL_FAILED'
        except Exception as exc:
            outcome='ENVIRONMENT_BLOCKED'
            failure_code=str(exc) if str(exc) in ('INSUFFICIENT_DISK','INSUFFICIENT_MEMORY') else 'UNKNOWN'
        finally:
            # Never turn a killed/partial observer directory into a zero-call result.
            if not (output/provider).exists():
                (output/provider).mkdir(mode=0o700)
                observe.write(output/provider/'UNOBSERVED.json',{
                    'stage':provider,'run':identity,'command_step_outcome':'failure',
                    'has_terminal_result':False,'diagnostic_only':True,
                    'training_allowed':False,'retry_count':0,
                    'missing_terminal_is_zero':False,'actual_model_calls':None,
                    'environment_stage':stage,'environment_status':outcome,
                    'failure_code':failure_code,
                    'resources':resources})
            observe.write(work/'ENVIRONMENT_FINISHED.json',{
                'schema':'voxcpm-recovery-environment-v1','provider':provider,
                'stage':stage,'status':outcome,'process_returncode':code,
                'failure_code':failure_code,
                'elapsed_seconds':round(time.monotonic()-started,3),
                'resources_after':resource_snapshot(work),'automatic_retries':0})
            for disposable in (venv,assets/provider,work/'hf',work/'torch',work/'cache'):
                if disposable.exists():shutil.rmtree(disposable)
        outcomes[provider]={'status':outcome,'stage':stage}
    return {'schema':'voxcpm-recovery-supervisor-v1','providers':outcomes,
            'source_run_id':identity['run_id'],'automatic_retries':0}

def need(value,reason):
    if not value: raise ValueError(reason)

def current_identity():
    return {"repository":os.environ.get("GITHUB_REPOSITORY"),"commit":os.environ.get("GITHUB_SHA"),
      "run_id":os.environ.get("GITHUB_RUN_ID"),"run_attempt":os.environ.get("GITHUB_RUN_ATTEMPT"),
      "event":os.environ.get("GITHUB_EVENT_NAME")}

def verify_recovery_context(plan):
    actual=current_identity()
    need(plan.get("enabled") is True and plan.get("repository")=="jiying2007/kws-data","RECOVERY_ENABLED_REPOSITORY")
    need(actual["repository"]==plan["repository"] and actual["event"]=="push" and actual["run_attempt"]=="1"
      and os.environ.get("GITHUB_REF")=="refs/heads/main","FIRST_PUBLIC_RECOVERY_PUSH")
    need(re.fullmatch(r"[0-9a-f]{40}",actual["commit"] or "") and re.fullmatch(r"[1-9][0-9]*",actual["run_id"] or ""),"CURRENT_PUSH_IDENTITY")
    event=observe.read(os.environ["GITHUB_EVENT_PATH"])
    need(event.get("before")==plan["main_before"] and event.get("after")==actual["commit"]
      and event.get("repository",{}).get("private") is False
      and event.get("repository",{}).get("full_name")==actual["repository"],"EXACT_PUBLIC_RECOVERY_SUCCESSOR")
    return actual

def source_identity(plan):
    identity=plan["source_run"]
    need(identity=={"repository":"jiying2007/kws-data","commit":"665db462623ef877dd62e98ae2f96734d4fb6c08",
      "run_id":"46224271719","run_attempt":"1","event":"push"},"FROZEN_ORIGINAL_SOURCE_RUN")
    return identity

def run(provider,blind_root,output_root,asset_root):
    recovery=json.loads(observe.regular(RECOVERY_PLAN))
    verify_recovery_context(recovery)
    verify_runtime_plan(recovery)
    pilot=json.loads(observe.regular(PILOT_PLAN))
    observe.source_check(pilot)
    need(provider in observe.PROVIDERS and provider in recovery["providers"],"FIXED_RECOVERY_PROVIDER")
    need(recovery["retry_count"]==0 and recovery["maximum_calls_per_observer"]==12
      and recovery["maximum_total_model_calls"]==48 and recovery["training_allowed"] is False
      and recovery["calibration_locked_bytes_opened"] is False and recovery["automatic_expansion"] is False,
      "RECOVERY_BUDGET_AND_RESEARCH_ONLY")
    identity=source_identity(recovery)
    source_root=Path(blind_root).absolute()
    source,rows=generate.validate_blind_source(source_root,identity)
    need(len(rows)==recovery["rows"]==12,"EXACT_REUSED_TWELVE_SOURCE_ROWS")
    source_sha=observe.sha(observe.regular(source_root/"BLIND_SOURCE.json"))
    output=Path(output_root).absolute(); assets=Path(asset_root).absolute()
    for path in (output,assets):
        need(not path.exists() and path.parent.is_dir() and not any(p.is_symlink() for p in (path,*path.parents)),
          "FRESH_PRIVATE_RECOVERY_DIRECTORY")
    need(output!=source_root and output not in source_root.parents and source_root not in output.parents
      and assets!=source_root and assets not in source_root.parents and source_root not in assets.parents
      and assets!=output and assets not in output.parents and output not in assets.parents,
      "RECOVERY_SOURCE_OUTPUT_ASSET_SEPARATION")
    output.mkdir(mode=0o700)
    ledger=observe.initial_rows(rows)
    observe.write(output/"STARTED.json",{"schema":observe.SCHEMA,"provider":provider,"run":identity,
      "source_sha256":source_sha,"denominator":12,"maximum_calls":12,**observe.FLAGS})
    failure=None
    previous=signal.signal(signal.SIGALRM,lambda signum,frame: (_ for _ in ()).throw(TimeoutError("OBSERVER_DEADLINE")))
    try:
        observe.write(output/"MODEL_LOAD_STARTED.json",{"provider":provider,"actual_forward_attempts":0})
        signal.alarm(840)
        loaded=observe._load(provider,assets,output)
        signal.alarm(0)
        backend,lock=(loaded[:3],loaded[3]) if provider=="phoneme" else loaded
        observe.write(output/"MODEL_LOCK.json",lock)
        signal.alarm(2040)
        observe._execute_rows(provider,source_root,rows,output,identity,source_sha,backend,ledger)
        signal.alarm(0)
    except BaseException as exc:
        failure=type(exc).__name__+": "+str(exc)[:2000]
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM,previous)
        if assets.exists(): shutil.rmtree(assets)
    result=observe._finish(output,provider,ledger,identity,source_sha,failure)
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source-check",action="store_true")
    ap.add_argument("--run",action="store_true")
    ap.add_argument("--run-all",action="store_true")
    ap.add_argument("--provider",choices=observe.PROVIDERS)
    ap.add_argument("--blind-source",type=Path)
    ap.add_argument("--output",type=Path)
    ap.add_argument("--assets",type=Path)
    ap.add_argument("--environment-root",type=Path)
    a=ap.parse_args()
    if a.source_check:
        recovery=json.loads(observe.regular(RECOVERY_PLAN)); observe.source_check(json.loads(observe.regular(PILOT_PLAN)))
        verify_runtime_plan(recovery)
        need(recovery["source_artifacts"]["blind"]["id"]==15294824534 and recovery["source_artifacts"]["full"]["id"]==15295008777,
          "FROZEN_SOURCE_ARTIFACT_IDS")
        print(json.dumps({"status":"SOURCE_ONLY","providers":observe.PROVIDERS,"model_calls":0,"tts_calls":0},sort_keys=True)); return
    if a.run_all:
        need(not a.run and not a.provider and a.blind_source and a.output and a.assets and a.environment_root,
             'RECOVERY_SUPERVISOR_ARGUMENTS')
        print(json.dumps(run_all(a.blind_source,a.output,a.assets,a.environment_root),sort_keys=True));return
    need(a.run and a.provider and a.blind_source and a.output and a.assets,"RECOVERY_RUN_ARGUMENTS")
    result=run(a.provider,a.blind_source,a.output,a.assets)
    print(json.dumps({"provider":a.provider,"status":result["status"],"actual_forward_attempts":result["actual_forward_attempts"],
      "native_forward_returns":result["native_forward_returns"],"completed_count":result["completed_count"]},sort_keys=True))
if __name__=="__main__": main()
