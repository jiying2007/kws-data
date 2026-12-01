"""Recover the first completed Pico native return and run only the remaining initial calls."""
import argparse
import hashlib
import json
import subprocess
import sys
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from pico_c import R, B, RES, ROOT, read, digest, pinned_remote, canonical, fixed, save

PUBLIC = 'research/ordinary-ipa-auxiliary/pico36/'
CASE = R / 'challenge'
NATIVE = CASE / 'native'
ANON = CASE / 'controls/blind'

def check(condition, reason):
    if not condition:
        raise ValueError(reason)

def phonology(row, reports):
    result = subprocess.check_output([R/'sentence_only', *RES, row['markup']], text=True)
    check(result == reports[row['id']], 'registered non-acoustic SPHO output')
    lines = result.splitlines()
    phrases = [line.split('\t')[1:] for line in lines[:-1]]
    check(all(line.startswith('SYLL\t') for line in lines[:-1]) and
          lines[-1] == 'STOP_AFTER_SPHO\t'+str(len(phrases)), 'six-unit phonology return')
    return [int(v) for syllable in phrases for v in syllable]

def validate(row, sentence_phones, history):
    i = row['id']
    log = NATIVE/(i+'.log')
    first = read(NATIVE/(i+'.started.json'))
    check(first['attempt']==1 and first['scheduling_seed']==row['scheduling_seed'], 'first-call receipt')
    physical = (NATIVE/(i+'.s16')).read_bytes()
    lines = log.read_text().splitlines()
    check(lines[-1]=='EXIT\t0', 'reply did not reach native successful termination')
    fst = [line.split('\t') for line in lines if line.startswith('FST\t')]
    check(len(fst)==len(row['native_words']) and
          all(words[1:4]==['0','xsampa',reg['xsampa']] and list(bytes.fromhex(words[4]))==reg['native_fst_ids']
              for words,reg in zip(fst,row['native_words'])), 'same-call forced dictionary phonemes')
    pam = [list(map(int,line.split('\t')[1:])) for line in lines if line.startswith('PAM\t')]
    pause = read(R/'parameter-check.json')['native_pause_id']
    check([v[0] for v in pam if v[0]!=pause]==sentence_phones, 'same-call PAM versus native sentence allophones')
    check(all(len(v)==6 and sum(v[1:])>0 for v in pam), 'five-state phoneme durations')
    terminal = [r for r in lines if r.startswith('RETURN\t')]
    check(len(terminal)==1, 'single terminal record')
    status, samples, loops, words, phones = map(int,terminal[0].split('\t')[1:])
    ph = hashlib.sha256(physical).hexdigest()
    check(status==200 and samples>320 and loops>0 and (words,phones)==(len(fst),len(pam)) and
          len(physical)==2*samples and any(physical) and ph not in history, 'native PCM, status and exposure')
    return physical,dict(id=i,samples=samples,pcm_sha256=ph),pam

def run(commit, first_only):
    amend = read(R/'sentence-amendment.json')
    for name in ('sentence_only.c','sentence_resume.py','sentence-amendment.json'):
        pinned_remote(commit,PUBLIC+name,R/name)
    original=read(R/'reserve.json')
    check(digest(R/'design.json')==original['input_design_sha256']==amend['private_design_sha256'] and
          digest(R/'sentence_only')==amend['six_unit_parser_binary_sha256'] and
          digest(R/'sentence-dry-36.json')==amend['independent_private_dry_phonology_sha256'] and
          digest(R/'native')==amend['original_producer_binary_sha256'] and
          digest(B/'libttspico.so')==amend['native_engine_library_sha256'] and
          all(digest(f)==amend['original_lingware'][f.name] for f in RES), 'locked inputs')
    check(digest(CASE/'execution.json')==amend['first_execution_sha256'] and
          digest(R/'extended-history-8154.json')==amend['actual_history_8154_sha256'], 'execution and history')
    rows=read(R/'design.json')['rows']; firstid=rows[0]['id']
    dry={r['id']:r['native_report'] for r in read(R/'sentence-dry-36.json')}
    check(len(rows)==len(dry)==len(set(r['id'] for r in rows))==36 and
          canonical(sorted(dry))==original['anonymous_id_set_sha256'], 'registered complete cohort')
    check(all(digest(NATIVE/(firstid+suffix))==v for suffix,v in amend['sealed_original_return'].items()),
          'immutable first return')
    check({f.name.split('.')[0] for f in NATIVE.glob('*.started.json')}=={firstid} and
          not list(NATIVE.glob('*.returned.json')) and not list(ANON.glob('*')), 'unrepeated initial calls only')
    history=set(read(R/'extended-history-8154.json'))
    parsed={r['id']:phonology(r,dry) for r in rows}
    validate(rows[0],parsed[firstid],history)
    if first_only:
        print('Cold verified the already returned original, source FST, postlexical SPHO, PAM and physical PCM. No redraw.')
        return
    save(CASE/'sentence-amendment-execution.json',dict(commit=commit,amendment=digest(R/'sentence-amendment.json'),
         predecessor=digest(CASE/'execution.json'),first_original_cold_readback=True))
    out=[]
    for ix,row in enumerate(rows):
        i=row['id']
        if ix:
            start=NATIVE/(i+'.started.json');raw=NATIVE/(i+'.s16');log=NATIVE/(i+'.log')
            check(not start.exists() and not raw.exists() and not log.exists(), 'refuse any redraw')
            save(start,dict(id=i,attempt=1,scheduling_seed=row['scheduling_seed'],engine_noise_table_ordinal=0,
                 input_design_sha256=original['input_design_sha256']))
            with log.open('x') as stream:
                call=subprocess.run([R/'native','render',*RES,row['markup'],raw],stdout=stream,stderr=subprocess.STDOUT)
            check(call.returncode==0,'native process did not terminate successfully')
        physical,rec,pam = validate(row,parsed[i],history)
        f=ANON/(i+'.wav')
        with wave.open(str(f),'wb') as w:
            w.setparams((1,2,16000,0,'NONE','not compressed'));w.writeframes(physical)
        history.add(rec['pcm_sha256']);rec['wav_sha256']=digest(f);out.append(rec)
        save(NATIVE/(i+'.returned.json'),dict(**rec,native_terminal=200,engine_exit=0,
             native_log_sha256=digest(NATIVE/(i+'.log')),pam_frames=pam,duration_frame_samples=64,
             exact_postlexical_sequence=parsed[i]))
    check(len(history)==8190,'36 disjoint actual exposures')
    fixed(ANON/'manifest.json',dict(rows=out,sample_rate=16000,schema=1))
    print(digest(ANON/'manifest.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--commit',required=True);p.add_argument('--first-only',action='store_true')
    a=p.parse_args();run(a.commit,a.first_only)
