"""Verify the updated public Pico source exclusion before delegating the original one-shot renderer."""
import argparse,hashlib,os,subprocess,sys
from pathlib import Path
from pico_c import R,ROOT,read,digest,pinned_remote
PUBLIC='research/ordinary-ipa-auxiliary/pico36/'
def main():
 p=argparse.ArgumentParser()
 for key in ('source-commit','candidate-commit','candidate-repository-path','candidate-file','threshold-repository-path','threshold-file'):p.add_argument('--'+key,required=True)
 p.add_argument('--check-only',action='store_true')
 a=p.parse_args()
 for c in (a.source_commit,a.candidate_commit):
    assert len(c)==40 and all(i in '0123456789abcdef' for i in c)
 reg=R/'reserve.json';extension=R/'execution-supplement.json'
 history=R/'extended-history-8154.json'
 pending=read(extension)
 for local,remote in ((reg,'registration.json'),(extension,'execution-supplement.json'),(R/'open-phones-canonical.json','open-phones.json'),(Path(__file__),'pico_execute.py')):
    pinned_remote(a.source_commit,PUBLIC+remote,local)
 assert digest(reg)==pending['registered_source_sha256'] and digest(history)==pending['execution_exclusion_sha256'] and len(set(read(history)))==pending['execution_exclusion_count']
 assert digest(R/'design.json')==pending['private_36_input_design_sha256']
 assert digest(ROOT/'pico_c.py')==read(reg)['source_implementation_sha256'] and digest(Path(__file__))==pending['runner_sha256']
 assert digest(R/'native.c')==pending['native_callback_source_sha256'] and digest(R/'native')==pending['native_callback_binary_sha256']
 pinned_remote(a.candidate_commit,a.candidate_repository_path,Path(a.candidate_file))
 pinned_remote(a.candidate_commit,a.threshold_repository_path,Path(a.threshold_file))
 if a.check_only:
    print('Verified source, exact 8154 historical PCM exclusions, candidate and operating-point bytes; no acoustic call.')
    return
 command=[sys.executable,'-B',str(ROOT/'pico_c.py'),'render','--source-commit',a.source_commit,'--source-repository-path',PUBLIC+'registration.json',
          '--candidate-commit',a.candidate_commit,'--candidate-repository-path',a.candidate_repository_path,'--candidate-file',a.candidate_file,
          '--threshold-repository-path',a.threshold_repository_path,'--threshold-file',a.threshold_file,'--additional-history',str(history)]
 subprocess.run(command,check=True)
if __name__=='__main__':
    os.umask(0o077);main()
