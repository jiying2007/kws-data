from __future__ import annotations
import json,os,tempfile,unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import voxcpm_observer_recovery as recovery

class RecoveryContractTests(unittest.TestCase):
    def test_runtime_lock_and_deadline_drift_is_rejected(self):
        p=json.loads(recovery.observe.regular(recovery.RECOVERY_PLAN))
        self.assertEqual(len(recovery.verify_runtime_plan(p)),4)
        p['runtime_requirements_sha256']['qwen']='0'*64
        with self.assertRaisesRegex(ValueError,'FROZEN_DEPENDENCY_FILES'):
            recovery.verify_runtime_plan(p)

    def test_fixed_original_source_and_artifact_identity(self):
        p=json.loads(recovery.observe.regular(recovery.RECOVERY_PLAN))
        self.assertEqual(recovery.source_identity(p)["run_id"],"46224271719")
        self.assertEqual(p["source_artifacts"]["blind"]["id"],15294824534)
        self.assertEqual(p["source_artifacts"]["full"]["id"],15295008777)
        self.assertEqual(p["rows"],12)
        self.assertEqual(p["maximum_total_model_calls"],48)
        self.assertFalse(p["training_allowed"])
        self.assertFalse(p["regenerate_tts"])

    def test_recovery_push_requires_exact_frozen_successor(self):
        p=json.loads(recovery.observe.regular(recovery.RECOVERY_PLAN))
        with tempfile.TemporaryDirectory() as t:
            event={"before":p["main_before"],"after":"a"*40,
              "repository":{"private":False,"full_name":"jiying2007/kws-data"}}
            path=Path(t)/"event.json"; path.write_text(json.dumps(event))
            env={"GITHUB_REPOSITORY":"jiying2007/kws-data","GITHUB_SHA":"a"*40,
              "GITHUB_RUN_ID":"123456789","GITHUB_RUN_ATTEMPT":"1","GITHUB_EVENT_NAME":"push",
              "GITHUB_REF":"refs/heads/main","GITHUB_EVENT_PATH":str(path)}
            old={k:os.environ.get(k) for k in env}
            try:
                os.environ.update(env)
                self.assertEqual(recovery.verify_recovery_context(p)["run_id"],"123456789")
                event["before"]="b"*40; path.write_text(json.dumps(event))
                with self.assertRaises(ValueError): recovery.verify_recovery_context(p)
            finally:
                for k,v in old.items():
                    if v is None: os.environ.pop(k,None)
                    else: os.environ[k]=v

    def test_recovery_is_observer_only(self):
        source=Path(recovery.__file__).read_text()
        self.assertNotIn("generate.run(",source)
        self.assertIn("generate.validate_blind_source",source)
        self.assertIn("observe._execute_rows",source)
        self.assertIn('recovery["retry_count"]==0',source)

if __name__=="__main__": unittest.main()
