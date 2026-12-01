import json
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import acoustic


def feature(winner, margin, eligible=True):
    return dict(winner=winner, margin=margin, eligible=eligible, open_id=None)


class Qualification(unittest.TestCase):
    def test_freeze_matches_packaged_numeric_files(self):
        lock = json.loads((HERE / 'development-challenge-lock.json').read_bytes())
        self.assertEqual(acoustic.scorer_hash(), lock['scorer_sha256'])
        self.assertEqual(acoustic.ctc.file_hash(acoustic.REGISTRY), lock['protocol_sha256'])
        acoustic.parameters()

    def test_incomplete_waveform_abstains(self):
        measured = acoustic.prepare(np.zeros(720), np.zeros((2,392)), ('x',)*392, {})
        self.assertEqual(acoustic.decide(acoustic.project(measured), {}), ('UNKNOWN', None))

    def test_registered_open_and_missing_agreement(self):
        f = feature('MERO', 12, False)
        self.assertEqual(acoustic.decide(f, {'MERO': -100}), ('UNKNOWN', None))
        f['open_id'] = 'PARTIAL'
        self.assertEqual(acoustic.decide(f, {'MERO': -100}), ('OTHER', 'PARTIAL'))

    def test_per_name_first_zero_error_grid_point(self):
        rows = [dict(engine=e, condition_id=k) for e,k in
                [('a','MERO'),('b','MERO'),('a','PARTIAL'),('b','VOZEN')]]
        points = [feature('MERO',4),feature('MERO',3),feature('MERO',.7),feature('VOZEN',2)]
        thresholds, counts = acoustic.fit(rows, points)
        self.assertEqual(thresholds['MERO'],1)
        self.assertEqual(thresholds['VOZEN'],-100)
        self.assertEqual(counts['best_worst_engine_named_support'],1)
        self.assertEqual(acoustic.decide(points[2],thresholds),('UNKNOWN',None))


if __name__ == '__main__':
    unittest.main()
