"""Regression checks on data-free score acceptance and fixed grid tie ordering."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import acoustic as model
def sample(name,margin):
    return dict(winner=name,margin=margin,registered_open_margin=.3,ctc_open_id=None,
                complete_open_score=1.,family_margin=1.,unconstrained_margin=-.2,complete_deletion_margin=.2)
class Qualification(unittest.TestCase):
    def test_incomplete_signal_abstains(self):
        f=model.project(model.prepare(np.zeros(720),np.zeros((2,392)),('x',)*392,{}))
        self.assertEqual(model.decide(f,{}),('UNKNOWN',None))
    def test_conflicting_open_and_name(self):
        f=sample('MERO',12);f['ctc_open_id']='HEY'
        self.assertEqual(model.decide(f,{}),('OTHER','HEY'))
    def test_first_zero_error_grid_combination(self):
        rows=[dict(engine=e,condition_id=c) for e,c in [('a','MERO'),('b','MERO'),('a','HEY'),('b','VOSEN')]]
        f=[sample('MERO',4),sample('MERO',4),sample('MERO',.1),sample('VOSEN',.25)]
        t,n=model.fit(rows,f)
        self.assertEqual(t['MERO'],.2)
        self.assertEqual(t['VOSEN'],0)
        self.assertEqual(n['best_worst_engine_named_support'],1)
        self.assertEqual(model.decide(f[2],t),('UNKNOWN',None))
    def test_zero_worst_source_is_rejected(self):
        rows=[dict(engine=e,condition_id=c) for e,c in [('a','MERO'),('b','MERO')]]
        f=[sample('MERO',4),sample('OTHER',0)]
        self.assertIsNone(model.fit(rows,f)[0])
if __name__=='__main__':unittest.main()
