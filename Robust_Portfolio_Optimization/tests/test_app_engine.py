"""Independent application regression tests against saved Gurobi results."""
import unittest
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
import engine as e
from data_access import load_project, read_table, wealth_drawdown, allocation_table

class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.R,cls.F,cls.names,cls.manifest,cls.integer,cls.net,cls.perf=load_project()
        cls.names=cls.names.reindex(cls.R.columns)
        cls.p=e.historical_parameters(cls.R,'2000-01',5)
    def test_data(self):
        self.assertEqual(self.R.shape,(11595,49)); self.assertEqual(len(self.net),6539)
        self.assertLess(self.p.last,pd.Timestamp('2000-01-01'))
        self.assertEqual(self.p.n,1262)
    def test_saved_wealth(self):
        w,d=wealth_drawdown(self.net)
        np.testing.assert_allclose(w.iloc[-1],self.perf.loc[w.columns,'terminal_wealth_100'],rtol=1e-10)
        np.testing.assert_allclose(d.min(),self.perf.loc[d.columns,'max_drawdown'],rtol=1e-10)
    def test_cross_solver_regression(self):
        for kind,stem in [('nominal','markowitz'),('box','robust_box'),('ellipsoid','robust_ellipsoid')]:
            logs=read_table(stem+'_solver_log',dates=True)
            weights=read_table(stem+'_weights',dates=True)
            for month in ['2000-01','2025-12']:
                p=e.historical_parameters(self.R,month,5)
                k=0 if kind=='nominal' else self.manifest['uncertainty'][kind]
                w,log=e.decision(p,kind,self.manifest['risk_aversion'],k,1.,'scipy')
                date=logs.loc[month].index[0]
                self.assertLess(abs(log['objective']-logs.loc[date,'objective']),2e-5)
                np.testing.assert_allclose(w,weights.loc[date].to_numpy(),atol=5e-4)
    def test_capital_and_concentration(self):
        p=e.historical_parameters(self.R,'2025-12',3)
        w,log=e.decision(p,'ellipsoid',5.,1.,.1,'scipy')
        self.assertLessEqual(w.max(),.10000001)
        for capital in [0,1.01,12345.67,100000,1e9]:
            df=allocation_table(capital,w,self.names,p,e)
            self.assertEqual(len(df),49)
            self.assertEqual(round(df.Allocation_USD.sum(),2),capital)
            self.assertTrue((df.Allocation_USD>=0).all())
    def test_integer(self):
        w,log=e.decision(self.p,'box',2.,.5,.25,'scipy',4,.02)
        self.assertTrue(log['within_tolerance']); self.assertEqual(log['selected'],4)
        self.assertAlmostEqual(log['objective'],.25379339,places=6)
    def test_invalid(self):
        with self.assertRaises(ValueError): e.decision(self.p,'box',2.,.5,.01,'scipy')
        with self.assertRaises(ValueError): e.decision(self.p,'ellipsoid',2.,.5,.25,'scipy',4,.02)
        with self.assertRaises(ValueError): e.decision(self.p,'box',2.,.5,.25,'scipy',3,.02)
        with self.assertRaises(ValueError): e.historical_parameters(self.R,'2027-01')
    def test_equal(self):
        w,log=e.decision(self.p,'equal',2.,0.,1.)
        np.testing.assert_allclose(w,np.full(49,1/49))
        self.assertEqual(log['backend'],'rule')

if __name__=='__main__':
    with threadpool_limits(limits=1): unittest.main(verbosity=2)
