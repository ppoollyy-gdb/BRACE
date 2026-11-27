"""Reference truth, controlled cardinalities, and independent corruption invariants."""
import unittest

import numpy as np

from ...dataset.util.reference_constraint_protocol import (
    Config,build_rules,case,diagnose,inject_errors,instantiate,participation)
from ..core.wide_scale_benchmark import evaluate


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(123)
        cls.discovery = rng.normal(size=(400,8))
        cls.selection = rng.normal(size=(100,8))
        cls.reference = rng.normal(size=(300,8))
        # Deliberately include a normal reference regime change; never project it.
        cls.reference[200:,3] += 12

    def test_cardinalities_and_reference_truth(self):
        for minimum,maximum in ((3,5),(4,4),(4,6)):
            for target in (1.,1.5,2.):
                with self.subTest(minimum=minimum,maximum=maximum,target=target):
                    rules = build_rules(self.discovery,self.selection,self.reference,
                                        Config(row_arity_min=minimum,row_arity_max=maximum,
                                               row_participation_target=target))
                    rows = [r for r in rules if r.kind=='row']
                    self.assertTrue(all(minimum<=len(r.attrs)<=maximum for r in rows))
                    degrees = participation(rules,8)
                    self.assertTrue(((degrees>=1)&(degrees<=2)).all())
                    self.assertEqual(int(degrees.sum()),sum(len(r.attrs) for r in rows))
                    self.assertEqual(len(rules)-len(rows),16)
                    self.assertTrue(all(max(r.lags)<=2 for r in rules))
                    report = diagnose(self.reference,self.reference,np.zeros_like(self.reference,bool),rules)
                    self.assertEqual(report['reference_max_violation'],0)
                    system = instantiate(self.reference,self.reference,rules,fixed_scale=np.ones(8))
                    self.assertEqual(evaluate(system,system.clean)['max_rms'],0)

    def test_unchanged_original(self):
        saved = self.reference.copy()
        rules = build_rules(self.discovery,self.selection,self.reference,Config())
        for pattern in ('noise','replacement','segment','mixed3'):
            dirty,mask,_ = case(self.reference,rules,5,.1,pattern)
            self.assertEqual(int(mask.sum()),round(.1*self.reference.size))
            np.testing.assert_array_equal(mask,abs(dirty-self.reference)>1e-9)
        np.testing.assert_array_equal(saved,self.reference)

    def test_k_and_rule_independence_of_injection(self):
        rules = build_rules(self.discovery,self.selection,self.reference,Config())
        a,_,ma = case(self.reference,rules,5,.1,'mixed3',k=.025)
        b,_,mb = case(self.reference,rules,5,.1,'mixed3',k=.1)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(ma['case_id'],mb['case_id'])
        other = build_rules(self.discovery,self.selection,self.reference,
                            Config(row_participation_target=2.,temporal_order=1))
        c,_,_ = case(self.reference,other,5,.1,'mixed3')
        np.testing.assert_array_equal(a,c)

    def test_density_zero_and_row_units(self):
        for pattern in ('noise','replacement','segment','mixed3'):
            dirty,mask,_ = inject_errors(self.reference,5,0,pattern)
            np.testing.assert_array_equal(dirty,self.reference)
            self.assertFalse(mask.any())
        for pattern in ('noise','replacement'):
            _,mask,meta = inject_errors(self.reference,5,.1,pattern,unit='row_together')
            self.assertEqual(int(mask.sum()),30*8)
            self.assertEqual(int(mask.any(1).sum()),30)
            self.assertTrue(np.array_equal(mask.all(1),mask.any(1)))

    def test_replacement_skips_constant_attributes_but_keeps_exact_density(self):
        reference = self.reference.copy()
        reference[:, 2] = 7.0
        dirty, mask, meta = inject_errors(reference, 31, .1, 'replacement')
        self.assertEqual(int(mask.sum()), round(reference.size * .1))
        self.assertFalse(mask[:, 2].any())
        self.assertEqual(meta['injected_cells'], int(mask.sum()))

    def test_invalid_controls(self):
        for config in (Config(row_arity_min=1),Config(row_arity_min=5,row_arity_max=3),
                       Config(temporal_order=3),Config(row_participation_target=3)):
            with self.assertRaises(ValueError):
                build_rules(self.discovery,self.selection,self.reference,config)
        with self.assertRaises(ValueError):
            inject_errors(self.reference,5,.6,'noise')
        with self.assertRaises(ValueError):
            inject_errors(np.ones((300,8)),5,.1,'replacement')

    def test_different_attribute_counts(self):
        rng = np.random.default_rng(321)
        for m in (6,17,38,64):
            with self.subTest(m=m):
                discovery = rng.normal(size=(200,m))
                selection = rng.normal(size=(80,m))
                reference = rng.normal(size=(120,m))
                rules = build_rules(discovery,selection,reference,Config())
                degree = participation(rules,m)
                self.assertTrue(((degree>=1)&(degree<=2)).all())
                self.assertEqual(len([r for r in rules if r.kind!='row']),2*m)

    def test_manual_fallback_is_explicit(self):
        rules = build_rules(np.ones((100,8)),np.ones((50,8)),self.reference,Config())
        self.assertTrue(any(r.origin=='manual' for r in rules if r.kind=='row'))
        self.assertTrue((participation(rules,8)>=1).all())


if __name__=='__main__':
    unittest.main()
