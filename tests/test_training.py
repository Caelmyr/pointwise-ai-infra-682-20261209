from fractions import Fraction as F
import unittest

from twinmatch.observations import TrainingOrder
from twinmatch.training import score, train as compute, witness

from support import command, train


class TestTraining(unittest.TestCase):
    def test_exact_signed_scoring(self):
        self.assertEqual(score((F(3,5),F(2)),(F(-1,3),F(1,2)),(F(5),F(4))),3)

    def test_serial_action_records_exact_pair_delta(self):
        proposal=compute(TrainingOrder.load(train()),0,(F(0),F(0)))
        record=proposal.read()
        self.assertEqual(record['gradient'],['-1/2','-1/2'])
        self.assertEqual(record['alternatives'],{'left':['1/2','0'],'right':['0','1/2']})
        self.assertEqual(record['loss'],'1')
        self.assertEqual(record['pairs'],2)
        self.assertEqual(record['violations'],2)

    def test_margin_equality_has_no_change(self):
        proposal=compute(TrainingOrder.load(train()),2,(F(1),F(1)))
        self.assertEqual(proposal.trial.loss,0)
        self.assertEqual(proposal.trial.gradient,(0,0))
        self.assertEqual(proposal.trial.comparisons,2)
        self.assertEqual(proposal.trial.violations,0)
        self.assertEqual(proposal.read()['from_version'],2)

    def test_completely_identical_origins_leave_weights(self):
        request=train(capacity=2)
        request['rows'][1]['origin']='a'
        proposal=compute(TrainingOrder.load(request),0,(F(0), F(1)))
        self.assertEqual(proposal.read()['pairs'],0)
        self.assertEqual(proposal.read()['alternatives'],{'left':['0','1'],'right':['0','1']})

    def test_weights_are_single_axis_alternatives(self):
        proposal=compute(TrainingOrder.load(train()),7,(F(1,24),F(-1,24)))
        left,right=proposal.alternatives
        self.assertEqual(left[1],F(-1,24))
        self.assertEqual(right[0],F(1,24))
        self.assertGreater(left[0],F(1,24))
        self.assertGreater(right[1],F(-1,24))
        self.assertEqual(proposal.read()['from_version'],7)

    def test_partial_final_batch_keeps_true_sizes(self):
        request=train()
        row=request['rows'][0]
        request['rows'] += [{**row,'id':'three'},{**row,'id':'four'},{**row,'id':'five'}]
        proposal=compute(TrainingOrder.load(request),0,(F(0),F(0)))
        self.assertEqual(proposal.read()['batch_sizes'],[2,2,1])
        self.assertEqual(len(proposal.order.rows),5)

    def test_source_witness_uses_requested_order_and_original_model(self):
        proposal=compute(TrainingOrder.load(train()),0,(F(2),F(-3)))
        result=witness(proposal,command('training-witness',ticket='fit',rows=['two','one']))
        rows=result['rows']
        self.assertEqual([row['id'] for row in rows],['two','one'])
        self.assertEqual([row['positive_score'] for row in rows],['-3','2'])
        self.assertEqual([row['different_origin_rows'] for row in rows],[1,1])
        self.assertEqual(result['origins'],[{'id':'a','rows':1},{'id':'b','rows':1}])
