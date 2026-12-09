from fractions import Fraction as F
import unittest

from twinmatch.observations import Acceptance, Measurement, RequestError, TrainingOrder, stored_number, vector, wire
from support import command, train


class TestObservations(unittest.TestCase):
    def test_validates_literal_shape_and_number(self):
        detector = Measurement.load({'id':'detector_41','features':['-2/4', 0]})
        self.assertEqual(detector.tag,'detector_41')
        self.assertEqual(detector.feature,(F(-1,2),F(0)))
        for item in (True,1.2,{},'1/0','two',1<<80):
            with self.subTest(item=item),self.assertRaisesRegex(RequestError,'bad_number'):
                vector([item,0])

    def test_wide_stored_output_remains_exact(self):
        # TRAP-09
        value=F(10**4400+9,10**4234+3)
        text=wire(value)
        self.assertEqual(stored_number(text),value)
        self.assertEqual(text.split('/')[0][-4:],'0009')
        self.assertEqual(text.split('/')[1][-4:],'0003')
        for invalid in ('1/0','2/2','1/','00','½',False):
            with self.subTest(value=invalid),self.assertRaises(RequestError):
                stored_number(invalid)

    def test_training_rows_keep_identity_and_orientation(self):
        order=TrainingOrder.load(train(capacity=1))
        self.assertEqual(order.capacity,1)
        self.assertEqual(order.key,'fit')
        self.assertEqual([row.origin for row in order.rows],['a','b'])
        self.assertEqual(order.rows[0].probe,(F(1),F(0)))
        self.assertEqual(order.rows[1].target,(F(0),F(1)))

    def test_duplicate_training_ids_refused(self):
        request=train()
        request['rows'][1]['id']=request['rows'][0]['id']
        with self.assertRaisesRegex(RequestError,'duplicate_observation'):
            TrainingOrder.load(request)

    def test_bad_margin_and_bad_rate_are_refused(self):
        for field,value in [('margin',0),('margin',129),('rate',0),('rate','9/8')]:
            request=train()
            request[field]=value
            with self.subTest(field=field,value=value),self.assertRaisesRegex(RequestError,'bad_learning_settings'):
                TrainingOrder.load(request)

    def test_noninteger_batch_capacity_refused(self):
        for value in (True,'2',0,129):
            with self.subTest(value=value),self.assertRaisesRegex(RequestError,'bad_integer'):
                TrainingOrder.load(train(capacity=value))

    def test_acceptances_preserve_distinct_case_and_device_names(self):
        values=[{'id':'a','probe':'Lab-1','target':'Ref-2'},{'id':'b','probe':'Lab-1','target':'Ref-3'}]
        result=Acceptance.load_many(values)
        self.assertEqual([item.key for item in result],['a','b'])
        self.assertEqual(result[1].target,'Ref-3')
        with self.assertRaisesRegex(RequestError,'duplicate_acceptance'):
            Acceptance.load_many([values[0],values[0]])

    def test_device_key_does_not_trim_or_fold(self):
        alpha = Measurement.load({'id':'Aaa','features':[1,2]})
        other = Measurement.load({'id':'aaa','features':[1,2]})
        self.assertNotEqual(alpha,other)
        for bad in (' alpha','alpha ','π','12bench','x'*41):
            with self.subTest(key=bad),self.assertRaisesRegex(RequestError,'bad_key'):
                Measurement.load({'id':bad,'features':[1,2]})
