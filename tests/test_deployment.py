import csv
from io import StringIO
import unittest

from twinmatch.observations import RequestError
from support import add, command, sample, site, train


class TestDeployment(unittest.TestCase):
    def setUp(self):
        self.raw=sample('tie')
        self.terminal=site(self.raw[:5])

    def do(self,request):
        return self.terminal.route(request).value

    def test_releases_one_actual_site_version(self):
        proposal=self.do(train())
        release=self.do(self.raw[6])
        self.assertEqual(release['status'],'deployed')
        self.assertEqual(release['weights'],proposal['alternatives'][release['axis']])
        self.assertEqual(release['version'],1)
        self.assertEqual(self.do(command('state'))['weights'],release['weights'])
        self.assertEqual([row['accepted'] for row in release['acceptances']].count(True),1)

    def test_widening_requirement_after_held_makes_adoption_possible(self):
        # TRAP-14
        self.do(train())
        request=self.raw[6]
        failed=self.do(request|{'required':['left','right']})
        self.assertEqual(failed['status'],'held')
        self.assertEqual(self.do(command('state'))['version'],0)
        adopted=self.do(request|{'required':['right']})
        self.assertEqual(adopted['axis'],'right')
        self.assertEqual(adopted['version'],1)
        self.assertEqual([row['id'] for row in adopted['acceptances'] if row['accepted']],['right'])

    def test_stale_training_cannot_change_an_active_site(self):
        # TRAP-57
        self.do(train('current'))
        self.do(train('pending'))
        orig=self.do(self.raw[6]|{'ticket':'current'})
        with self.assertRaisesRegex(RequestError,'stale_training'):
            self.do(self.raw[6]|{'ticket':'pending'})
        now=self.do(command('state'))
        self.assertEqual(now['version'],1)
        self.assertEqual(now['deployed_tickets'],['current'])
        self.assertEqual(now['weights'],orig['weights'])

    def test_duplicate_deployment_reads_original_after_catalog_change(self):
        self.do(train())
        deployed=self.do(self.raw[6])
        self.do(add('target','late',[4,5]))
        repeated=self.do(self.raw[6])
        self.assertTrue(repeated['replay'])
        self.assertEqual(repeated['acceptances'],deployed['acceptances'])
        self.assertEqual(self.do(command('read',ticket='fit'))['weights'],deployed['weights'])
        self.assertEqual(self.do(command('state'))['version'],1)

    def test_actual_tie_search_does_not_silently_choose(self):
        live=self.do(command('search',side='probe',device='L'))
        self.assertEqual(live['ties'],['C','D'])
        self.assertIsNone(live['first'])
        self.assertEqual(live['score'],'0')
        pair=self.do(command('pair',probe='L',target='C'))
        self.assertFalse(pair['mutual'])
        self.assertEqual(pair['backward']['ties'],['L','R'])

    def test_accepted_csv_and_registry_read_real_selected_axis(self):
        self.do(train())
        deployed=self.do(self.raw[6]|{'allow':['right']})
        table=self.do(command('table',ticket='fit',accepted_only=True))
        summary=self.do(command('registry',start=1,stop=2))
        self.assertEqual(table['axis'],'right')
        self.assertEqual(table['rows'],1)
        row=list(csv.DictReader(StringIO(table['csv'])))[0]
        self.assertEqual((row['probe'],row['target'],row['incoming']),('R','D','R'))
        self.assertEqual(summary['events'][0]['accepted'],['right'])
        self.assertEqual(summary['events'][0]['weights'],deployed['weights'])

    def test_batch_actual_search_preserves_query_order(self):
        self.do(train())
        self.do(self.raw[6]|{'allow':['right']})
        lookups=[{'id':'rear','side':'target','device':'D'},{'id':'front','side':'probe','device':'R'}]
        report=self.do(command('batch-search',lookups=lookups))
        self.assertEqual([row['id'] for row in report['results']],['rear','front'])
        self.assertEqual([row['first'] for row in report['results']],['R','D'])
        self.assertEqual(report['version'],1)
