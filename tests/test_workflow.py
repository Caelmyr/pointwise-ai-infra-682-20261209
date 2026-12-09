import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from support import add, command, run, sample, train


class TestWorkflow(unittest.TestCase):
    def test_nothing_is_adopted_when_all_allowed_cases_fail(self):
        opened = sample('tie')[:5]
        requests = [*opened, train(), sample('tie')[6] | {'required':['left'],'allow':['right']},
                    command('state'), command('registry'), command('read',ticket='fit'),
                    sample('tie')[6] | {'required':['left'],'allow':['left']}, command('state')]
        process,replies=run(requests)
        self.assertEqual(process.returncode,0,process.stderr)
        self.assertEqual(replies[6]['options'],{'right':['right']})
        self.assertEqual(replies[6]['status'],'held')
        self.assertEqual(replies[7]['weights'],['0','0'])
        self.assertEqual(replies[8]['events'],[])
        self.assertEqual(replies[9]['error'],'unknown_deployment')
        self.assertEqual(replies[10]['axis'],'left')
        self.assertEqual(replies[11]['weights'],replies[10]['weights'])

    def test_reopening_archived_sites_keeps_independent_history(self):
        first = sample('tie')[:5] + [train(), sample('tie')[6]]
        second = [row | {'site':'fixture2'} for row in first[:-1]]
        second += [sample('tie')[6] | {'site':'fixture2','required':['right']}]
        with tempfile.TemporaryDirectory() as directory:
            filename=str(Path(directory)/'built.archive')
            process,built=run(first + second,'--archive',filename)
            self.assertEqual(process.returncode,0,process.stderr)
            self.assertEqual(len(built),14)
            requests=[command('read',ticket='fit'),command('read',site='fixture2',ticket='fit'),
                      command('search',side='probe',device='L'),
                      command('search',site='fixture2',side='probe',device='R'),
                      command('registry',site='fixture2'),{'op':'list'}]
            process,actual=run(requests,'--archive',filename)
            self.assertEqual(process.returncode,0,process.stderr)
            self.assertEqual(actual[0]['acceptances'],built[6]['acceptances'])
            self.assertEqual(actual[1]['acceptances'],built[13]['acceptances'])
            self.assertEqual(actual[3]['first'],'D')
            self.assertEqual(actual[4]['events'][0]['axis'],'right')
            self.assertEqual(actual[5]['sites'],['bench','fixture2'])

    def test_lookup_error_is_atomic_for_batch_and_next_request(self):
        draft=sample('tie')[:5]+[train(),sample('tie')[6] | {'required':['right']}]
        valid={'id':'existing','side':'probe','device':'R'}
        unregistered={'id':'bad','side':'target','device':'absent'}
        requests=[*draft,command('batch-search',lookups=[valid,unregistered]),
                  command('batch-search',lookups=[valid]),command('read',ticket='fit')]
        process,answers=run(requests)
        self.assertEqual(process.returncode,0,process.stderr)
        self.assertEqual(answers[7],{'error':'unknown_device','ok':False})
        self.assertEqual(answers[8]['results'][0]['first'],'D')
        self.assertEqual(answers[9]['acceptances'],answers[6]['acceptances'])
        self.assertEqual(answers[9]['version'],1)

    def test_csv_contains_which_pair_technician_actually_read(self):
        draft=sample('tie')[:5]+[train(),sample('tie')[6] | {'required':['right']}]
        requests=[*draft,command('table',ticket='fit'),command('table',ticket='fit',accepted_only=True),
                  add('target','after',[0,10]),command('search',side='probe',device='R'),
                  command('table',ticket='fit',accepted_only=True)]
        process,result=run(requests)
        self.assertEqual(process.returncode,0,process.stderr)
        full = list(csv.DictReader(io.StringIO(result[7]['csv'])))
        accepted = list(csv.DictReader(io.StringIO(result[8]['csv'])))
        self.assertEqual([row['id'] for row in full],['left','right'])
        self.assertEqual([row['accepted'] for row in full],['0','1'])
        self.assertEqual(result[7]['axis'],'right')
        self.assertEqual(accepted,[full[1]])
        self.assertEqual(result[10]['first'],'after')
        self.assertEqual(result[11],result[8])

    def test_archive_records_no_invalid_training_or_held_release(self):
        first=sample('tie')[:5]
        invalid=train()
        invalid['rows'][1]['id']='one'
        steps=first+[invalid,train(),sample('tie')[6] | {'required':['left','right']},command('state')]
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'bench.archive'
            process,replies=run(steps,'--archive',str(path))
            self.assertEqual(process.returncode,0,process.stderr)
            self.assertEqual(replies[5]['error'],'duplicate_observation')
            self.assertEqual(replies[7]['status'],'held')
            records=list(map(json.loads,path.read_bytes().splitlines()))
            self.assertEqual(len(records),6)
            self.assertEqual([r['command']['op'] for r in records],['open','add','add','add','add','train'])
            self.assertEqual(records[-1]['command']['ticket'],'fit')
            self.assertEqual(records[-1]['result']['pairs'],2)
            self.assertEqual(replies[-1]['version'],0)

    def test_archive_rejects_log_record_without_valid_hash_chain(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'bench.archive'
            process,_=run(sample('tie')[:5] + [train()],'--archive',str(path))
            self.assertEqual(process.returncode,0,process.stderr)
            record_lines=path.read_bytes().splitlines(keepends=True)
            received=json.loads(record_lines[-1])
            received['result']['loss']='7'
            record_lines[-1]=json.dumps(received).encode()+b'\n'
            path.write_bytes(b''.join(record_lines))
            proc,replies=run([{'op':'list'}],'--archive',str(path))
            self.assertEqual(proc.returncode,2)
            self.assertIn(b'bad archive digest',proc.stderr)
            self.assertEqual(replies,[])

    def test_training_record_replays_across_successful_new_installation(self):
        first=sample('tie')[:5] + [train(),sample('tie')[6] | {'required':['right']}]
        appended=[train(),command('training',ticket='fit'),command('training-witness',ticket='fit'),
                  train('next'),command('training-witness',ticket='next'),
                  command('training-witness',ticket='fit',rows=['two','one'])]
        process,replies=run(first+appended)
        self.assertEqual(process.returncode,0,process.stderr)
        self.assertTrue(replies[7]['replay'])
        self.assertEqual(replies[8]['gradient'],replies[5]['gradient'])
        self.assertEqual(replies[9]['from_version'],0)
        self.assertEqual(replies[10]['from_version'],1)
        self.assertEqual([row['positive_score'] for row in replies[11]['rows']],['0','1/2'])
        self.assertEqual([row['id'] for row in replies[12]['rows']],['two','one'])

    def test_truthful_nonempty_catalog_inspection_after_two_changes(self):
        first=sample('tie')[:5] + [train(),sample('tie')[6] | {'required':['right']}]
        following=[train('next'),sample('tie')[6]|{'ticket':'next','required':['right']},
                   command('registry',start=2,stop=3),command('state'),command('registry',start=3,stop=2),
                   command('pair',probe='R',target='D')]
        process,replies=run(first+following)
        self.assertEqual(process.returncode,0,process.stderr)
        self.assertEqual(replies[8]['status'],'deployed')
        self.assertEqual(replies[9]['events'][0]['ticket'],'next')
        self.assertEqual(replies[9]['events'][0]['version'],2)
        self.assertEqual(replies[10]['training_tickets'],['fit','next'])
        self.assertEqual(replies[11]['error'],'bad_version_interval')
        self.assertTrue(replies[12]['mutual'])
        self.assertEqual(replies[12]['backward']['first'],'R')

    def test_rejected_conflicting_device_keeps_actual_current_coordinates(self):
        first=sample('tie')[:5]+[train(),sample('tie')[6]|{'required':['right']}]
        extra=[add('probe','R',[7,0]),command('pair',probe='R',target='D'),
               add('probe','R',[0,1]),command('registry')]
        process,result=run(first+extra)
        self.assertEqual(process.returncode,0,process.stderr)
        self.assertEqual(result[7]['error'],'changed_device')
        self.assertTrue(result[8]['mutual'])
        self.assertTrue(result[9]['replay'])
        self.assertEqual(len(result[10]['events']),1)

    def test_explicit_repeats_do_not_expand_the_archive(self):
        first=sample('tie')[:5]+[train(),sample('tie')[6]|{'required':['right']}]
        repeated = [first[0], first[1], first[5], first[6], command('read',ticket='fit')]
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'repeated.archive'
            process,_=run(first,'--archive',str(path))
            self.assertEqual(process.returncode,0,process.stderr)
            before=path.read_bytes()
            process,output=run(repeated,'--archive',str(path))
            self.assertEqual(process.returncode,0,process.stderr)
            self.assertTrue(all(row['replay'] for row in output[:4]))
            self.assertEqual(output[-1]['axis'],'right')
            self.assertEqual(path.read_bytes(),before)

    def test_valid_continuation_after_empty_catalog_result(self):
        first=[sample('tie')[0],add('probe','L',[1,0]),command('search',side='probe',device='L')]
        extra=[add('target','C',[1,0]),command('pair',probe='L',target='C'),command('state')]
        process,result=run(first+extra)
        self.assertEqual(process.returncode,0,process.stderr)
        self.assertIsNone(result[2]['first'])
        self.assertEqual(result[2]['ties'],[])
        self.assertTrue(result[4]['mutual'])
        self.assertEqual(result[4]['forward']['score'],'0')
        self.assertEqual(result[5]['version'],0)
