import json
from pathlib import Path
import tempfile
import unittest

from twinmatch.observations import RequestError
from twinmatch.session import Terminal
from support import add, command, new, operation, requests, run, sample, train


class TestSession(unittest.TestCase):
    def test_duplicate_json_and_next_request(self):
        source=b'{"op":"list","op":"open"}\n' + requests([new(),{'op':'list'}])
        proc,result=run(source)
        self.assertEqual(proc.returncode,0,proc.stderr)
        self.assertEqual(result[0],{'ok':False,'error':'duplicate_json_key'})
        self.assertEqual(result[1]['version'],0)
        self.assertEqual(result[2]['sites'],['bench'])

    def test_invalid_unicode_large_line_and_later_read(self):
        source=b'\xff\n' + b'{' + b' '*262144 + b'}\n' + requests([{'op':'list'}])
        proc,result=run(source)
        self.assertEqual(proc.returncode,0,proc.stderr)
        self.assertEqual([row.get('error') for row in result],['invalid_json','frame_too_large',None])
        self.assertEqual(result[2]['sites'],[])

    def test_archive_cold_read_and_legal_next_training(self):
        # TRAP-60
        with tempfile.TemporaryDirectory() as temp:
            archive=Path(temp)/'bench.archive'
            data=sample('tie')[:5]+[train(),sample('tie')[6]]
            proc,first=run(data,'--archive',str(archive))
            self.assertEqual(proc.returncode,0,proc.stderr)
            self.assertEqual(first[-1]['status'],'deployed')
            rows=[command('read',ticket='fit'),command('training',ticket='fit'),train('next'),command('state')]
            reopened,second=run(rows,'--archive',str(archive))
            self.assertEqual(reopened.returncode,0,reopened.stderr)
            self.assertEqual(second[0]['acceptances'],first[-1]['acceptances'])
            self.assertEqual(second[1]['gradient'],first[5]['gradient'])
            self.assertEqual(second[2]['from_version'],1)
            self.assertEqual(second[3]['training_tickets'],['fit','next'])

    def test_torn_archive_is_rejected_without_more_writes(self):
        with tempfile.TemporaryDirectory() as temp:
            archive=Path(temp)/'bench.archive'
            proc,first=run([new()],'--archive',str(archive))
            self.assertEqual(proc.returncode,0,proc.stderr)
            self.assertEqual(first[0]['site'],'bench')
            with archive.open('ab') as stream:
                stream.write(b'{"hidden":')
            expected=archive.read_bytes()
            other,data=run([{'op':'list'}],'--archive',str(archive))
            self.assertEqual(other.returncode,2)
            self.assertIn(b'incomplete archive record 2',other.stderr)
            self.assertEqual(data,[])
            self.assertEqual(archive.read_bytes(),expected)

    def test_open_capacity_and_separate_device_names(self):
        terminal=Terminal()
        for index in range(16):
            name=f'site{index:02}'
            terminal.route(new(site=name))
            terminal.route(add('probe','sample',[index,0],site=name))
        with self.assertRaisesRegex(RequestError,'site_limit'):
            terminal.route(new(site='extra'))
        terminal.route(operation('close','site00'))
        self.assertEqual(terminal.route(new(site='extra')).value['version'],0)
        self.assertEqual(terminal.route(operation('state','extra')).value['probes'],[])
        self.assertEqual(terminal.route(operation('state','site01')).value['probes'],['sample'])
