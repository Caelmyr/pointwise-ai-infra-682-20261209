import json
from pathlib import Path
import subprocess
import sys

from twinmatch.session import Terminal


ROOT = Path(__file__).resolve().parents[1]


def sample(name):
    return [json.loads(row) for row in (ROOT/'sample_data'/f'{name}.jsonl').read_text().splitlines()]


def operation(name, site='bench', **extra):
    return {'op':name, 'site':site, **extra}


def command(name, **kwargs):
    return operation(name, **kwargs)


def new(weights=None, site='bench'):
    return operation('open',site,weights=[0,0] if weights is None else weights)


def add(side,label,features,site='bench'):
    return operation('add',site,side=side,record={'id':label,'features':features})


def train(ticket='fit', capacity=2, rows=None):
    base=sample('tie')[5]
    return {**base,'ticket':ticket,'capacity':capacity,'rows':base['rows'] if rows is None else rows}


def requests(rows):
    return ''.join(json.dumps(row,separators=(',',':'))+'\n' for row in rows).encode()


def run(rows,*args):
    raw = rows if isinstance(rows,bytes) else requests(rows)
    proc = subprocess.run([sys.executable,'-B','-m','twinmatch',*args],cwd=ROOT,input=raw,capture_output=True)
    return proc,[json.loads(line) for line in proc.stdout.splitlines()]


def site(rows):
    terminal=Terminal()
    for row in rows:
        terminal.route(row)
    return terminal
