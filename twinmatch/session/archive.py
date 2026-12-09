"""Serialize settled command history without rerunning superseded numerical decisions."""

import fcntl
import hashlib
import os
from pathlib import Path

from twinmatch.deployment import Edition
from twinmatch.observations import RequestError, TrainingOrder, stored_number
from twinmatch.training import AXES, ProbeStep, Proposal


SEED=b'twinmatch-history-v1'
MAX_RECORD=2_097_152


def digest(data):
    return hashlib.sha256(data).hexdigest()


class ArchiveError(RuntimeError):
    pass


def stored_vector(value):
    one, two = value
    return stored_number(one),stored_number(two)


def restore_training(site, request, result):
    order = TrainingOrder.load(request)
    if order.key in site.models or result['ticket'] != order.key or result['from_version'] != site.version:
        raise ArchiveError('training revision differs in historical receipt')
    trial = ProbeStep(stored_number(result['loss']),stored_vector(result['gradient']),result['pairs'],result['violations'])
    alternatives = tuple(stored_vector(result['alternatives'][axis]) for axis in AXES)
    proposal = Proposal(order,site.version,site.live,trial,alternatives,tuple(result['batch_sizes']))
    if {'replay':False,**proposal.read()} != result:
        raise ArchiveError('training record has irregular fields')
    site.models[order.key] = proposal


def restore_deployment(site, request, result):
    ticket,cases,required,allowed = site.propose(request)
    proposal = site.proposal(ticket)
    axis = result['axis']
    weights = stored_vector(result['weights'])
    if ticket in site.editions or proposal.revision != site.version or result['version'] != site.version + 1:
        raise ArchiveError('deployment revision differs in historical receipt')
    if axis not in allowed or weights != proposal.alternatives[AXES.index(axis)]:
        raise ArchiveError('historical deployment changed its installed weights')
    rows = result['acceptances']
    if len(rows) != len(cases):
        raise ArchiveError('historical deployment changed its recorded cases')
    for case, row in zip(cases,rows):
        if (row['id'],row['probe'],row['target']) != (case.key,case.probe,case.target):
            raise ArchiveError('historical deployment changed its recorded identity')
    passed = [row['id'] for row in rows if row['accepted']]
    if not passed or not required.issubset(passed) or sorted(passed) != result['options'][axis]:
        raise ArchiveError('historical deployment changed its recorded qualifications')
    edition = Edition(ticket,axis,site.version+1,weights,tuple(rows))
    if {'replay':False,'options':result['options'],**edition.read()} != result:
        raise ArchiveError('deployment record has irregular fields')
    site.version = edition.site_version
    site.live = weights
    site.editions[ticket] = ((cases,required,allowed),edition)


class Archive:
    def __init__(self, path, terminal, read, encode):
        self.path = Path(path)
        self.terminal = terminal
        self.read = read
        self.encode = encode
        self.chain = digest(SEED)
        self.handle = None
        self.records = 0

    def __enter__(self):
        self.handle = self.path.open('a+b')
        try:
            fcntl.flock(self.handle,fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.restore()
        except BaseException:
            self.handle.close()
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.handle.close()
        self.handle = None

    def restore(self):
        self.handle.seek(0)
        while line := self.handle.readline(MAX_RECORD + 1):
            if len(line) > MAX_RECORD or not line.endswith(b'\n'):
                raise ArchiveError(f'incomplete archive record {self.records+1}')
            try:
                record = self.read(line)
                if set(record) != {'prior','command','result','digest'} or record['prior'] != self.chain:
                    raise ArchiveError('broken archive chain')
                expected = digest(self.encode({key:value for key,value in record.items() if key != 'digest'}))
                if record['digest'] != expected:
                    raise ArchiveError('bad archive digest')
                self.apply(record['command'],record['result'])
            except (TypeError,ValueError,KeyError,AttributeError) as error:
                raise ArchiveError(f'bad archive record {self.records+1}') from error
            self.chain = expected
            self.records += 1

    def apply(self, command, result):
        operation = command['op']
        if operation == 'train':
            restore_training(self.terminal.sites[command['site']],command,result)
        elif operation == 'deploy':
            restore_deployment(self.terminal.sites[command['site']],command,result)
        else:
            restored = self.terminal.route(command)
            if not restored.changed or restored.value != result:
                raise ArchiveError('archived device change differs from original settlement')

    def append(self, command, result):
        record = {'prior':self.chain,'command':command,'result':result}
        signature = digest(self.encode(record))
        line = self.encode({**record,'digest':signature}) + b'\n'
        if len(line) > MAX_RECORD:
            raise ArchiveError('archive record too large')
        position = self.handle.tell()
        try:
            self.handle.write(line)
            self.handle.flush()
            os.fsync(self.handle.fileno())
        except OSError:
            self.handle.seek(position)
            self.handle.truncate(position)
            self.handle.flush()
            raise
        self.chain = signature
        self.records += 1
