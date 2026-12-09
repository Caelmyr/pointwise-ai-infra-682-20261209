"""Route independent sites through the command-line service."""

import argparse
import json
import sys

from .archive import Archive, ArchiveError
from twinmatch.deployment import batch_search, comparison, deployment_table, registry
from twinmatch.observations import RequestError, key, members, vector
from twinmatch.deployment import Reply, Site
from twinmatch.training import witness


MAX_SITES = 16
MAX_FRAME = 128 * 1024


class Terminal:
    def __init__(self):
        self.sites = {}

    def route(self, request):
        if not isinstance(request,dict):
            raise RequestError('not_an_object')
        operation = request.get('op')
        if operation == 'list':
            members(request, ('op',))
            return Reply({'sites':sorted(self.sites)})
        ident = key(request.get('site'))
        if operation == 'open':
            return self.open(ident,request)
        if ident not in self.sites:
            raise RequestError('unknown_site')
        site = self.sites[ident]
        if operation == 'close':
            members(request, ('op','site'))
            del self.sites[ident]
            return Reply({'closed':ident},True)
        if operation == 'add':
            members(request, ('op','site','side','record'))
            changed = site.devices.register(request['side'], request['record'])
            return Reply({'registered':request['record']['id'],'side':request['side'],'replay':not changed},changed)
        if operation == 'train':
            return site.stage(request)
        if operation == 'deploy':
            return site.adopt(request)
        if operation in ('read','training'):
            members(request, ('op','site','ticket'))
            tag = key(request['ticket'])
            return Reply(site.read(tag) if operation == 'read' else site.proposal(tag).read())
        if operation == 'training-witness':
            return Reply(witness(site.proposal(key(request.get('ticket'))), request))
        if operation == 'search':
            members(request, ('op','site','side','device'))
            return Reply({'version':site.version, **site.devices.search(request['side'],request['device'],site.live)})
        if operation == 'pair':
            members(request, ('op','site','probe','target'))
            return Reply({'version':site.version,**comparison(site.devices,key(request['probe']),key(request['target']),site.live)})
        if operation == 'batch-search':
            return Reply(batch_search(site,request))
        if operation == 'table':
            return Reply(deployment_table(site,request))
        if operation == 'registry':
            return Reply(registry(site,request))
        if operation == 'state':
            members(request, ('op','site'))
            return Reply(site.state())
        raise RequestError('bad_operation')

    def open(self,site,request):
        members(request, ('op','site','weights'))
        weights = vector(request['weights'])
        if site in self.sites:
            active = self.sites[site]
            if active.original != weights:
                raise RequestError('conflicting_site')
            return Reply({'site':site,'version':active.version,'replay':True})
        if len(self.sites) == MAX_SITES:
            raise RequestError('site_limit')
        self.sites[site] = Site(weights,weights)
        return Reply({'site':site,'version':0,'replay':False},True)


def frames(source):
    while raw := source.readline(MAX_FRAME + 1):
        if len(raw) <= MAX_FRAME:
            if raw.strip():
                yield raw
        else:
            while raw and not raw.endswith(b'\n'):
                raw = source.readline(MAX_FRAME + 1)
            yield None


def distinct(pairs):
    result = {}
    for key,value in pairs:
        if key in result:
            raise RequestError('duplicate_json_key')
        result[key] = value
    return result


def encode(value):
    return json.dumps(value,ensure_ascii=True,sort_keys=True,separators=(',',':')).encode('ascii')


def invalid_constant(value):
    raise RequestError('invalid_json')


def read(raw):
    try:
        return json.loads(raw.decode('utf-8'),object_pairs_hook=distinct,
                          parse_constant=invalid_constant)
    except RequestError:
        raise
    except (ValueError,RecursionError) as error:
        raise RequestError('invalid_json') from error


def serve(source,destination,terminal,archive=None):
    for line in frames(source):
        try:
            if line is None:
                raise RequestError('frame_too_large')
            action = read(line)
            result = terminal.route(action)
            if archive is not None and result.changed:
                archive.append(action,result.value)
            response = {'ok':True,**result.value}
        except RequestError as error:
            response = {'ok':False,'error':str(error)}
        destination.write(encode(response)+b'\n')
        destination.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description='Replay synthetic paired detector observations.')
    parser.add_argument('--archive',help='read and append a local site history')
    arguments = parser.parse_args(argv)
    terminal = Terminal()
    try:
        if arguments.archive is None:
            serve(sys.stdin.buffer,sys.stdout.buffer,terminal)
        else:
            with Archive(arguments.archive,terminal,read,encode) as archive:
                serve(sys.stdin.buffer,sys.stdout.buffer,terminal,archive)
    except (OSError,ArchiveError) as error:
        print(f'twinmatch: {error}',file=sys.stderr)
        return 2
    return 0
