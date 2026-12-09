"""Read audit receipts and actual pair search without altering live state."""

import csv
from io import StringIO

from twinmatch.observations import wire, RequestError, integer, key, list_, members


def comparison(devices, probe, target, weights):
    forward = devices.search('probe',probe,weights)
    backward = devices.search('target',target,weights)
    return {'probe':probe,'target':target,'forward':forward,'backward':backward,
            'mutual':forward['first']==target and backward['first']==probe}


def batch_search(site, request):
    members(request, ('op','site','lookups'))
    wanted = list_(request['lookups'],1,64)
    result = []
    seen = set()
    for row in wanted:
        members(row,('id','side','device'))
        ident = key(row['id'])
        if ident in seen:
            raise RequestError('duplicate_lookup')
        seen.add(ident)
        result.append({'id':ident,'device':row['device'],'side':row['side'],
                       **site.devices.search(row['side'],row['device'],site.live)})
    return {'version':site.version,'results':result}


def deployment_table(site, request):
    members(request, ('op','site','ticket'), ('accepted_only',))
    ticket = key(request['ticket'])
    snapshot = site.read(ticket)
    accepted_only = request.get('accepted_only',False)
    if type(accepted_only) is not bool:
        raise RequestError('bad_filter')
    cols = ('id','probe','target','outgoing','incoming','accepted')
    output = StringIO(newline='')
    writer = csv.writer(output,lineterminator='\n')
    writer.writerow(cols)
    rows = 0
    for case in snapshot['acceptances']:
        if accepted_only and not case['accepted']:
            continue
        writer.writerow((case['id'],case['probe'],case['target'],case['outgoing']['first'],
                         case['incoming']['first'],int(case['accepted'])))
        rows += 1
    return {'ticket':ticket,'version':snapshot['version'],'axis':snapshot['axis'],'rows':rows,'csv':output.getvalue()}


def registry(site, request):
    members(request, ('op','site'), ('start','stop'))
    start = integer(request.get('start',1),1,33)
    stop = integer(request.get('stop',site.version+1),1,33)
    if start > stop:
        raise RequestError('bad_version_interval')
    events = []
    for _, edition in site.editions.values():
        if start <= edition.site_version < stop:
            accepted = [item['id'] for item in edition.rows if item['accepted']]
            events.append({'ticket':edition.ticket,'version':edition.site_version,'axis':edition.axis,
                           'weights':list(map(wire,edition.weights)),'accepted':accepted})
    return {'version':site.version,'events':events}
