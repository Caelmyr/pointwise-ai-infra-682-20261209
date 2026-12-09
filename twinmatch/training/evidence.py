"""View original paired observations using the proposal's actual starting model."""

from collections import Counter

from twinmatch.observations import wire, RequestError, key, list_, members

from .kernel import score


def witness(proposal, request):
    members(request, ('op','site','ticket'), ('rows',))
    originals = {row.key:row for row in proposal.order.rows}
    origins = Counter(row.origin for row in originals.values())
    if 'rows' in request:
        keys = [key(value) for value in list_(request['rows'],1,len(originals))]
    else:
        keys = list(originals)
    if any(value not in originals for value in keys):
        raise RequestError('unknown_observation')
    rows = []
    for ident in keys:
        sample = originals[ident]
        value = score(proposal.previous,sample.probe,sample.target)
        rows.append({'id':sample.key,'origin':sample.origin,'probe':list(map(wire,sample.probe)),
                     'target':list(map(wire,sample.target)), 'positive_score':wire(value),
                     'different_origin_rows':len(originals)-origins[sample.origin]})
    return {'ticket':proposal.order.key,'from_version':proposal.revision,'rows':rows,
            'origins':[{'id':tag,'rows':count} for tag,count in sorted(origins.items())]}
