"""Measure actual search winners and select one tuning for the live site."""

from dataclasses import dataclass
from fractions import Fraction

from twinmatch.observations import wire, Measurement, RequestError, key
from twinmatch.training import AXES, score


@dataclass
class Devices:
    probes: dict
    targets: dict

    def register(self, side, row):
        device = Measurement.load(row)
        if side == 'probe':
            table = self.probes
        elif side == 'target':
            table = self.targets
        else:
            raise RequestError('bad_side')
        if device.tag in table:
            if table[device.tag] != device:
                raise RequestError('changed_device')
            return False
        if len(table) >= 64:
            raise RequestError('device_limit')
        table[device.tag] = device
        return True

    def find(self, side, tag):
        if side == 'probe':
            table, peers = self.probes, self.targets
        elif side == 'target':
            table, peers = self.targets, self.probes
        else:
            raise RequestError('bad_side')
        if tag not in table:
            raise RequestError('unknown_device')
        return table[tag], peers

    def search(self, side, tag, weights):
        device, peers = self.find(side, key(tag))
        scores = {candidate.tag: score(weights, device.feature, candidate.feature) for candidate in peers.values()}
        best = max(scores.values(), default=None)
        tied = sorted(tag for tag,value in scores.items() if value == best)
        return {'score': None if best is None else wire(best), 'first': tied[0] if len(tied) == 1 else None, 'ties': tied}

    def settle(self, order, weights):
        results = []
        for case in order:
            outgoing = self.search('probe', case.probe, weights)
            incoming = self.search('target', case.target, weights)
            passed = outgoing['first'] == case.target and incoming['first'] == case.probe
            results.append({'id':case.key, 'probe':case.probe, 'target':case.target,
                            'outgoing':outgoing, 'incoming':incoming, 'accepted':passed})
        return results


@dataclass(frozen=True)
class Edition:
    ticket: str
    axis: str
    site_version: int
    weights: tuple
    rows: tuple

    def read(self):
        return {'status':'deployed','ticket':self.ticket,'axis':self.axis,'version':self.site_version,
                'weights':list(map(wire,self.weights)),'acceptances':list(self.rows)}


def release(proposal, evaluation, devices, required, allowed):
    options = []
    for axis, weights in zip(AXES,proposal.alternatives):
        if axis not in allowed:
            continue
        responses = devices.settle(evaluation, weights)
        passed = {item['id'] for item in responses if item['accepted']}
        options.append((axis,weights,responses,passed))
    opt = [option for option in options if option[3] and required.issubset(option[3])]
    if not opt:
        return None, {axis: sorted(passed) for axis, _, _, passed in options}
    axis, weights, rows, passed = max(opt,key=lambda option:len(option[3]))
    return Edition(proposal.order.key,axis,proposal.revision+1,weights,tuple(rows)), {item[0]: sorted(item[3]) for item in options}
