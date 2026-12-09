"""Manage the actual training proposals, accepted deployments and live lookups."""

from dataclasses import dataclass, field

from .catalog import Devices, release
from twinmatch.observations import wire, Acceptance, MAX_TRAININGS, RequestError, TrainingOrder, key, list_, members, vector
from twinmatch.training import train


@dataclass(frozen=True)
class Reply:
    value: dict
    changed: bool = False


@dataclass
class Site:
    original: tuple
    live: tuple
    models: dict = field(default_factory=dict)
    editions: dict = field(default_factory=dict)
    devices: Devices = field(default_factory=lambda: Devices({},{}))
    version: int = 0

    def stage(self, request):
        order = TrainingOrder.load(request)
        if order.key in self.models:
            proposal = self.models[order.key]
            if proposal.order != order:
                raise RequestError('conflicting_training')
            return Reply({'replay':True,**proposal.read()})
        if len(self.models) == MAX_TRAININGS:
            raise RequestError('training_register_full')
        proposal = train(order,self.version,self.live)
        self.models[order.key] = proposal
        return Reply({'replay':False,**proposal.read()},True)

    def propose(self, request):
        members(request, ('op','site','ticket','cases'), ('required','allow'))
        ticket = key(request['ticket'])
        cases = Acceptance.load_many(request['cases'])
        required = frozenset(key(tag) for tag in list_(request.get('required',[]),0,len(cases)))
        if not required.issubset(case.key for case in cases):
            raise RequestError('unknown_required_case')
        allowed = tuple(request.get('allow', ['left','right'])) if isinstance(request.get('allow', []), list) else ()
        if not allowed or any(axis not in ('left','right') for axis in allowed) or len(set(allowed)) != len(allowed):
            raise RequestError('bad_axis_scope')
        return ticket,cases,required,allowed

    def adopt(self, request):
        ticket,cases,required,allowed = self.propose(request)
        if ticket in self.editions:
            original, edition = self.editions[ticket]
            if (cases,required,allowed) != original:
                raise RequestError('conflicting_deployment')
            return Reply({'replay':True,**edition.read()})
        proposal = self.proposal(ticket)
        if proposal.revision != self.version:
            raise RequestError('stale_training')
        choice, options = release(proposal,cases,self.devices,required,allowed)
        if choice is None:
            return Reply({'status':'held','version':self.version,'options':options})
        self.version = choice.site_version
        self.live = choice.weights
        self.editions[ticket] = ((cases,required,allowed),choice)
        return Reply({'replay':False,'options':options,**choice.read()},True)

    def proposal(self,ticket):
        if ticket not in self.models:
            raise RequestError('unknown_training')
        return self.models[ticket]

    def read(self,ticket):
        if ticket not in self.editions:
            raise RequestError('unknown_deployment')
        return self.editions[ticket][1].read()

    def state(self):
        return {'version':self.version,'weights':list(map(wire,self.live)),
                'probes':sorted(self.devices.probes),'targets':sorted(self.devices.targets),
                'training_tickets':list(self.models),'deployed_tickets':list(self.editions)}
