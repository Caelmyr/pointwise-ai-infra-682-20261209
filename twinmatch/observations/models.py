"""Validate and store signed feature observations and live search cases."""

import re
from dataclasses import dataclass
from fractions import Fraction


KEY = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]{0,39}\Z")
PART = re.compile(r"-?[0-9]{1,21}(/[0-9]{1,21})?\Z")
DIMENSIONS = 2
MAX_ROWS = 128
MAX_TRAININGS = 32
MAX_CANDIDATES = 64
MAX_PROBES = 64


class RequestError(ValueError):
    pass


def key(value):
    if not isinstance(value, str) or not KEY.fullmatch(value):
        raise RequestError("bad_key")
    return value


def number(value):
    if type(value) is int and abs(value) <= 10**20:
        return Fraction(value)
    if isinstance(value, str) and PART.fullmatch(value):
        try:
            return Fraction(value)
        except ZeroDivisionError as error:
            raise RequestError("bad_number") from error
    raise RequestError("bad_number")


def integer(value, lower, upper):
    if type(value) is not int or not lower <= value <= upper:
        raise RequestError("bad_integer")
    return value


def members(row, required, optional=()):
    if not isinstance(row, dict):
        raise RequestError("not_an_object")
    if not all(field in row for field in required):
        raise RequestError("missing_field")
    if not set(row).issubset(set(required) | set(optional)):
        raise RequestError("unknown_field")


def list_(value, lower, upper):
    if not isinstance(value, list) or not lower <= len(value) <= upper:
        raise RequestError("bad_list_size")
    return value


def vector(raw):
    return tuple(number(value) for value in list_(raw, DIMENSIONS, DIMENSIONS))


@dataclass(frozen=True)
class Measurement:
    tag: str
    feature: tuple

    @classmethod
    def load(cls, row):
        members(row, ("id", "features"))
        return cls(key(row["id"]), vector(row["features"]))


@dataclass(frozen=True)
class Pair:
    key: str
    origin: str
    probe: tuple
    target: tuple

    @classmethod
    def load(cls, row):
        members(row, ("id", "origin", "probe", "target"))
        return cls(key(row["id"]), key(row["origin"]), vector(row["probe"]), vector(row["target"]))


@dataclass(frozen=True)
class TrainingOrder:
    key: str
    rows: tuple
    capacity: int
    margin: Fraction
    rate: Fraction

    @classmethod
    def load(cls, request):
        members(request, ("op", "site", "ticket", "rows", "capacity", "margin", "rate"))
        rows = tuple(Pair.load(row) for row in list_(request["rows"], 1, MAX_ROWS))
        if len({row.key for row in rows}) != len(rows):
            raise RequestError("duplicate_observation")
        margin, rate = number(request["margin"]), number(request["rate"])
        if not 0 < margin <= 128 or not 0 < rate <= 1:
            raise RequestError("bad_learning_settings")
        return cls(key(request["ticket"]), rows, integer(request["capacity"], 1, MAX_ROWS), margin, rate)


@dataclass(frozen=True)
class Acceptance:
    key: str
    probe: str
    target: str

    @classmethod
    def load_many(cls, value):
        result = []
        seen = set()
        for row in list_(value, 1, 64):
            members(row, ("id", "probe", "target"))
            tag, probe, target = (key(row[field]) for field in ("id", "probe", "target"))
            if tag in seen:
                raise RequestError("duplicate_acceptance")
            result.append(cls(tag, probe, target))
            seen.add(tag)
        return tuple(result)
