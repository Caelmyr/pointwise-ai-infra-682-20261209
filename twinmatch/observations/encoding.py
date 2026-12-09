"""Read and write unbounded reduced journal output from bounded raw observations."""

from fractions import Fraction

from .models import RequestError


def decimal(integer):
    if integer < 0:
        return '-' + decimal(-integer)
    digits = []
    while integer >= 10**9:
        integer, last = divmod(integer,10**9)
        digits.append(f'{last:09d}')
    return str(integer) + ''.join(reversed(digits))


def wire(value):
    try:
        return str(value)
    except ValueError:
        numerator = decimal(value.numerator)
        return numerator if value.denominator == 1 else f'{numerator}/{decimal(value.denominator)}'


def stored_number(value):
    if not isinstance(value,str) or len(value) > 512 * 1024:
        raise RequestError('bad historical number')
    pieces = value.removeprefix('-').split('/')
    if len(pieces) not in (1,2) or any(not digits or not digits.isascii() or not digits.isdecimal() for digits in pieces):
        raise RequestError('bad historical number')
    parsed = []
    for digits in pieces:
        integer = 0
        for start in range(0,len(digits),9):
            part = digits[start:start+9]
            integer = integer * 10**len(part) + int(part)
        parsed.append(integer)
    if value.startswith('-'):
        parsed[0] = -parsed[0]
    try:
        number = Fraction(*parsed)
    except ZeroDivisionError as error:
        raise RequestError('bad historical number') from error
    if wire(number) != value:
        raise RequestError('non-canonical historical number')
    return number
