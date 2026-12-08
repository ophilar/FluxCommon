"""Serial Arb precision control; caller owns physical formulas and accuracy policy."""
from fractions import Fraction
from math import isfinite
from flint import arb,ctx,fmpq


def ball(value):
    """Enclose the exact represented number using FLINT's native conversions."""
    if type(value) is int or (type(value) is float and isfinite(value)):
        # Python-FLINT 0.9.0 uses arf_set_d with zero radius for binary64
        # and arb_set_fmpz for integers, independently of ctx.prec.
        return arb(value)
    exact=value if type(value) is Fraction else Fraction(value)
    return arb(fmpq(exact.numerator,exact.denominator))


def adaptive_enclosure(evaluate,*,target_bits,max_bits,initial_bits):
    """Return working precision and finite balls meeting relative accuracy."""
    if (any(type(x) is not int for x in (target_bits,max_bits,initial_bits))
            or not 0<target_bits<=max_bits or not 2<=initial_bits<=max_bits):
        raise ValueError("Require explicit positive accuracy and precision budget")
    bits=initial_bits
    while True:
        with ctx.workprec(bits):
            values=tuple(evaluate())
            if not values:
                raise ValueError("Require at least one arithmetic enclosure")
            if all(x.is_finite() and (x.is_zero() or x.rel_accuracy_bits()>=target_bits)
                   for x in values):
                return (bits,*values)
        if bits==max_bits:
            raise ArithmeticError("Arithmetic enclosure precision budget exhausted")
        bits=min(bits*2,max_bits)
