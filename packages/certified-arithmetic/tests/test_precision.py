import unittest
from fractions import Fraction
from decimal import Decimal
from math import nextafter,inf
from flint import arb,ctx,fmpq
from fluxcommon_certified_arithmetic import ball,adaptive_enclosure

class PrecisionTests(unittest.TestCase):
    def test_exact_input_and_adaptive_refinement(self):
        prior=ctx.prec
        def evaluate():
            return ((ball(Fraction(1,3))*3).sqrt(),)
        bits,result=adaptive_enclosure(evaluate,initial_bits=32,target_bits=80,max_bits=256)
        self.assertGreater(bits,32)
        self.assertTrue(result.contains(arb(1)))
        self.assertGreaterEqual(result.rel_accuracy_bits(),80)
        self.assertEqual(ctx.prec,prior)

    def test_zero_and_exhaustion_restore_context(self):
        prior=ctx.prec
        self.assertTrue(adaptive_enclosure(lambda:(arb(0),),initial_bits=32,target_bits=80,max_bits=128)[1].is_zero())
        with self.assertRaisesRegex(ArithmeticError,"precision budget exhausted"):
            adaptive_enclosure(lambda:(arb(0,1),),initial_bits=32,target_bits=80,max_bits=128)
        self.assertEqual(ctx.prec,prior)
        with self.assertRaises(ValueError):
            adaptive_enclosure(lambda:(),initial_bits=32,target_bits=80,max_bits=128)


    def test_native_exact_conversion_across_precisions(self):
        values=(0,1,-1,2**150+1,-2**150-1,0.,-0.,0.1,
                nextafter(1.,inf),nextafter(0.,inf),
                float.fromhex("0x1.fffffffffffffp+1023"))
        for bits in (2,32,53,128,256):
            with ctx.workprec(bits):
                for value in values:
                    with self.subTest(bits=bits,value=value):
                        rational=Fraction(value)
                        result=ball(value)
                        self.assertTrue(result.is_exact())
                        self.assertEqual(result.fmpq(),fmpq(rational.numerator,rational.denominator))
                for value in (Fraction(1,3),Decimal("0.1"),"1.2e-15"):
                    exact=Fraction(value)
                    self.assertTrue(ball(value).contains(arb(fmpq(exact.numerator,exact.denominator))))
                for value in (float("inf"),float("-inf"),float("nan")):
                    with self.assertRaises((ValueError,OverflowError)):
                        ball(value)
