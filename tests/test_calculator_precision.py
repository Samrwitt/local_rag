"""Exact decimal literals and bounded allowlisted calculation."""
import unittest
from local_rag.ai_tools import tool_calculate


class CalculatorPrecisionTests(unittest.TestCase):
    def calculate(self, expr):
        return tool_calculate({'expression': expr})

    def test_decimal_amounts_preserved(self):
        self.assertEqual(self.calculate('0.1 + 0.2'), '0.3')
        self.assertEqual(self.calculate('1234567.89 + 0.01'), '1234567.9')
        self.assertEqual(self.calculate('99999999999999999999 + 1'), '100000000000000000000')
        self.assertEqual(self.calculate('0.0000000001'), '0.0000000001')

    def test_rounding_disclosed(self):
        self.assertIn('rounded', self.calculate('1/3'))
        self.assertEqual(self.calculate('1/8'), '0.125')

    def test_power_is_bounded(self):
        self.assertTrue(self.calculate('2 ** 99999999999999999999').startswith('calc error:'))
        self.assertTrue(self.calculate('2 ** (2 ** 100)').startswith('calc error:'))
        self.assertEqual(self.calculate('2 ** 10'), '1024')

    def test_no_code_execution_or_nonfinite_result(self):
        self.assertTrue(self.calculate('__import__("os")').startswith('error:'))
        self.assertTrue(self.calculate('1/0').startswith('calc error:'))
