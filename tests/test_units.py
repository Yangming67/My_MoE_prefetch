import unittest
from mpt.units import *

class TestUnits(unittest.TestCase):
    def test_expert_bytes(self):
        s = ModelShape(layers=24, experts=60, top_k=4,
                       d_model=2048, d_ff=1408, dtype_bytes=2)
        # 自己算一遍核对
        self.assertEqual(s.part_params, 2048 * 1408)
        self.assertEqual(s.part_bytes, 2048 * 1408 * 2)
        self.assertEqual(s.expert_bytes, 2048 * 1408 * 2 * 3)

    def test_split(self):
        units = expert_units(layer=0, expert=3, split=3)
        self.assertEqual(len(units), 3)
        self.assertEqual({u.part for u in units}, {GATE, UP, DOWN})

        units1 = expert_units(layer=0, expert=3, split=1)
        self.assertEqual(len(units1), 1)

    def test_invalid_split(self):
        with self.assertRaises(ValueError):
            expert_units(0, 0, split=2)

    def test_unit_bytes(self):
        s = ModelShape(layers=1, experts=1, top_k=1, d_model=8, d_ff=16)
        u = UnitId(0, 0, GATE)
        self.assertEqual(unit_bytes(u, s, 3), 8 * 16 * 2)
        self.assertEqual(unit_bytes(u, s, 1), 8 * 16 * 2 * 3)


if __name__ == "__main__":
    unittest.main()