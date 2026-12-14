import unittest
from order_control import restore
from connectivity import select


class SensitivityTests(unittest.TestCase):
    def test_restore(self):
        pool = [9, 4, 2, 1, 3, 0, 8]
        self.assertEqual(restore(pool, [8, 9, 1, 4, 0]), [9, 4, 1, 0, 8])
        with self.assertRaises(AssertionError):
            restore(pool, [9, 9, 2, 1, 8])

    def test_bridge_can_change_set(self):
        ids = list(range(6))
        scores = [1, .9, .8, .7, .29, 0]
        links = [{'bridge'}, set(), set(), set(), set(), {'bridge'}]
        args = ('question', ids, scores, links, [set() for _ in ids], {'bridge': 1})
        self.assertEqual(select(*args,weights=(0,.15,.15)), ids[:5])
        self.assertEqual(select(*args,weights=(.2,.15,.15)), [0,1,2,3,5])

    def test_smallest_pool_has_no_set_choice(self):
        ids = list(range(5))
        choices = select('q', ids, [1,.75,.5,.25,0],
                         [{'a'},set(),set(),set(),{'a'}], [set() for _ in ids],
                         {'a': 1}, weights=(.75,.15,.15))
        self.assertEqual(set(choices),set(ids))
        self.assertNotEqual(choices, ids)
        self.assertEqual(restore(ids,choices),ids)
