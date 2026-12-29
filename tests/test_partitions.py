import unittest

from src.data.patient_split import audit_paths, partition, patient


class Partitions(unittest.TestCase):
    def test_group_before_sampling(self):
        paths = [f"prefix/patient{i:05d}/study{j}/x.jpg" for i in range(80) for j in range(3)]
        expert = ["valid/patient00003/study8/x.jpg"]
        indices, val, audit = partition(paths, expert, 100, .2, 42)
        self.assertEqual([len(indices), len(val)], [80, 20])
        groups = [{patient(paths[i]) for i in part} for part in (indices, val)]
        self.assertFalse(groups[0] & groups[1])
        self.assertNotIn(3, groups[0] | groups[1])
        self.assertEqual(partition(paths[::-1], expert, 100)[2], audit)
        self.assertEqual(partition(paths, expert, 100), (indices, val, audit))
        self.assertNotEqual(partition(paths, expert, 100, seed=41)[2], audit)
        full = partition(paths, expert, None)
        self.assertEqual(len(full[0]) + len(full[1]), 237)

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            patient("no-id/study1.jpg")
        with self.assertRaises(ValueError):
            audit_paths([["patient01/a"], ["patient2/b"], ["patient1/c"]])
        with self.assertRaises(ValueError):
            partition(["patient1/x", "patient2/y"], ["patient3/z"], 2, 0)
        self.assertEqual(patient(r"dir\patient001\study"), 1)
