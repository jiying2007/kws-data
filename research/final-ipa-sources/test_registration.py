import copy
import unittest

from verify import AUTOMATION, HERE, INVENTORY, read, verify


class SourceSplitTests(unittest.TestCase):
    def setUp(self):
        self.inventory = read(INVENTORY)
        self.config = read(AUTOMATION / "english_v6_b22_panels/piper-config.json")
        self.commitments = read(HERE / "registration.json")

    def check(self, inventory):
        return verify(inventory, self.config, self.commitments)

    def test_registered_split(self):
        self.assertEqual(self.check(self.inventory), {"scorer_calibration": 6, "scorer_blind": 12})

    def test_same_parent_alias(self):
        rows = self.inventory["sources"]
        rows[1]["source_parent"] = rows[0]["source_parent"]
        with self.assertRaisesRegex(ValueError, "shared voice parent"):
            self.check(self.inventory)

    def test_reserved_piper_index(self):
        info = copy.deepcopy(self.inventory)
        row = next(s for s in info["sources"] if s["engine"] == "piper-libritts-high")
        row["voice"] = 496
        with self.assertRaisesRegex(ValueError, "exposure or speaker alias"):
            self.check(info)

    def test_moved_role(self):
        self.inventory["sources"][0]["role"] = "scorer_blind"
        with self.assertRaisesRegex(ValueError, "engine role counts"):
            self.check(self.inventory)


if __name__ == "__main__":
    unittest.main()
