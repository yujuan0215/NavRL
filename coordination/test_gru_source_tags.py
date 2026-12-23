import tempfile
import unittest
from pathlib import Path

from .gru_dataset import (
    DEFAULT_SPLIT_CONFIG,
    _episode_files,
    _read_json,
    _source_tags,
    _split_for,
)


class Task3SourceTagTests(unittest.TestCase):
    def test_reads_paired_d_source_tags(self):
        path = Path(
            "/tmp/run/raw/D/train_candidates/"
            "coordination_open_multi_greedy/seed20000/traces/seed20000.npz"
        )
        self.assertEqual(
            _source_tags(path),
            ("D", "coordination_open_multi_greedy", "train_candidates"),
        )

    def test_reads_ds_source_tags(self):
        path = Path(
            "/tmp/run/raw/D+S/test/"
            "coordination_open_multi_occupancy_local/seed10000/"
            "traces/seed10000.npz"
        )
        self.assertEqual(
            _source_tags(path),
            ("D+S", "coordination_open_multi_occupancy_local", "test"),
        )

    def test_legacy_path_is_unclassified(self):
        self.assertEqual(
            _source_tags(Path("/tmp/old-run/traces/seed10000.npz")),
            ("unknown", "unknown", "unknown"),
        )

    def test_overlapping_inputs_do_not_duplicate_npz(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            trace = (
                root / "raw/D/train_candidates/"
                "coordination_open_multi_greedy/seed20000/traces/seed20000.npz"
            )
            trace.parent.mkdir(parents=True)
            trace.touch()
            self.assertEqual(_episode_files([root, trace]), [trace.resolve()])

    def test_configured_seeds_split_by_seed(self):
        config = _read_json(DEFAULT_SPLIT_CONFIG)
        self.assertEqual(_split_for(20001, config), "validation")
        self.assertEqual(_split_for(20000, config), "train")
        self.assertEqual(_split_for(10000, config), "test")


if __name__ == "__main__":
    unittest.main()
