import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from watch_unity import download, latest, REMOTE


class MonitorTests(unittest.TestCase):
    def test_select_project_and_keep_selected_job(self):
        report = (f"ACCOUNTING\n12|hippo-qa2|RUNNING|1|0:0|{REMOTE}\n"
                  f"11|hippo-qa|PENDING|0|0:0|{REMOTE}\n"
                  "13|hippo-qa2|COMPLETED|2|0:0|/other\n")
        self.assertEqual(latest(report), (12, "RUNNING"))
        self.assertEqual(latest(report, 11), (11, "PENDING"))
        self.assertEqual(latest(report, 13), (13, None))

    @patch("watch_unity.subprocess.run")
    def test_pair_validation(self, run):
        def fake_copy(cmd, **kwargs):
            path = Path(cmd[-1])
            stage = path.name.split("-")[0]
            data = dict(stage=stage, dataset="musique", job=12, predictions=[{}] * 1000)
            if broken and stage == "musique":
                data["job"] = 99
            path.write_text(json.dumps(data), encoding="utf-8")

        run.side_effect = fake_copy
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            broken = True
            with self.assertRaises(ValueError):
                download(12, folder)
            self.assertEqual(list(folder.iterdir()), [])
            broken = False
            download(12, folder)
            self.assertEqual(sorted(p.name for p in folder.iterdir()),
                             ["dense-12.json", "musique-12.json"])
