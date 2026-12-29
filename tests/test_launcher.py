import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from src import config as cfg


class Notebooks(unittest.TestCase):
    def test_source_paths(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(cfg.PROJECT, root)
        self.assertEqual(Path(cfg.__file__).resolve(), root / "src" / "config.py")
        for dataset in cfg.DATASETS:
            self.assertTrue((cfg.CONFIG_DIR / f"{dataset}.yaml").is_file())

    def test_colab_bootstrap(self):
        source = cfg.PROJECT / "notebooks" / "0_Baseline_CheXpert.ipynb"
        code = "".join(json.loads(source.read_text(encoding="utf8"))["cells"][1]["source"])
        # Exercise the actual setup cell with a local archive and a mock Drive.
        with tempfile.TemporaryDirectory() as tmp:
            drive = Path(tmp) / "MyDrive"
            drive.mkdir()
            code = code.replace("/content/drive/MyDrive", drive.as_posix())
            scope = {}

            def download(url, archive):
                with ZipFile(archive, "w") as z:
                    for name in ("src/config.py", "src/training/study.py", "requirements.txt",
                                 "notebooks/sensitivity.py", "cheng-brain-tumor-mri.ndjson"):
                        z.writestr(f"DinoV2_PEFT-{scope['REVISION']}/{name}", "sample")

            with patch.dict("sys.modules", {"google.colab": unittest.mock.Mock()}), \
                    patch.dict("os.environ", {"DINOV2_PROJECT": ""}), \
                    patch("sys.path", sys.path.copy()), patch("os.chdir"), patch("subprocess.check_call"), \
                    patch("urllib.request.urlretrieve", side_effect=download) as fetch:
                exec(code, scope)
                config = drive / "DinoV2B/src/config.py"
                self.assertEqual(config.read_text(), "sample")
                config.write_text("custom seeds")
                exec(code, scope)
                self.assertEqual(config.read_text(), "custom seeds")
                fetch.assert_called_once()

    def test_experiment_coverage(self):
        notebooks = cfg.PROJECT / "notebooks"
        active = list(notebooks.glob("*.ipynb"))
        self.assertEqual(len(active), 21)
        seen = {d: [] for d in cfg.DATASETS}
        for path in active:
            cells = json.loads(path.read_text(encoding="utf8"))["cells"]
            code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
            for source in code:
                ast.parse(source)
            self.assertIn("from src import config as cfg", "\n".join(code))
            self.assertIn('project / "src/config.py"', code[0])
            self.assertIn("from src.training import study", code[1])
            self.assertIn("from src.evaluation.plots import plot_audit", code[1])
            self.assertNotIn("train_test_split", "\n".join(code))
            if path.name.startswith("15_"):
                self.assertIn("sensitivity.run", "\n".join(code))
                self.assertNotIn("study.finalize", "\n".join(code))
            elif path.name.startswith("07_"):
                self.assertIn("if cfg.FINAL_EVALUATION:", "\n".join(code))
            elif not path.name.startswith(("01_", "02_")):
                scope = {"cfg": cfg}
                exec(code[2], dict(scope, print=lambda *a: None), scope)
                seen[scope["DATASET"]].extend(scope["methods"])
        for methods in seen.values():
            self.assertCountEqual(methods, cfg.METHODS)
