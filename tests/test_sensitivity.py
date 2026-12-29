import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from notebooks import sensitivity as sweep
from src import config as cfg
from src.training import study


def fake_fit(folder, loaders, data, method, seed, scaling, epochs, device):
    r = dict(model_key=cfg.MODEL, model=dict(backbone=sweep.factory.BACKBONE, revision="test"),
             protocol=study.protocol(), source_sha256=study.code_id(), data=data, method=method,
             seed=seed, scaling=scaling, epochs=epochs, history=[{}]*epochs,
             validation=dict(macro_auroc=.6 if seed == 42 else .8, macro_f1=.5),
             hardware=dict(gpu="fake"), precision="fp32", train_seconds=12, trainable=100,
             fit=dict(peak_allocated_mib=1024))
    (folder / "results.json").write_text(json.dumps(r))
    return r


class Sensitivity(unittest.TestCase):
    @patch.object(cfg, "SEEDS", [42, 43])
    @patch.object(cfg, "RANKS", (4,))
    @patch.object(cfg, "RANK_METHODS", ("r4",))
    @patch.object(cfg.Sensitivity, "MODELS", ["base", "large"])
    @patch.object(cfg.Sensitivity, "TRAIN_MISSING", True)
    @patch("torch.cuda.is_available", return_value=True)
    @patch.object(study, "fit", side_effect=fake_fit)
    @patch.object(study, "prepare")
    def test_resume_and_plots(self, prepare, fit, _):
        d = "chexpert"
        data = dict(dataset=d, preprocessing="standard", patient_overlap=0,
                    split=dict(validation=dict(sha256="val")),
                    config=dict(dataset={}, training=dict(batch_size=cfg.BATCH_SIZE, num_workers=cfg.WORKERS)))
        prepare.return_value = (None, data)
        with tempfile.TemporaryDirectory() as temp, patch.object(cfg, "OUTPUT_ROOT", Path(temp)):
            self.assertEqual(len(sweep.plan(d)), 12)
            with sweep.backbone("large"):
                self.assertEqual(len(cfg.LAYERS["first_quarter"][1]), 6)
                folder = study.location(temp, d, "probe", 42, cfg.SCALING)
                folder.mkdir(parents=True)
                fake_fit(folder, None, data, "probe", 42, cfg.SCALING, cfg.EPOCHS[d], None)
            original = (folder / "results.json").read_bytes()
            stats = sweep.run(d)
            self.assertEqual(fit.call_count, 11)
            self.assertEqual((folder / "results.json").read_bytes(), original)
            self.assertAlmostEqual(stats.val_auroc_mean.iloc[0], .7)
            self.assertAlmostEqual(stats.val_auroc_std.iloc[0], .02**.5)
            self.assertEqual(cfg.MODEL, "base")
            for ext in cfg.PLOT_FORMATS:
                self.assertEqual(len(list(sweep.destination(d).glob("*."+ext))), 6)
            with patch.object(sweep, "figures"):
                sweep.run(d)
            self.assertEqual(prepare.call_count, 1)
            self.assertEqual(fit.call_count, 11)
            obj = json.loads(original)
            obj["data"]["split"]["validation"]["sha256"] = "other"
            (folder / "results.json").write_text(json.dumps(obj))
            with self.assertRaisesRegex(ValueError, "Mixed cohorts"):
                sweep.run(d)
            self.assertEqual(cfg.MODEL, "base")
