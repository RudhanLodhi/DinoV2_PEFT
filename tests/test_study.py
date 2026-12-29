"""Offline integration tests. Tiny random weights and fake pixels only."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader
from transformers import Dinov2Config, Dinov2Model

from src.training import study
from src.models.factory import adapt


class FakeData:
    keys = [str(i) for i in range(6)]
    groups = [str(i // 2) for i in range(6)]

    def __init__(self, cx):
        self.cx = cx

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        return {"pixel_values": torch.ones(3, 28, 28) * i / 6,
                "labels": torch.tensor([float(i % 2)] * 5) if self.cx else torch.tensor(i // 2)}


def fake_data(dataset, batch, workers, pre):
    cx = dataset == "chexpert"
    n = 5 if cx else 3
    info = dict(dataset=dataset, labels=list("abcde"[:n]), train_counts=[3 if cx else 2]*n,
                preprocessing=pre, config=dict(training=dict(batch_size=batch, num_workers=workers)),
                split=dict(train=dict(sha256="test")))
    return [DataLoader(FakeData(cx), batch_size=batch) for _ in range(3)], info


def tiny(*args, **kwargs):
    return Dinov2Model(Dinov2Config(image_size=28, patch_size=14, hidden_size=24,
                                   num_attention_heads=3, num_hidden_layers=12))


class Study(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    @patch("src.training.study.prepare", side_effect=fake_data)
    @patch("transformers.AutoModel.from_pretrained", side_effect=tiny)
    @patch("src.training.study.comparison")
    @patch("src.training.study.plot_run")
    def test_seed_isolation(self, *_):
        with tempfile.TemporaryDirectory() as root:
            def run(seeds):
                with patch.object(study.cfg, "SEEDS", seeds):
                    return study.train(root, "chexpert", ["baseline"], workers=0, epochs=1, device="cpu")
            self.assertEqual(len(run([42, 43])), 2)
            path = Path(root) / "seed_43/chexpert/base/constant/baseline/results.json"
            before = path.read_bytes()
            self.assertEqual(len(run([42])), 1)
            self.assertEqual(path.read_bytes(), before)

    def test_budget(self):
        for method in ("r4", "first_quarter", "last_quarter", "alternating8", "all_attention"):
            model = tiny().requires_grad_(False)
            info = adapt(model, method, "constant")
            self.assertEqual(info["alpha"], info["rank"])
            self.assertEqual(info["adapter_parameters"], 4608 * (8 if method == "all_attention" else 1))
            self.assertEqual(model(pixel_values=torch.zeros(2, 3, 28, 28)).last_hidden_state.shape[-1], 24)

    @patch("src.training.study.prepare", side_effect=fake_data)
    @patch("transformers.AutoModel.from_pretrained", side_effect=tiny)
    @patch.object(study.cfg, "SEEDS", [42])
    def test_train_overwrite_and_evaluation(self, *_):
        with tempfile.TemporaryDirectory() as root:
            for name, method in (("chexpert", "r4"), ("brain_tumor", "probe")):
                def run():
                    study.train(root, name, [method], workers=0, epochs=1, device="cpu")
                run()
                path = study.location(root, name, method, 42, "constant")
                self.assertFalse((path / "evaluation.npz").exists())
                study.finalize(root, name, [method], device="cpu")
                r = json.loads((path / "results.json").read_text())
                self.assertIn("evaluation", r)
                self.assertGreater(r["fit"]["peak_host_rss_mib"], 0)
                self.assertTrue(list(path.glob("*_report.txt")))
                if name == "brain_tumor":
                    self.assertEqual(r["evaluation"]["patient"]["n"], 3)
                run()
                self.assertFalse((path / "evaluation.npz").exists())
                self.assertNotIn("evaluation", json.loads((path / "results.json").read_text()))
                self.assertEqual(len(study.summarize(root, name)), 1)
                self.assertEqual(len(list(Path(path.parent).iterdir())), 2)


class DataIntegration(unittest.TestCase):
    def test_loader_routes_experts_to_final_only(self):
        from datasets import Dataset, DatasetDict
        from src.data.chexpert_dataset import build_chexpert_dataloaders

        def rows(ids):
            return Dataset.from_dict({
                "Path": [f"dir/patient{i}/study{j}.jpg" for i in ids for j in (1, 2, 3)],
                "Frontal/Lateral": [0, 0, 1] * len(ids)})
        source = DatasetDict(train=rows(range(100)), validation=rows([4, 101]))
        with patch("src.data.chexpert_dataset.load_dataset", return_value=source):
            loaders = build_chexpert_dataloaders({"subset": dict(train_size=100)}, None, None)
        train, valid, expert = [list(loader.dataset.hf_dataset["Path"]) for loader in loaders]
        self.assertEqual([len(train), len(valid), len(expert)], [80, 20, 4])
        for path in train + valid + expert:
            self.assertFalse(path.endswith("3.jpg"))
        self.assertFalse(set(train + valid) & set(expert))
        self.assertIn("dir/patient101/study1.jpg", expert)
        self.assertEqual(loaders[0].dataset.audit["expert"]["patients"], 2)

    def test_descriptor_features_and_preprocessing(self):
        import numpy as np
        from PIL import Image
        from src.models import fusion
        from src.data.ablations import (LogTransform, MRIEnhancedPreprocessing,
                                         CLAHEUnsharpTransform, MRILogUnsharpTransform)
        torch.set_num_threads(1)
        for cls in [fusion.HOGFeatureExtractor, fusion.GaborFeatureExtractor,
                    fusion.MultiScaleLBPExtractor, fusion.EdgeLaplacianPyramidExtractor]:
            obj = cls()
            result = obj(torch.randn(2, 3, 64, 64))
            self.assertEqual(result.shape, (2, obj.out_dim))
            self.assertTrue(torch.isfinite(result).all())
        for cls in (LogTransform, MRIEnhancedPreprocessing, CLAHEUnsharpTransform, MRILogUnsharpTransform):
            image = Image.fromarray(np.arange(4096, dtype="uint8").reshape(64, 64))
            self.assertEqual(cls()(image).size, (64, 64))
