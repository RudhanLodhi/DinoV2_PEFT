# DINOv2 PEFT for medical image classification

Use the separate [experiment notebooks](notebooks/) and [src/config.py](src/config.py). The [run guide](research/RERUNS.md) maps each notebook to the study and explains Colab setup, patient checks, seed selection and final evaluation. Generate the portable project with `python research/package_colab.py`.

Open any current notebook in Colab and mount Drive when prompted. Setup reuses an existing checkout or downloads the runtime files from the pinned GitHub revision into `MyDrive/DinoV2B`. If that directory exists without project code, setup uses its `colab_runtime` subdirectory. The printed project path identifies which src/config.py to edit. For a different checkout set PROJECT_DIR in the first cell. Existing checkouts are never automatically upgraded.

Start with 01 and 02. Use 07 last. The standard notebooks default to DINOv2-Base and training seeds 42, 43 and 44. Keep the CheXpert partition fixed across seeds. Outputs are grouped under `MyDrive/dinov2_peft/seed_<seed>` on Colab. [Archived notebooks](notebooks/historical/) preserve earlier figure sources and a superseded split. Exclude them from reruns.

## Backbone sensitivity

Run [15](notebooks/15_backbone_sensitivity.ipynb) after the main training runs and before locked evaluation in 07. It reads validation results for both datasets, reuses compatible runs and trains missing combinations in model, method and seed order. The comparison uses Small, Base and Large, a matched probe, all five ranks and a fixed first-quarter placement. With three seeds that is 126 combinations including 42 reusable Base runs. Set `Sensitivity.TRAIN_MISSING = False` to prevent training. An incomplete grid produces a missing-run list and stops.

In [src/config.py](src/config.py), set `Sensitivity.MODELS`, `Sensitivity.PLACEMENT` and the shared `SEEDS`. Restart the kernel after edits. For a single seed the sample SD is undefined. Use the same GPU type across runs for meaningful time and memory comparisons.

Each completed fit uses the standard seed directory. Look under `MyDrive/dinov2_peft/sensitivity/<dataset>/<scaling>/` for the per-seed CSV, sample means and standard deviations in CSV and TXT, and PNG/PDF plots. The helper beside notebook 15 keeps plotting changes independent of the training source fingerprint. The automatic setup includes both Python helpers. Include them when copying the project manually.

## Source layout

Edit [src/config.py](src/config.py) for seed lists, model selection, training and evaluation. Dataset and adapter YAML files live in [src/configs](src/configs/).

| Directory | Responsibilities |
|---|---|
| [data](src/data/) | Patient partitions, dataset loaders, preprocessing and preparation |
| [models](src/models/) | Backbone, adapter injection, model factory, heads and fusion |
| [training](src/training/) | Study runner, optimization, checkpoints and run publication |
| [evaluation](src/evaluation/) | Metrics, evaluation and saved figures |
| [utils](src/utils/) | Compute profiling, logging, YAML loading and visualization helpers |

## Citation

If you use this repository or build upon this work, please cite the underlying models and benchmarks:

```bibtex
@article{oquab2023dinov2,
  title={DINOv2: Learning Robust Visual Features without Supervision},
  author={Oquab, Maxime and Darcet, Timoth{\'e}e and Moutakanni, Theo and Vo, Huy and Szafraniec, Marc and Khalidov, Vasil and Fernandez, Pierre and Haziza, Daniel and Massa, Francisco and El-Nouby, Alaaeldin and others},
  journal={arXiv preprint arXiv:2304.07193},
  year={2023}
}

@inproceedings{irvin2019chexpert,
  title={CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison},
  author={Irvin, Jeremy and Rajpurkar, Pranav and Ko, Michael and Yu, Yifan and Ciurea-Ilcus, Silviana and Chute, Chris and Marklund, Henrik and Haghgoo, Behzad and Ball, Robyn and Blankenberg, Katie and others},
  booktitle={Proceedings of the AAAI Conference on Human Computation and Crowdsourcing},
  volume={33},
  number={01},
  pages={590--597},
  year={2019}
}

@article{cheng2017brain,
  title={Brain tumor dataset},
  author={Cheng, Jun},
  journal={figshare},
  year={2017},
  doi={10.6084/m9.figshare.1512427.v5}
}
```

## License

This project is licensed under the [MIT License](LICENSE).
