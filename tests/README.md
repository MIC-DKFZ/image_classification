# Test Suite

All tests build tiny synthetic data (images, volumes, feature bags, runs) in
`tmp_path` and use small models without pretrained weights, so they run on a CPU
without downloads or datasets.

## Running Tests

```bash
pytest                    # everything (includes the slow PEFT matrix, ~10 min on CPU)
pytest -m "not slow"      # fast subset
pytest tests/test_peft.py -m "not slow"
```

## Files

| file | covers |
|---|---|
| `test_training.py` | trainer: losses per task (multiclass, multilabel, binary single-logit, regression), best checkpoint selection, schedulers, mixup, plots, NaN handling, resume, class weights, layer-wise LR decay, DDP run directories (2-process `torchrun` on CPU) |
| `test_models.py` | encoders (timm, torchvision, Hugging Face, DINOv2/v3, Curia, PRIMUS/ResEnc, video), feature aggregation and prefix tokens, input-channel adaptation, MIL heads (CLAM, bag_pool), video decoder |
| `test_peft.py` | every PEFT method on every encoder family: trainable parameters, identity at init, strict checkpoint round trip (`slow`), GPS masking, VPT/ConvPass token handling |
| `test_datasets.py` | dataset factory: folds, missing test split, labels and `num_classes`, image loading (16-bit, multi-channel), `data_fraction`, class-balanced sampler, precomputed features, split helpers |
| `test_augmentation.py` | every registered 2D/3D policy for 1/3/N channels with and without encoder defaults, size and normalisation rules, test-policy determinism, encoder preprocessing defaults |
| `test_cli.py` | `glovita_infer`, `glovita_extract_features`, `glovita_extract_bags`, `glovita_plot_umap` on tiny runs |
| `test_generic_image_dataset.py` | the generic image dataset |
| `test_clam.py`, `test_slice_mil.py` | CLAM and slice-bag MIL |
| `test_explain_model.py`, `test_mil_explain.py`, `test_explain_generality.py` | `glovita_explain`: LRP rules, MIL explanations, readers, end-to-end explain runs |

## Markers

- `slow`: long parametrised matrices (deselect with `-m "not slow"`)
- `requires_data`: checks against real datasets; they use the `data_root`
  fixture, which skips unless the environment variable `DATA_ROOT` points to an
  existing directory

## When Adding Something New

Add a test with synthetic data next to the area it belongs to: a new dataset
gets a tiny on-disk example in `tmp_path` and a `build_dataloaders` round trip, a
new augmentation policy is picked up by the policy sweep in `test_augmentation.py`,
a new encoder or PEFT method gets a forward/backward and checkpoint round trip.
