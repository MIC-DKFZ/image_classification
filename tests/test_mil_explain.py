import csv
import json

import h5py
import numpy as np
import pytest
import torch

from glovita.configs.model import BagPoolHeadConfig, ClamHeadConfig
from glovita.explain.geometry import BagGeometry, InstanceBoxes
from glovita.explain.metrics import auroc, region_metrics
from glovita.explain.relevance import bag_scores, explain_bag, faithfulness, target_vector, token_relevance
from glovita.explain.tokens import VolumePatchTokens, crop_padded, token_box_starts
from glovita.models.factory import build_head


def _perturb(head, scale=0.1):
    torch.manual_seed(1)
    with torch.no_grad():
        for p in head.parameters():
            p.add_(scale * torch.randn_like(p))  # non-trivial biases and LayerNorm affine
    return head


def _clam(variant="sb", n_classes=2, cosine=True, feature_prep=True, dim=16):
    torch.manual_seed(0)
    config = ClamHeadConfig(variant=variant, size_arg="tiny", cosine_head=cosine, feature_prep=feature_prep)
    return _perturb(build_head(config, input_dim=dim, output_dim=n_classes)).eval()


def _bag_pool(pooling="mean", n_classes=2, dim=16):
    torch.manual_seed(0)
    return _perturb(build_head(BagPoolHeadConfig(pooling=pooling), input_dim=dim, output_dim=n_classes)).eval()


def _zero_biases(head):
    with torch.no_grad():
        for name, p in head.named_parameters():
            if name.endswith("bias"):
                p.zero_()
    return head


HEADS = [
    pytest.param(lambda n: _clam("sb", n, cosine=True), id="clam_sb_cosine"),
    pytest.param(lambda n: _clam("sb", n, cosine=False), id="clam_sb_linear"),
    pytest.param(lambda n: _clam("mb", n, cosine=True), id="clam_mb_cosine"),
    pytest.param(lambda n: _clam("mb", n, cosine=False, feature_prep=False), id="clam_mb_linear_noprep"),
    pytest.param(lambda n: _bag_pool("mean", n), id="bag_pool_mean"),
    pytest.param(lambda n: _bag_pool("max", n), id="bag_pool_max"),
    pytest.param(lambda n: _bag_pool("mean_max", n), id="bag_pool_mean_max"),
]


@pytest.mark.parametrize("make_head", HEADS)
@pytest.mark.parametrize("n_classes", [2, 3])
def test_lrp_conserves_the_explained_score(make_head, n_classes):
    head = make_head(n_classes)
    features = torch.randn(23, 16)
    target = target_vector(n_classes, n_classes - 1)
    out = head.explain_instances(features, target)
    score = target @ head(features).reshape(-1)
    assert torch.allclose(out["score"], score, atol=1e-5)
    assert torch.allclose(out["lrp"].sum() + out["bias"], score, atol=1e-4)
    # lrp_scale carries the relevance through the linearised pre-activations
    assert torch.allclose((out["lrp_scale"] * head.lrp_linearized(features)).sum(-1), out["lrp"], atol=1e-5)


@pytest.mark.parametrize("make_head", HEADS)
def test_token_relevance_splits_instance_relevance(make_head):
    head = _zero_biases(make_head(2))  # without biases (incl. the LayerNorm shift) nothing stays unassigned
    torch.manual_seed(2)
    tokens = torch.randn(27, 16)
    features = torch.randn(9, 16)
    features[4] = tokens.mean(dim=0)
    out = head.explain_instances(features, target_vector(2, 1))
    split = token_relevance(head, tokens, out["lrp_scale"][4])
    assert split.shape == (27,)
    assert torch.allclose(split.sum(), out["lrp"][4], atol=1e-4)

    std = torch.rand(16) + 0.5  # standardisation without a shift is linear as well
    out = head.explain_instances((features / std), target_vector(2, 1))
    split = token_relevance(head, tokens, out["lrp_scale"][4], standardize=(torch.zeros(16), std))
    assert torch.allclose(split.sum(), out["lrp"][4], atol=1e-4)


def test_explain_bag_methods_and_faithfulness():
    head = _clam("sb", 2)
    torch.manual_seed(3)
    features = torch.randn(30, 16)
    target = target_vector(2, 1)
    relevances, info = explain_bag(head, features, target, ("lrp", "single", "ig", "attention", "instance"), ig_steps=128)
    assert set(relevances) == {"lrp", "single", "ig", "attention", "instance"}
    assert all(v.shape == (30,) for v in relevances.values())
    assert np.isclose(relevances["attention"].sum(), 1.0, atol=1e-5)
    single = bag_scores(head, features[3:4].unsqueeze(0), target)
    assert np.isclose(relevances["single"][3], float(single), atol=1e-5)
    assert np.isclose(info["score"], relevances["lrp"].sum() + info["bias"], atol=1e-4)

    linear = _bag_pool("mean")
    relevances, _ = explain_bag(linear, features, target, ("lrp",))
    results = faithfulness(linear, features, target, relevances, steps=10)
    assert results["lrp"]["srg"] > results["random"]["srg"]
    assert results["lrp"]["aupc_morf"] < results["lrp"]["aupc_lerf"]


def test_faithfulness_sign_flip_equals_explaining_the_other_class():
    head = _clam("sb", 2)
    torch.manual_seed(4)
    features = torch.randn(25, 16)
    methods = ("lrp", "attention")
    rel_1, _ = explain_bag(head, features, target_vector(2, 1), methods)
    rel_0, _ = explain_bag(head, features, target_vector(2, 0), methods)
    flipped = faithfulness(head, features, target_vector(2, 1), rel_1, steps=8, sign=-1.0)
    direct = faithfulness(head, features, target_vector(2, 0), rel_0, steps=8)
    for method in ("lrp", "attention", "random"):
        assert np.isclose(flipped[method]["srg"], direct[method]["srg"], atol=1e-4)


def test_geometry_from_attrs():
    patches = BagGeometry.from_attrs({"patch_size": json.dumps([4, 4, 4])})
    boxes = patches.boxes(np.array([[-1, 0, 2], [0, 4, 4]]))
    lo, hi = boxes.clipped((3, 10, 10))
    assert lo.tolist() == [[0, 0, 2], [0, 4, 4]] and hi.tolist() == [[3, 4, 6], [3, 8, 8]]

    slices = BagGeometry.from_attrs({"plane": "coronal"})
    assert slices.stack_axis == 1
    boxes = slices.boxes(np.array([5, 6]), image_shape=(8, 9, 10))
    assert boxes.start.tolist() == [[0, 5, 0], [0, 6, 0]] and boxes.size.tolist() == [[8, 1, 10], [8, 1, 10]]

    explicit = BagGeometry.from_attrs({"instance_size": b"[-1, 32, 32]", "image_axes": "cyx", "patch_size": "[1, 1, 1]"})
    assert explicit.instance_size == (-1, 32, 32) and explicit.image_axes == "cyx" and explicit.stack_axis is None
    assert BagGeometry.from_attrs({}) is None


def test_boxes_profile_plane_and_counts():
    boxes = InstanceBoxes(np.array([[0, 0, 0], [2, 2, 2], [-2, 0, 0]]), np.array([[4, 4, 4], [4, 4, 4], [4, 2, 2]]))
    values = np.array([1.0, -2.0, 0.5])
    shape = (6, 6, 6)
    assert np.isclose(boxes.profile(values, 0, 6).sum(), values.sum())
    planes = sum(boxes.plane(values, 1, i, shape).sum() for i in range(6))
    assert np.isclose(planes, values.sum())
    mask = np.zeros(shape, dtype=bool)
    mask[3, 3, 3] = True
    assert boxes.count_inside(mask).tolist() == [1, 1, 0]
    assert boxes.extent() == (6, 6, 6)


def test_box_operations_match_brute_force():
    rng = np.random.default_rng(7)
    shape = (13, 17, 11)
    start = rng.integers(-6, 15, size=(300, 3))
    boxes = InstanceBoxes(start, rng.integers(1, 9, size=(300, 3)))
    values = rng.normal(size=300)
    mask = rng.random(shape) < 0.2
    lo, hi = boxes.clipped(shape)
    regions = [tuple(slice(a, b) for a, b in zip(lo[i], hi[i])) for i in range(len(boxes))]
    assert boxes.count_inside(mask).tolist() == [int(mask[r].sum()) for r in regions]

    dense = np.zeros(shape)
    for value, region in zip(values, regions):
        voxels = np.prod([r.stop - r.start for r in region])
        if voxels:
            dense[region] += value / voxels
    for axis in range(3):
        for index in (0, 5, shape[axis] - 1):
            assert np.allclose(boxes.plane(values, axis, index, shape), np.take(dense, index, axis=axis))
    expected = np.zeros(shape[0])
    for value, a, b in zip(values, lo[:, 0], hi[:, 0]):
        if b > a:
            expected[a:b] += value / (b - a)
    assert np.allclose(boxes.profile(values, 0, shape[0]), expected)


def test_region_metrics_and_auroc():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    scores, positive = rng.normal(size=50).round(1), rng.random(50) < 0.3  # rounding creates ties
    assert np.isclose(auroc(positive, scores), roc_auc_score(positive, scores))

    relevance = np.array([-1.0, 0.2, 3.0, 0.0])
    metrics = region_metrics(relevance, np.array([False, False, True, False]), signed=True, prefix="m_")
    assert metrics["m_chance"] == 0.25 and np.isclose(metrics["m_share"], 3.0 / 3.2)
    assert metrics["m_auroc"] == 1.0 and metrics["m_top1"] == 1.0 and metrics["m_top3"] == 1.0


def test_crop_padded():
    volume = np.arange(27, dtype=np.float32).reshape(3, 3, 3)
    crop = crop_padded(volume, (-1, 1, 0), (4, 2, 3), fill=-5.0)
    assert crop.shape == (4, 2, 3)
    assert (crop[0] == -5).all() and np.array_equal(crop[1:], volume[:, 1:3, :])


class _IntensityTokens(VolumePatchTokens):
    """Tokens that are the mean intensity of their 4^3 voxels, to check where token boxes are placed."""

    def __init__(self):
        self.patch_size, self.device, self.batch_size, self.autocast_dtype = (8, 12, 16), torch.device("cpu"), 2, None
        self.encoder = type("E", (), {"forward_token_grid": staticmethod(lambda x: torch.nn.functional.avg_pool3d(x, 4))})()


def test_token_boxes_cover_the_voxels_their_tokens_encode():
    tokens = _IntensityTokens()
    volume = np.zeros((20, 30, 40), dtype=np.float32)
    for bright in [(3, 5, 7), (9, 12, 21), (2, 1, 30)]:
        volume[:] = 0
        volume[bright] = 1.0
        for start in [(0, 0, 0), (1, 2, 6), (-2, -3, 18)]:  # incl. a padded patch
            grid = tokens(volume, np.array([start]))[0]  # (1, gz, gy, gx)
            starts = token_box_starts(start, tuple(grid.shape[1:]), tokens.token_size(tuple(grid.shape[1:])))
            hit = int(grid[0].flatten().argmax())
            inside = all(s <= b < s + 4 for s, b in zip(starts[hit], bright))
            in_patch = all(s <= b < s + p for s, b, p in zip(start, bright, tokens.patch_size))
            assert inside == in_patch, (bright, start, starts[hit])


def test_figure_rows_skip_a_negligible_sign():
    from glovita.explain.plotting import _anchors

    values = np.array([-3.0, -1.0, 0.05, -0.5])
    rows = _anchors(values, values)
    assert len(rows) == 1 and rows[0][0].startswith("strongest evidence against") and rows[0][1] == 0
    rows = _anchors(np.array([2.0, -1.0, 0.5]), np.array([2.0, -1.0, 0.5]))
    assert [label.split(" (")[0] for label, _ in rows] == ["strongest evidence for", "strongest evidence against"]


def test_unsigned_figure_is_labelled_by_its_name(tmp_path, monkeypatch):
    import matplotlib.figure

    from glovita.explain.plotting import CaseFigure, plot_case

    texts = []
    def collect(fig, *args, **kwargs):
        for ax in fig.axes:
            texts.extend([ax.get_title(loc="left"), ax.get_title(), ax.get_ylabel()])
            texts.extend(t.get_text() for t in (ax.get_legend().get_texts() if ax.get_legend() else ()))

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", collect)
    boxes = InstanceBoxes(np.array([[0, 0, 0], [4, 0, 0]]), np.array([[4, 8, 8], [4, 8, 8]]))
    plot_case(CaseFigure("c", "t", (8, 8, 8), boxes, np.array([0.2, 0.8]), signed=False, value_name="attention"), tmp_path / "f.png")
    joined = " | ".join(texts)
    assert "highest attention" in joined and "attention per voxel" in joined and "evidence" not in joined


# ---------------------------------------------------------------------------
# end to end: a tiny 3D dataset, a CLAM run and a stand-in token encoder


class _TokenEncoder(torch.nn.Module):
    """Stand-in for an nnFoundation encoder: 4^3-voxel tokens, the feature is their mean."""

    def __init__(self, dim=16):
        super().__init__()
        torch.manual_seed(5)
        self.weight, self.bias = torch.randn(dim), torch.randn(dim)

    def forward_token_grid(self, x):
        pooled = torch.nn.functional.avg_pool3d(x, 4)  # (B, 1, 2, 2, 2)
        return torch.tanh(pooled * self.weight.view(1, -1, 1, 1, 1) + self.bias.view(1, -1, 1, 1, 1))


class _StandInTokens(VolumePatchTokens):
    def __init__(self):
        self.patch_size, self.device, self.batch_size, self.autocast_dtype = (8, 8, 8), torch.device("cpu"), 2, None
        self.encoder = _TokenEncoder()


def _write_dataset(root, case_ids):
    from glovita.datasets.blosc2io import Blosc2IO

    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir()
    rng = np.random.default_rng(0)
    encoder = _StandInTokens()
    features, coords, ptr = [], [], [0]
    starts = np.array(np.meshgrid(*[[0, 8, 16]] * 3, indexing="ij")).reshape(3, -1).T
    for i, case in enumerate(case_ids):
        volume = rng.normal(size=(24, 24, 24)).astype(np.float32)
        mask = np.zeros((24, 24, 24), dtype=np.uint8)
        mask[2:22, 2:22, 2:22] = 2  # organ
        if i % 2:
            volume[10:14, 10:14, 10:14] += 3.0
            mask[10:14, 10:14, 10:14] = 1  # lesion
        Blosc2IO.save(volume[None], str(root / "images" / f"{case}.b2nd"))
        Blosc2IO.save(mask[None], str(root / "masks" / f"{case}.b2nd"))
        grids = encoder(volume, starts)
        features.append(grids.flatten(2).mean(dim=2).numpy())
        coords.append(starts)
        ptr.append(ptr[-1] + len(starts))
    path = root / "bags.h5"
    with h5py.File(path, "w") as f:
        f["features"] = np.concatenate(features).astype(np.float16)
        f["coords"] = np.concatenate(coords).astype(np.int32)
        f["bag_ptr"] = np.array(ptr)
        f["labels"] = np.array([i % 2 for i in range(len(case_ids))])
        f["case_ids"] = np.array(case_ids, dtype=h5py.string_dtype())
        f.attrs["patch_size"] = json.dumps([8, 8, 8])
        f.attrs["checkpoint"] = "unused"
        f.attrs["data_root_dir"] = "/cluster/root"  # mapped with path_map
    return path


def _write_run(run_dir, bags):
    from glovita.configs.data import PrecomputedFeaturesConfig
    from glovita.configs.model import ModelConfig, PrecomputedEncoderConfig
    from glovita.configs.root import RootConfig
    from glovita.models.factory import build_model

    config = RootConfig(
        data=PrecomputedFeaturesConfig(
            data_root_dir=bags.parent, num_classes=2, train_features_file=bags, val_features_file=bags
        ),
        model=ModelConfig(encoder=PrecomputedEncoderConfig(feature_dim=16), head=ClamHeadConfig(variant="sb", size_arg="tiny")),
    )
    config.training.epochs = 1
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "config.json").write_text(config.model_dump_json())
    torch.manual_seed(0)
    model = build_model(config.model, output_dim=2)
    torch.save({"model": model.state_dict(), "epoch": 0}, run_dir / "checkpoints" / "last.pt")


def test_explain_mil_end_to_end(tmp_path, monkeypatch):
    from glovita.cli.explain import ExplainConfig, main

    case_ids = [f"case{i}" for i in range(4)]
    bags = _write_dataset(tmp_path / "data", case_ids)
    _write_run(tmp_path / "runs" / "0", bags)
    monkeypatch.setattr(VolumePatchTokens, "from_attrs", classmethod(lambda cls, *args, **kwargs: _StandInTokens()))

    config = ExplainConfig(
        exp_dir=tmp_path / "runs",
        output_dir=tmp_path / "out",
        path_map=[f"/cluster/root={tmp_path / 'data'}"],
        target_labels=[1],
        context_labels=[2],
        group_by=["missing_column"],
        num_figures=2,
        token_relevance=True,
        token_top_k=1,
        ig_steps=8,
        faithfulness=True,
        faithfulness_steps=5,
    )
    main(config)

    out = tmp_path / "out" / "0"
    with (out / "per_case.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["case_id"] for r in rows] == case_ids
    assert all(float(r["lrp_conservation_error"]) < 1e-3 for r in rows)
    assert all(r["lrp_srg"] != "" and r["random_srg"] != "" for r in rows)
    lesion_rows = [r for r in rows if r["label"] == "1"]
    assert all(r["lrp_target_chance"] != "" and r["lrp_context_share"] != "" for r in lesion_rows)
    assert all(r["lrp_target_chance"] == "" for r in rows if r["label"] == "0")  # no lesion, no target metrics

    figures = sorted(p.stem for p in (out / "figures").glob("*.png"))
    assert len(figures) == 2
    token_rows = [r for r in rows if r["case_id"] in figures]
    assert all(float(r["token_feature_cosine_min"]) > 0.99 for r in token_rows)  # tokens reproduce the stored features
    with np.load(out / "relevance" / f"{figures[0]}.npz") as saved:
        assert saved["token_relevance"].shape[1:] == (2, 2, 2)
        assert saved["box_start"].shape == (27, 3) and saved["relevance_lrp"].shape == (27,)
    summary = json.loads((out / "summary.json").read_text())
    assert {"all", "correct", "label=0", "label=1", "missing_column="} <= set(summary)
    assert json.loads((tmp_path / "out" / "summary.json").read_text())


def test_explain_mil_without_masks_or_images(tmp_path):
    from glovita.cli.explain import ExplainConfig, main

    bags = _write_dataset(tmp_path / "data", ["a", "b"])
    _write_run(tmp_path / "run", bags)
    main(ExplainConfig(exp_dir=tmp_path / "run", output_dir=tmp_path / "out", num_figures=2, methods=["lrp", "attention"], faithfulness=True, faithfulness_steps=4))
    out = tmp_path / "out" / "run"
    with (out / "per_case.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 and "lrp_target_share" not in rows[0]  # data root not mapped: no masks, no images
    assert len(list((out / "figures").glob("*.png"))) == 2  # relevance drawn without the image


class _FeatureEncoder(torch.nn.Module):
    """The stand-in token encoder as a module whose feature is the token mean (as glovita_extract_bags stores it)."""

    def __init__(self):
        super().__init__()
        tokens = _TokenEncoder()
        self.register_buffer("weight", tokens.weight)
        self.register_buffer("bias", tokens.bias)

    def forward_features(self, x):
        pooled = torch.nn.functional.avg_pool3d(x, 4)
        grid = torch.tanh(pooled * self.weight.view(1, -1, 1, 1, 1) + self.bias.view(1, -1, 1, 1, 1))
        return grid.flatten(2).mean(dim=2)


def test_explain_mil_input_relevance(tmp_path, monkeypatch):
    import glovita.explain.instance_input as instance_input
    from glovita.cli.explain import ExplainConfig, main

    case_ids = [f"case{i}" for i in range(4)]
    bags = _write_dataset(tmp_path / "data", case_ids)
    _write_run(tmp_path / "runs" / "0", bags)
    monkeypatch.setattr(instance_input, "build_instance_inputs", lambda *args, **kwargs: instance_input.PatchInputs(_FeatureEncoder(), (8, 8, 8)))
    main(ExplainConfig(
        exp_dir=tmp_path / "runs", output_dir=tmp_path / "out", path_map=[f"/cluster/root={tmp_path / 'data'}"], device="cpu",
        target_labels=[1], context_labels=[2], num_figures=2, input_relevance=True, input_block=4, methods=["lrp"],
    ))
    out = tmp_path / "out" / "0"
    with (out / "per_case.csv").open() as f:
        rows = {r["case_id"]: r for r in csv.DictReader(f)}
    inputs = sorted(p.stem.removesuffix("_input") for p in (out / "figures").glob("*_input.png"))
    assert len(inputs) == 2
    for case in inputs:
        assert float(rows[case]["input_feature_cosine_min"]) > 0.99  # the adapter reproduces the stored features
        assert rows[case]["input_context_share"] != ""
        with np.load(out / "relevance" / f"{case}.npz") as saved:
            assert saved["input_relevance"].shape == (6, 6, 6) and tuple(saved["input_block"]) == (4, 4, 4)
            assert saved["input_assigned"].shape == (27,)
