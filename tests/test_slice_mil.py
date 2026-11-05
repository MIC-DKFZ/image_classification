import pytest
import torch

from glovita.cli.extract_slice_bags import to_slice_stack
from glovita.models.heads.mil.bag_pool import BagPoolHead
from glovita.models.img_encoder.curia import preprocess_curia_slices


@pytest.mark.parametrize("pooling", ["mean", "max", "mean_max"])
def test_bag_pool_ignores_padding(pooling):
    torch.manual_seed(0)
    head = BagPoolHead(input_dim=8, num_classes=3, pooling=pooling).eval()
    bag_a, bag_b = torch.randn(5, 8), torch.randn(2, 8)
    padded = torch.zeros(2, 5, 8)
    padded[0], padded[1, :2] = bag_a, bag_b
    padded[1, 2:] = 1e4  # padding must not leak into the pooled feature
    mask = torch.tensor([[True] * 5, [True, True, False, False, False]])

    batched = head({"features": padded, "mask": mask})
    single = torch.cat([head(bag_a), head(bag_b)])
    assert batched.shape == (2, 3)
    assert torch.allclose(batched, single, atol=1e-5)


def test_to_slice_stack_orientation():
    # LPS (z, y, x): z -> S, y -> P, x -> L
    z, y, x = torch.meshgrid(torch.arange(4), torch.arange(5), torch.arange(6), indexing="ij")
    volume = (100 * z + 10 * y + x).float()

    axial = to_slice_stack(volume, "axial")  # rows -> P, cols -> L
    assert axial.shape == (4, 5, 6) and axial[1, 2, 3] == 123

    coronal = to_slice_stack(volume, "coronal")  # rows -> I, cols -> L
    assert coronal.shape == (5, 4, 6)
    assert coronal[2, 0, 3] == 100 * 3 + 20 + 3  # first row is the most superior slice

    sagittal = to_slice_stack(volume, "sagittal")  # rows -> I, cols -> P
    assert sagittal.shape == (6, 4, 5)
    assert sagittal[3, 0, 4] == 100 * 3 + 40 + 3


def test_preprocess_curia_slices():
    slices = torch.randn(3, 40, 30) * 300 - 200
    slices[2] = -50.0  # constant slice is centred only
    out = preprocess_curia_slices(slices, size=64)
    assert out.shape == (3, 1, 64, 64)
    assert torch.allclose(out[:2].mean(dim=(1, 2, 3)), torch.zeros(2), atol=1e-4)
    assert torch.allclose(out[:2].std(dim=(1, 2, 3)), torch.ones(2), atol=1e-4)
    assert torch.allclose(out[2], torch.zeros_like(out[2]), atol=1e-4)


def test_precomputed_bags_preload_matches_disk(tmp_path):
    import h5py
    import numpy as np

    from glovita.datasets.precomputed_features import PrecomputedFeaturesDataset

    path = tmp_path / "bags.h5"
    with h5py.File(path, "w") as f:
        f["features"] = np.random.default_rng(0).standard_normal((9, 4)).astype(np.float16)
        f["labels"] = np.array([0, 1, 1])
        f["bag_ptr"] = np.array([0, 2, 7, 9])
    disk, memory = PrecomputedFeaturesDataset(path), PrecomputedFeaturesDataset(path, preload=True)
    for i in range(3):
        (a, la), (b, lb) = disk[i], memory[i]
        assert torch.equal(a, b) and la == lb
    assert memory[1][0].shape == (5, 4) and memory[1][0].dtype == torch.float32


@pytest.mark.parametrize("preload", [False, True])
@pytest.mark.parametrize("layout", ["variable", "fixed"])
def test_precomputed_standardization_uses_train_stats(tmp_path, preload, layout):
    import h5py
    import numpy as np

    from glovita.datasets.precomputed_features import PrecomputedFeaturesDataset

    rng = np.random.default_rng(0)
    shape = (12, 4) if layout == "variable" else (3, 4, 4)
    x = (0.005 + 2e-4 * rng.standard_normal(shape)).astype(np.float32)  # tiny spread, like frozen CNN features
    path = tmp_path / "bags.h5"
    with h5py.File(path, "w") as f:
        f["features"] = x
        f["labels"] = np.array([0, 1, 1])
        if layout == "variable":
            f["bag_ptr"] = np.array([0, 2, 7, 12])
    train = PrecomputedFeaturesDataset(path, preload=preload)
    mean, std = train.compute_feature_stats(chunk_rows=3)  # several chunks
    flat = x.reshape(-1, 4).astype(np.float64)
    assert np.allclose(mean, flat.mean(0), rtol=1e-6) and np.allclose(std, flat.std(0), rtol=1e-4)

    other = PrecomputedFeaturesDataset(path, preload=not preload)
    raw = other[1][0]
    train.standardize(mean, std)
    other.standardize(mean, std)
    expected = (raw - torch.from_numpy(mean)) / torch.from_numpy(std)
    assert torch.allclose(train[1][0], expected, atol=1e-4) and torch.allclose(other[1][0], expected, atol=1e-4)
    stacked = torch.cat([train[i][0].reshape(-1, 4) for i in range(3)])
    assert torch.allclose(stacked.mean(0), torch.zeros(4), atol=1e-4)
    assert torch.allclose(stacked.std(0, unbiased=False), torch.ones(4), atol=1e-3)


def test_claim_log_dir_never_shares(tmp_path):
    from glovita.cli.train import claim_log_dir

    first = claim_log_dir(tmp_path / "group", "0")
    second = claim_log_dir(tmp_path / "group", "0")
    assert first == tmp_path / "group" / "0"
    assert second != first and second.parent == first.parent and second.name.startswith("0_")
