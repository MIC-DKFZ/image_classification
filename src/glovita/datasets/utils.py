import multiprocessing
import random
import zlib

import numpy as np
import torch


def seed_worker(worker_id):
    """Per-worker RNG seeding for reproducible DataLoader behaviour."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _index_key(index) -> int:
    try:
        return int(index) & 0xFFFFFFFF
    except (TypeError, ValueError):
        return zlib.crc32(repr(index).encode())


class EpochBatchSeeder:
    """``worker_init_fn`` that makes worker randomness a function of (data seed, epoch, batch indices).

    Torch seeds each worker once when it starts, so with persistent workers the augmentation streams run on across
    epochs and cannot be reproduced after a resume. This seeder instead reseeds python, numpy and torch in the
    worker before every batch from the data seed, the epoch and the batch's sample indices, so every batch is
    augmented the same whichever worker loads it, whether workers persist, and how many there are. The trainer sets
    the data seed (drawn from the seeded torch RNG, saved in last.pt) and the epoch through shared memory before each
    epoch's iterator is created; batches are queued only after that, so they always see the current epoch.

    Workers only: with ``num_workers=0`` loading runs in the main process, whose restored RNG state is exact anyway.
    """

    def __init__(self):
        self._state = multiprocessing.Array("q", [0, 0], lock=False)  # data seed, epoch

    @property
    def data_seed(self) -> int:
        return int(self._state[0])

    def set_data_seed(self, seed: int) -> None:
        self._state[0] = int(seed) & 0x7FFFFFFFFFFFFFFF

    def set_epoch(self, epoch: int) -> None:
        self._state[1] = int(epoch)

    def __call__(self, worker_id: int) -> None:
        seed_worker(worker_id)
        info = torch.utils.data.get_worker_info()
        dataset = info.dataset if info is not None else None
        if dataset is None or isinstance(dataset, torch.utils.data.IterableDataset):
            return
        getitems = getattr(dataset, "__getitems__", None)
        state = self._state

        def reseeding_getitems(indices):
            words = [state[0] & 0xFFFFFFFF, state[0] >> 32, state[1] & 0xFFFFFFFF, *map(_index_key, indices)]
            seed = int(np.random.SeedSequence(words).generate_state(2, dtype=np.uint64)[0]) & 0x7FFFFFFFFFFFFFFF
            random.seed(seed)
            np.random.seed(seed % 2**32)
            torch.manual_seed(seed)
            if getitems:
                return getitems(indices)
            return [dataset[i] for i in indices]

        # torch's map-style fetcher calls ``dataset.__getitems__(batch_indices)`` when the attribute exists; setting it
        # on this worker's copy of the dataset leaves the main process' dataset untouched.
        dataset.__getitems__ = reseeding_getitems


def find_batch_seeder(loader) -> "EpochBatchSeeder | None":
    """The ``EpochBatchSeeder`` of a (possibly Accelerate-prepared) DataLoader, if it uses one."""
    for candidate in (loader, getattr(loader, "base_dataloader", None)):
        fn = getattr(candidate, "worker_init_fn", None)
        if isinstance(fn, EpochBatchSeeder):
            return fn
    return None
