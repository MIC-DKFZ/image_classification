import math
import os
import warnings
from typing import Optional, Sequence, Tuple

import blosc2
import numpy as np

PREFETCH_THREADS = 4  # read-ahead I/O threads per read in flight (blosc2 >= 4.15)
_prefetch_pid: Optional[int] = None


def enable_prefetch(nthreads: int = PREFETCH_THREADS) -> None:
    """Turn on blosc2 read-ahead once per process (every DataLoader worker calls it again after fork/spawn).

    Read-ahead fetches the chunks a slice needs with background I/O threads while blosc2 decompresses the ones that
    have arrived; it makes reads of uncached files several times faster, most on network file systems, and costs
    a few percent on cached ones. The environment variable BLOSC_PREFETCH, if set, takes precedence (0 = off).
    """
    global _prefetch_pid
    if _prefetch_pid == os.getpid():
        return
    _prefetch_pid = os.getpid()
    if "BLOSC_PREFETCH" in os.environ or not hasattr(blosc2, "set_prefetch"):
        return
    try:
        blosc2.set_prefetch(nthreads)
    except Exception as e:  # noqa: BLE001 - read-ahead is an optimization: read without it
        warnings.warn(f"blosc2.set_prefetch({nthreads}) failed, reading without read-ahead: {e}")


class Blosc2IO:
    @staticmethod
    def open(filepath, num_threads: int = 1, mode: str = "r"):
        """
        Open a Blosc2 (.b2nd) array without reading it; slices decompress what they cover.
        Args:
            filepath: Path to the .b2nd file.
            num_threads (int): Decompression threads per read. Keep 1 when many processes read at once (DataLoader
                workers); more pays off for a single reader.
            mode (str): The Blosc2 open mode. "r" memory-maps the file.
        Returns:
            blosc2.NDArray
        """
        enable_prefetch()
        mmap = {"mmap_mode": "r"} if mode == "r" else {}
        return blosc2.open(urlpath=str(filepath), mode=mode, dparams={"nthreads": num_threads}, **mmap)

    @staticmethod
    def load(filepath, num_threads: int = 1, mode: str = "r"):
        """
        Open a Blosc2-compressed file and read its metadata.
        Args:
            filepath (str): Path to the Blosc2 file to be loaded. The filepath needs to have the extension '.b2nd'.
            num_threads (int): Decompression threads per read (see `open`).
            mode (str): The Blosc2 open mode.
        Returns:
            Tuple[blosc2.NDArray, dict]: The opened array and its metadata.
        """
        data = Blosc2IO.open(filepath, num_threads=num_threads, mode=mode)
        metadata = dict(data.schunk.meta)
        metadata.pop("b2nd", None)
        return data, metadata

    @staticmethod
    def save(
        data: np.ndarray,
        filepath: str,
        chunks: Tuple = None,
        blocks: Tuple = None,
        metadata: dict = None,
        clevel: int = 5,
        codec: blosc2.Codec = blosc2.Codec.LZ4HC,
        num_threads: int = 4,
    ):
        """
        Save a numpy array to a new Blosc2-compressed file.
        Args:
            data (np.ndarray): The array to be saved.
            filepath (str): Path to save the file, must end with ".b2nd".
            chunks (Tuple): Size of chunks for the saved file. Defaults to None.
            blocks (Tuple): Size of blocks for the saved file. Defaults to None.
            metadata (dict): Metadata to be saved with the file. Defaults to None.
            clevel (int): Compression level, ranging from 0 (no compression) to 9 (maximum compression). Defaults to 5.
            codec (blosc2.Codec): Compression codec. Defaults to LZ4HC (nnU-Net's choice): files about as small as
                ZSTD's, which decompresses several times more slowly.
            num_threads (int): Compression threads.
        Raises:
            RuntimeError: If the file extension is not ".b2nd".
        Returns:
            None
        """
        if not str(filepath).endswith(".b2nd"):
            raise RuntimeError("Blosc2 requires '.b2nd' as extension.")

        cparams = {"codec": codec, "clevel": clevel, "nthreads": num_threads}
        blosc2.asarray(
            np.ascontiguousarray(data),
            urlpath=str(filepath),
            chunks=chunks,
            blocks=blocks,
            cparams=cparams,
            mmap_mode="w+",
            meta=metadata,
        )

    @staticmethod
    def comp_blosc2_params(
        image_size: Sequence[int],
        patch_size: Sequence[int],
        bytes_per_pixel: int = 4,
        max_block_nbytes: int = 128 * 1024,
        max_chunk_nbytes: int = 6 * 1024**2,
        max_chunk_to_patch_ratio_per_axis: Optional[float] = 1.5,
        grow_singleton_patch_axes: bool = False,
    ) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        """
        Block and chunk shapes for saving an array with Blosc2, for reads of patches of `patch_size` (or whole images).

        Adapted from nnU-Net v2 (`nnunetv2.training.dataloading.nnunet_dataset.comp_blosc2_params`, Apache-2.0).
        A block is the smallest unit a read decompresses, a chunk the unit of storage: blocks follow the patch
        (rounded up to powers of two) and are shrunk to at most `max_block_nbytes`; chunks grow from one block,
        always along the axis least covered relative to its target extent, up to `max_chunk_nbytes` and
        `max_chunk_to_patch_ratio_per_axis` times the patch per axis. Both roughly follow the image's aspect ratio.

        Args:
            image_size: (C, X, Y, Z); (X, Y, Z) and (H, W) images are accepted too and get blocks/chunks of the same
                rank. The channel axis of blocks and chunks is always 1.
            patch_size: spatial patch, (X, Y, Z), or (Y, Z) for 2D patches (taken as (1, Y, Z)).
            bytes_per_pixel: item size of the stored dtype.
            max_block_nbytes, max_chunk_nbytes: caps on the bytes of one block / chunk.
            max_chunk_to_patch_ratio_per_axis: chunks extend at most this many patch lengths per axis (None: no limit).
            grow_singleton_patch_axes: also grow chunks along axes where the patch has length 1.
        Returns:
            (blocks, chunks), each with the rank of `image_size`.
        """
        image_size = tuple(int(i) for i in image_size)
        if len(image_size) not in (2, 3, 4):
            raise ValueError(f"image_size must be (C, X, Y, Z), (X, Y, Z) or (H, W). Got {image_size}.")
        if len(patch_size) not in (2, 3):
            raise ValueError(f"patch_size must be a 2D or 3D spatial shape. Got {patch_size}.")
        if bytes_per_pixel <= 0 or max_block_nbytes <= 0 or max_chunk_nbytes <= 0:
            raise ValueError("bytes_per_pixel, max_block_nbytes and max_chunk_nbytes must be positive.")
        if max_chunk_to_patch_ratio_per_axis is not None and max_chunk_to_patch_ratio_per_axis < 1.0:
            raise ValueError("max_chunk_to_patch_ratio_per_axis must be >= 1.0 or None.")
        num_squeezes = 4 - len(image_size)
        image_size = (1,) * num_squeezes + image_size
        if any(i <= 0 for i in image_size):
            raise ValueError(f"All image_size entries must be positive. Got {image_size}.")

        def ceil_pow2(n: int) -> int:
            return 1 if n <= 1 else 1 << (n - 1).bit_length()

        def prev_pow2_below(n: int) -> int:
            return 1 if n <= 1 else 1 << ((n - 1).bit_length() - 1)

        def nbytes(shape: Sequence[int]) -> int:
            return math.prod(int(i) for i in shape) * int(bytes_per_pixel)

        is_2d_patch = len(patch_size) == 2
        patch_spatial = (1, *(int(i) for i in patch_size)) if is_2d_patch else tuple(int(i) for i in patch_size)
        if any(i <= 0 for i in patch_spatial):
            raise ValueError(f"All patch_size entries must be positive. Got {patch_size}.")
        image_spatial = image_size[1:]
        if max_chunk_to_patch_ratio_per_axis is None:
            target_spatial = image_spatial
        else:
            target_spatial = tuple(
                min(image_spatial[ax], int(math.floor(max_chunk_to_patch_ratio_per_axis * patch_spatial[ax])))
                for ax in range(3)
            )
        target_spatial = tuple(max(1, int(i)) for i in target_spatial)

        # blocks: the patch rounded up to powers of two, then the axis largest relative to its target halved
        # until the block fits (ties go to later axes)
        block = [1] + [min(ceil_pow2(p), img) for p, img in zip(patch_spatial, image_spatial)]
        block_cap = min(max_block_nbytes, max_chunk_nbytes)
        while nbytes(block) > block_cap:
            axes = [ax for ax in range(3) if block[ax + 1] > 1]
            if not axes:
                raise ValueError(f"Cannot fit the minimum block {tuple(block)} into {block_cap} bytes "
                                 f"with bytes_per_pixel={bytes_per_pixel}.")
            ax = max(axes, key=lambda a: (block[a + 1] / target_spatial[a], a))
            block[ax + 1] = max(1, prev_pow2_below(block[ax + 1]))

        # chunks: grow by one block along the least covered axis (ties: the larger image axis) within the caps
        chunk = block.copy()
        while True:
            candidates = []
            for ax in range(3):
                if (is_2d_patch and ax == 0) or (patch_spatial[ax] == 1 and not grow_singleton_patch_axes):
                    continue
                if chunk[ax + 1] >= image_spatial[ax] or chunk[ax + 1] >= target_spatial[ax]:
                    continue
                candidate = chunk.copy()
                candidate[ax + 1] = min(candidate[ax + 1] + block[ax + 1], image_spatial[ax], target_spatial[ax])
                if candidate[ax + 1] == chunk[ax + 1] or nbytes(candidate) > max_chunk_nbytes:
                    continue
                candidates.append(
                    ((chunk[ax + 1] / target_spatial[ax], -image_spatial[ax], ax, -nbytes(candidate)), candidate)
                )
            if not candidates:
                break
            chunk = min(candidates, key=lambda item: item[0])[1]

        return tuple(int(i) for i in block[num_squeezes:]), tuple(int(i) for i in chunk[num_squeezes:])
