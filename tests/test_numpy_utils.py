import numpy as np

from src.numpy_utils import save_as_numpy_file


def test_save_as_numpy_file_creates_file(tmp_path):
    fname = tmp_path / "test.npy"
    data = np.array([1.0, 2.0, 3.0])
    save_as_numpy_file(fname, data, np.float32)
    assert fname.exists()


def test_save_as_numpy_file_dtype(tmp_path):
    fname = tmp_path / "test.npy"
    data = [1, 2, 3]
    save_as_numpy_file(fname, data, np.int64)
    loaded = np.load(fname)
    assert loaded.dtype == np.int64
    assert list(loaded) == [1, 2, 3]


def test_save_as_numpy_file_no_pickle(tmp_path):
    fname = tmp_path / "test.npy"
    save_as_numpy_file(fname, np.array([1.0]), np.float16)
    loaded = np.load(fname, allow_pickle=False)
    assert loaded.dtype == np.float16
