import numpy as np


def save_as_numpy_file(fname, data, dtype):
    """Save data to a NumPy .npy file with a specified dtype.

    Args:
        fname: Path to the output .npy file.
        data: Data to save; will be converted to a NumPy array.
        dtype: NumPy dtype to cast the data to before saving.
    """
    np.save(
        fname,
        np.asarray(data, dtype=dtype),
        allow_pickle=False,
    )
