import argparse


def get_parser():
    """Build the command-line argument parser for the feature matcher.

    Returns:
        An argparse.ArgumentParser with all supported arguments.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir",
        type=str,
        default='matches',
        help="The path to the output folder where matches and similarity scores will be saved.",
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="features",
        help="The path to the input folder where features are stored.",
    )
    parser.add_argument(
        "--numpy_matches",
        type=str,
        default="matches.npy",
        help="An output file with the matches in NumPy format.",
    )
    parser.add_argument(
        "--numpy_similarity_scores",
        type=str,
        default="scores.npy",
        help="An output file with the similarity scores in NumPy format.",
    )
    parser.add_argument(
        "--feature_filename",
        "--torch_features",
        "--numpy_features",
        type=str,
        default="fts.npy",
        help="An input file with the features in NumPy (.npy) or PyTorch (.pth) format.",
    )
    parser.add_argument(
        "--num_neighbors",
        type=int,
        default=10,
        help="Desired number of nearest neighbors to retrieve.",
    )
    parser.add_argument(
        "--exclude_self",
        action="store_true",
        help="Exclude self-matches (each vector matching itself) from the results.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Minimum cosine similarity score to keep a match. Matches below this are discarded.",
    )

    return parser
