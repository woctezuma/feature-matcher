from src.parser_utils import get_parser


def test_parser_defaults():
    parser = get_parser()
    args = parser.parse_args([])
    assert args.output_dir == 'matches'
    assert args.input_dir == 'features'
    assert args.numpy_matches == 'matches.npy'
    assert args.numpy_similarity_scores == 'scores.npy'
    assert args.feature_filename == 'fts.npy'
    assert args.num_neighbors == 10
    assert args.exclude_self is False
    assert args.threshold is None


def test_parser_exclude_self_flag():
    parser = get_parser()
    args = parser.parse_args(['--exclude_self'])
    assert args.exclude_self is True


def test_parser_threshold():
    parser = get_parser()
    args = parser.parse_args(['--threshold', '0.8'])
    assert args.threshold == 0.8


def test_parser_alternative_feature_names():
    parser = get_parser()
    args = parser.parse_args(['--torch_features', 'fts.pth'])
    assert args.feature_filename == 'fts.pth'
    args = parser.parse_args(['--numpy_features', 'fts.npy'])
    assert args.feature_filename == 'fts.npy'


def test_parser_num_neighbors():
    parser = get_parser()
    args = parser.parse_args(['--num_neighbors', '20'])
    assert args.num_neighbors == 20
