# :dart: Feature Matcher

[![Open In Colab][colab-badge]](https://colab.research.google.com/github/woctezuma/feature-matcher/blob/main/feature_matcher_colab.ipynb)

This repository contains Python code to match representation vectors, using cosine similarity.

## Requirements

-   Install the latest version of [Python 3.X][python-download-url].
-   Install the required packages:

```bash
pip install -r requirements.txt
```

The default requirements use `faiss-cpu` (works on any machine). For GPU acceleration, replace it with `faiss-gpu` in `requirements.txt`.

FAISS is optional: when it is not installed, matching falls back to a NumPy implementation, which is convenient for small datasets.

## Usage

Run:
```bash
python match_fts.py \
 --input_dir features \
 --feature_filename fts.npy \
 --output_dir matches \
 --numpy_matches matches.npy \
 --numpy_similarity_scores scores.npy \
 --num_neighbors 10 \
 --exclude_self \
 --threshold 0.5
```

With PyTorch features saved as a `.pth` file instead:

```bash
python match_fts.py \
 --input_dir features \
 --feature_filename fts.pth \
 --output_dir matches \
 --num_neighbors 10 \
 --exclude_self
```

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--input_dir` | `features` | Folder containing the feature file. |
| `--feature_filename` | `fts.npy` | Feature file (`.npy` or `.pth`). Aliases: `--torch_features`, `--numpy_features`. |
| `--output_dir` | `matches` | Folder where outputs are saved. |
| `--numpy_matches` | `matches.npy` | Output file for matched indices (`np.uint32`). |
| `--numpy_similarity_scores` | `scores.npy` | Output file for similarity scores (`np.float16`). |
| `--num_neighbors` | `10` | Number of nearest neighbors per sample. |
| `--exclude_self` | off | Exclude self-matches (each vector matching itself). |
| `--threshold` | none | Minimum cosine similarity to keep a match. Lower scores are set to `-inf` / index `-1`. |

### Outputs

The following files will be saved in the `--output_dir` folder:
- `matches.npy`: the matched indices (as `np.uint32`) in a NumPy file,
- `scores.npy`: the similarity scores (as `np.float16`) in a NumPy file.

## Visualization

To visualize matched image pairs side by side:

```bash
pip install matplotlib pillow
python visualize_matches.py \
 --image_dir /path/to/images \
 --matches_file matches/matches.npy \
 --scores_file matches/scores.npy \
 --output_dir visualizations \
 --num_pairs 5 \
 --image_ext .jpg
```

## Testing

Run the test suite with:

```bash
pip install pytest
python -m pytest tests/ -v
```

## Scaling to large datasets

The default `IndexFlatIP` performs exact search and stores all vectors in memory. For very large datasets (millions of vectors), consider approximate indexes:

- **`IndexIVFFlat`**: inverted file index — good balance of speed and accuracy. Requires training on a sample of the data.
- **`IndexHNSW`**: graph-based — very fast approximate search with high recall.

See the [FAISS wiki](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes) for details.

## Example

For instance, to match features for images in the `balloon` dataset:

```bash
%cd /content
!git clone https://github.com/woctezuma/feature-extractor.git
%cd feature-extractor
%pip install --quiet -r requirements.txt

!wget https://github.com/matterport/Mask_RCNN/releases/download/v2.1/balloon_dataset.zip
!unzip -q balloon_dataset.zip

!python extract_fts.py --data_dir balloon

%cd /content
!git clone https://github.com/woctezuma/feature-matcher.git
%cd feature-matcher
%pip install --quiet -r requirements.txt

!python match_fts.py --input_dir /content/feature-extractor/features --exclude_self
```

## References

-   A [feature extractor][feature-extractor] for Github repositories which include a `hubconf.py` file.
-   [`match-steam-banners`][github-match-steam-banners]: retrieve games with similar store banners.
-   [`steam-DINOv2`][github-match-with-dinov2]: retrieve games with similar store banners, using Meta AI's DINOv2.

<!-- Definitions -->

[python-download-url]: <https://www.python.org/downloads/>
[feature-extractor]: <https://github.com/woctezuma/feature-extractor>
[github-match-steam-banners]: <https://github.com/woctezuma/match-steam-banners>
[github-match-with-dinov2]: <https://github.com/woctezuma/steam-DINOv2>
[colab-badge]: <https://colab.research.google.com/assets/colab-badge.svg>
