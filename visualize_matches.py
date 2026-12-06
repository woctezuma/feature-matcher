import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def load_image(path):
    return Image.open(path).convert('RGB')


def visualize_matches(
    image_dir,
    matches_file,
    scores_file,
    output_dir,
    num_pairs=5,
    image_ext=".jpg",
):
    """Visualize matched image pairs side by side with their similarity scores.

    Args:
        image_dir: Directory containing the source images.
        matches_file: Path to the .npy file with matched indices.
        scores_file: Path to the .npy file with similarity scores.
        output_dir: Directory where visualization images will be saved.
        num_pairs: Number of top pairs to visualize per query image.
        image_ext: File extension of the images.
    """
    matches = np.load(matches_file)
    scores = np.load(scores_file)

    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted(image_dir.glob(f"*{image_ext}"))

    for query_idx in range(min(num_pairs, len(image_files))):
        fig, axes = plt.subplots(1, matches.shape[1] + 1, figsize=(3 * (matches.shape[1] + 1), 3))
        if matches.shape[1] + 1 == 1:
            axes = [axes]

        query_img = load_image(image_files[query_idx])
        axes[0].imshow(query_img)
        axes[0].set_title(f"Query #{query_idx}")
        axes[0].axis('off')

        for neighbor_idx in range(matches.shape[1]):
            match_idx = int(matches[query_idx, neighbor_idx])
            score = float(scores[query_idx, neighbor_idx])
            if match_idx < 0 or match_idx >= len(image_files):
                axes[neighbor_idx + 1].text(0.5, 0.5, "N/A", ha='center', va='center')
                axes[neighbor_idx + 1].axis('off')
                continue
            match_img = load_image(image_files[match_idx])
            axes[neighbor_idx + 1].imshow(match_img)
            axes[neighbor_idx + 1].set_title(f"#{match_idx} ({score:.3f})")
            axes[neighbor_idx + 1].axis('off')

        plt.tight_layout()
        out_path = output_dir / f"query_{query_idx}.png"
        plt.savefig(out_path, dpi=100, bbox_inches='tight')
        plt.close()
        print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Visualize feature matches as image pairs.")
    parser.add_argument("--image_dir", type=str, required=True, help="Directory with source images.")
    parser.add_argument("--matches_file", type=str, required=True, help="Path to matches.npy.")
    parser.add_argument("--scores_file", type=str, required=True, help="Path to scores.npy.")
    parser.add_argument("--output_dir", type=str, default="visualizations", help="Output directory for images.")
    parser.add_argument("--num_pairs", type=int, default=5, help="Number of query images to visualize.")
    parser.add_argument("--image_ext", type=str, default=".jpg", help="Image file extension.")
    args = parser.parse_args()

    visualize_matches(
        image_dir=args.image_dir,
        matches_file=args.matches_file,
        scores_file=args.scores_file,
        output_dir=args.output_dir,
        num_pairs=args.num_pairs,
        image_ext=args.image_ext,
    )


if __name__ == '__main__':
    main()
