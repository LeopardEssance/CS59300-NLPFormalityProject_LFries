"""Download the Pavlick Formality Scores dataset into the project data folder."""

from pathlib import Path

from datasets import load_dataset

DATASET_REPOSITORY = "osyvokon/pavlick-formality-scores"
OUTPUT_PATH = Path("data/pavlick_formality")

def main():
    """Fetch the public dataset once so training can run from a local copy."""
    dataset = load_dataset(DATASET_REPOSITORY)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(OUTPUT_PATH))
    print(f"Saved {DATASET_REPOSITORY} to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()