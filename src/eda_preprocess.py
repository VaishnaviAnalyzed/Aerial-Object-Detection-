"""Step 1-2: understand the dataset (counts, imbalance, samples)."""
import random
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from common import CLS_DATA, CLASS_NAMES, REPORTS_DIR

SPLITS = ["train", "valid", "test"]


def main():
    rows = [{"split": s, "class": c, "images": len(list((CLS_DATA / s / c).glob("*.jpg")))}
            for s in SPLITS for c in CLASS_NAMES]
    df = pd.DataFrame(rows)
    table = df.pivot(index="split", columns="class", values="images").loc[SPLITS]
    print(table)
    tr = table.loc["train"]
    print(f"\nTrain imbalance ratio (max/min): {tr.max() / tr.min():.2f}  -> class weights are used in training")

    table.plot.bar(rot=0)
    plt.title("Images per split / class"); plt.tight_layout()
    plt.savefig(REPORTS_DIR / "class_distribution.png", dpi=150); plt.close()

    fig, axes = plt.subplots(2, 5, figsize=(16, 7))
    for r, c in enumerate(CLASS_NAMES):
        files = list((CLS_DATA / "train" / c).glob("*.jpg"))
        for ax, f in zip(axes[r], random.sample(files, 5)):
            im = Image.open(f)
            ax.imshow(im); ax.set_title(f"{c} {im.size}"); ax.axis("off")
    plt.tight_layout(); plt.savefig(REPORTS_DIR / "sample_images.png", dpi=120); plt.close()
    print("Saved plots to reports/. Images are resized to 224x224 and normalised inside the model.")


if __name__ == "__main__":
    main()
