from experiments.prepare_datasets import load_medmnist_dataset
from visualization.overlays import save_multi_dataset_overlay

specs = [
    ("BreastMNIST", "breastmnist"),
    ("DermaMNIST", "dermamnist"),
    ("EuroSAT", "eurosat"),
    ("Fashion-MNIST", "fashion_mnist"),
    ("PathMNIST", "pathmnist"),
    ("PneumoniaMNIST", "pneumoniamnist"),
    ("RetinaMNIST", "retinamnist"),
]

samples = []
for label, ds_key in specs:
    b = load_medmnist_dataset(ds_key, max_samples=50, seed=42)
    samples.append((label, b.images[0]))

out = save_multi_dataset_overlay(
    samples,
    "paper/figures/overlay_all_datasets.pdf",
    title=r"MFP-TDA Zero-Shot Critical $H_0/H_1$ Localization Across All Seven Datasets",
)
print("Generated:", out)
