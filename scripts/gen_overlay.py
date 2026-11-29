from experiments.prepare_datasets import load_medmnist_dataset
from visualization.overlays import save_topological_overlay

b = load_medmnist_dataset("breastmnist")
p = save_topological_overlay(b.images[0], "paper/figures/overlay_breastmnist.pdf")
print("Generated overlay:", p)
