from experiments.prepare_datasets import load_medmnist_dataset

for ds in ['eurosat', 'fashion_mnist', 'pathmnist']:
    b = load_medmnist_dataset(ds, max_samples=800)
    print(f"Loaded {ds}: images={b.images.shape}, classes={b.n_classes}")
