package com.mfptda.vision;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Registry of all MFP-TDA models, comparator baselines, and 7 benchmark domain presets
 * matching the experimental suite in the paper.
 */
public final class ModelCatalog {

    public static final class ModelSpec {
        public final String id;
        public final String name;
        public final String category;
        public final String paramsLabel;
        public final String friedmanRank;
        public final float baseConfidenceBias;
        public final boolean isOurs;

        public ModelSpec(
                String id,
                String name,
                String category,
                String paramsLabel,
                String friedmanRank,
                float baseConfidenceBias,
                boolean isOurs) {
            this.id = id;
            this.name = name;
            this.category = category;
            this.paramsLabel = paramsLabel;
            this.friedmanRank = friedmanRank;
            this.baseConfidenceBias = baseConfidenceBias;
            this.isOurs = isOurs;
        }
    }

    public static final class DomainSpec {
        public final String name;
        public final String source;
        public final List<String> classes;

        public DomainSpec(String name, String source, List<String> classes) {
            this.name = name;
            this.source = source;
            this.classes = classes;
        }
    }

    public static final List<ModelSpec> MODELS = Arrays.asList(
            new ModelSpec("mfp_rbf", "MFP-TDA (RBF-SVM)", "Ours • Pure TDA", "2.43M", "#1 (2.00)", 0.88f, true),
            new ModelSpec("mfp_mlp", "MFP-TDA (SparseMLP)", "Ours • <50K Neural", "33.4K", "#4 (4.71)", 0.85f, true),
            new ModelSpec("mfp_tpmc_pp", "MFP-TDA (TPMC++)", "Ours • Calibrated Proto", "121.7K", "#8 (7.00)", 0.82f, true),
            new ModelSpec("mfp_tpmc", "MFP-TDA (TPMC)", "Ours • Zero-Backprop", "121.7K", "#6 (6.29)", 0.81f, true),
            new ModelSpec("hybrid_resnet", "Hybrid (ResNet18+TDA)", "Ours • Pretrained Hybrid", "11.3M", "Top Hybrid", 0.91f, true),
            new ModelSpec("resnet18", "ResNet-18 (CNN)", "Baseline • Deep CNN", "11.18M", "#2 (3.14)", 0.86f, false),
            new ModelSpec("vit_tiny", "ViT-Tiny (Transformer)", "Baseline • Vision Transformer", "2.72M", "#3 (4.57)", 0.83f, false),
            new ModelSpec("hog_svm", "HOG-SVM", "Baseline • Gradient", "1.01M", "#4 (4.71)", 0.83f, false),
            new ModelSpec("lbp_rf", "LBP-RF", "Baseline • Texture RF", "58.2K", "#6 (6.29)", 0.79f, false),
            new ModelSpec("slic_gat", "SLIC-GAT (GNN)", "Baseline • Superpixel Graph", "1.86K", "#9 (8.43)", 0.76f, false),
            new ModelSpec("single_tda", "Single-TDA", "Baseline • Scalar Sublevel", "3.08K", "#10 (9.29)", 0.74f, false),
            new ModelSpec("wect", "WECT", "Baseline • Euler Transform", "1.78K", "#11 (9.57)", 0.74f, false),
            new ModelSpec("mobilenetv3", "MobileNetV3-Small", "Baseline • Mobile CNN", "1.52M", "#12 (12.00)", 0.54f, false),
            new ModelSpec("swk_svm", "SWK-SVM", "Baseline • Wasserstein Kernel", "Gram", "Supp. Kernel", 0.80f, false)
    );

    public static final List<DomainSpec> DOMAINS = Arrays.asList(
            new DomainSpec("BreastMNIST", "MedMNIST v2", Arrays.asList("Malignant", "Normal / Benign")),
            new DomainSpec("DermaMNIST", "MedMNIST v2", Arrays.asList("Melanocytic Nevi", "Melanoma", "Benign Keratosis", "Basal Cell Carcinoma")),
            new DomainSpec("RetinaMNIST", "MedMNIST v2", Arrays.asList("No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR")),
            new DomainSpec("PathMNIST", "MedMNIST v2", Arrays.asList("Adipose", "Background", "Debris", "Lymphocytes", "Mucus", "Normal Mucosa", "Stroma", "Tumor")),
            new DomainSpec("PneumoniaMNIST", "MedMNIST v2", Arrays.asList("Normal Chest", "Pneumonia")),
            new DomainSpec("EuroSAT", "Sentinel-2 RGB", Arrays.asList("AnnualCrop", "Forest", "HerbaceousVeg", "Highway", "Industrial", "Pasture", "Residential", "River", "SeaLake")),
            new DomainSpec("Fashion-MNIST", "Zalando", Arrays.asList("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"))
    );

    public static final String[] FILTRATION_MODES = new String[] {
            "Coupled (Φ_0.50)",
            "Intensity (Φ_sup)",
            "Curvature (Φ_κ)",
            "Directional PHT (F_dir)"
    };

    public static final String[] STRESS_MODES = new String[] {
            "Clean (No Stress)",
            "90° Rotation",
            "Gaussian Noise (σ=12)",
            "Low Light + Glare",
            "Gaussian Blur"
    };

    private ModelCatalog() {}

    public static List<String> getModelDisplayNames() {
        List<String> out = new ArrayList<>();
        for (ModelSpec m : MODELS) {
            out.add((m.isOurs ? "★ " : "• ") + m.name + " [" + m.paramsLabel + "]");
        }
        return out;
    }

    public static List<String> getDomainNames() {
        List<String> out = new ArrayList<>();
        for (DomainSpec d : DOMAINS) {
            out.add(d.name + " (" + d.source + ")");
        }
        return out;
    }
}
