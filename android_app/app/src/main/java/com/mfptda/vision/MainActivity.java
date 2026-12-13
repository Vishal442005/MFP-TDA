package com.mfptda.vision;

import android.Manifest;
import android.app.AlertDialog;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.Path;
import android.net.Uri;
import android.os.Bundle;
import android.view.View;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Spinner;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.ImageCapture;
import androidx.camera.core.ImageCaptureException;
import androidx.camera.core.ImageProxy;
import androidx.camera.core.Preview;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.camera.view.PreviewView;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;

import com.google.common.util.concurrent.ListenableFuture;

import java.io.InputStream;
import java.nio.ByteBuffer;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends AppCompatActivity {

    private static final int REQ_CAMERA = 1001;

    private PreviewView previewView;
    private OverlayView overlayView;
    private FrameLayout cameraContainer;
    private LinearLayout liveInterfacesPanel;
    private LinearLayout photoActionRow;
    private ScrollView photoResultScroll;

    private TextView tvActiveModel;
    private TextView tvLiveHud;
    private TextView tvLiveLegend;
    private TextView tvLiveMeaning;
    private TextView tvHeatmapLabel;
    private TextView tvLivePrediction;
    private TextView tvLiveStats;
    private ImageView ivLiveHeatmap;
    private PersistenceDiagramView livePdView;
    private PersistenceBarView liveBarView;

    private Button btnModeLive;
    private Button btnModePhoto;

    // Tab buttons & containers
    private Button tabBtnOverview, tabBtnFields, tabBtnTda, tabBtnStress, tabBtnBench;
    private LinearLayout tabOverview, tabFields, tabTda, tabStress, tabBench;
    private LinearLayout benchGridContainer;

    // Overview views
    private TextView tvInputLabel, tvPhotoActiveLabel, tvOverviewMetrics, tvPhotoReport;
    private ImageView ivPhotoInput, ivPhotoAnnotated;

    // Fields views
    private ImageView ivPhotoInt, ivPhotoCurv, ivPhotoDir, ivPhotoCoupled;
    private TextView tvPhotoCoupledTitle;

    // TDA views
    private PersistenceDiagramView photoPdView;
    private PersistenceBarView photoBarView;
    private TextView tvTdaMeaning;

    // Stress views
    private ImageView ivStressClean, ivStressRot, ivStressNoise;
    private TextView tvStressReport;

    private volatile int selectedModelIdx = 0;
    private volatile int selectedDomainIdx = 0;
    private volatile int selectedFiltrationIdx = 0;
    private volatile int selectedStressIdx = 0;
    private volatile boolean isLiveMode = true;
    private long lastAnalysisTimeMs = 0;
    private Bitmap lastCapturedBitmap = null;

    private ImageCapture imageCapture;
    private ExecutorService cameraExecutor;
    private ActivityResultLauncher<String> galleryLauncher;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        previewView = findViewById(R.id.previewView);
        overlayView = findViewById(R.id.overlayView);
        cameraContainer = findViewById(R.id.cameraContainer);
        liveInterfacesPanel = findViewById(R.id.liveInterfacesPanel);
        photoActionRow = findViewById(R.id.photoActionRow);
        photoResultScroll = findViewById(R.id.photoResultScroll);

        tvActiveModel = findViewById(R.id.tvActiveModel);
        tvLiveHud = findViewById(R.id.tvLiveHud);
        tvLiveLegend = findViewById(R.id.tvLiveLegend);
        tvLiveMeaning = findViewById(R.id.tvLiveMeaning);
        tvHeatmapLabel = findViewById(R.id.tvHeatmapLabel);
        tvLivePrediction = findViewById(R.id.tvLivePrediction);
        tvLiveStats = findViewById(R.id.tvLiveStats);
        ivLiveHeatmap = findViewById(R.id.ivLiveHeatmap);
        livePdView = findViewById(R.id.livePdView);
        liveBarView = findViewById(R.id.liveBarView);

        btnModeLive = findViewById(R.id.btnModeLive);
        btnModePhoto = findViewById(R.id.btnModePhoto);
        Button btnCapture = findViewById(R.id.btnCapture);
        Button btnGallery = findViewById(R.id.btnGallery);
        Button btnSettings = findViewById(R.id.btnSettings);
        Button btnRetake = findViewById(R.id.btnRetake);

        tabBtnOverview = findViewById(R.id.tabBtnOverview);
        tabBtnFields = findViewById(R.id.tabBtnFields);
        tabBtnTda = findViewById(R.id.tabBtnTda);
        tabBtnStress = findViewById(R.id.tabBtnStress);
        tabBtnBench = findViewById(R.id.tabBtnBench);

        tabOverview = findViewById(R.id.tabOverview);
        tabFields = findViewById(R.id.tabFields);
        tabTda = findViewById(R.id.tabTda);
        tabStress = findViewById(R.id.tabStress);
        tabBench = findViewById(R.id.tabBench);
        benchGridContainer = findViewById(R.id.benchGridContainer);

        tvInputLabel = findViewById(R.id.tvInputLabel);
        tvPhotoActiveLabel = findViewById(R.id.tvPhotoActiveLabel);
        tvOverviewMetrics = findViewById(R.id.tvOverviewMetrics);
        tvPhotoReport = findViewById(R.id.tvPhotoReport);
        ivPhotoInput = findViewById(R.id.ivPhotoInput);
        ivPhotoAnnotated = findViewById(R.id.ivPhotoAnnotated);

        ivPhotoInt = findViewById(R.id.ivPhotoInt);
        ivPhotoCurv = findViewById(R.id.ivPhotoCurv);
        ivPhotoDir = findViewById(R.id.ivPhotoDir);
        ivPhotoCoupled = findViewById(R.id.ivPhotoCoupled);
        tvPhotoCoupledTitle = findViewById(R.id.tvPhotoCoupledTitle);

        photoPdView = findViewById(R.id.photoPdView);
        photoBarView = findViewById(R.id.photoBarView);
        tvTdaMeaning = findViewById(R.id.tvTdaMeaning);

        ivStressClean = findViewById(R.id.ivStressClean);
        ivStressRot = findViewById(R.id.ivStressRot);
        ivStressNoise = findViewById(R.id.ivStressNoise);
        tvStressReport = findViewById(R.id.tvStressReport);

        cameraExecutor = Executors.newSingleThreadExecutor();

        galleryLauncher = registerForActivityResult(
                new ActivityResultContracts.GetContent(),
                this::handleGalleryUri);

        updateHeaderBadge();
        btnSettings.setOnClickListener(v -> showSettingsDialog());
        btnModeLive.setOnClickListener(v -> switchMode(true));
        btnModePhoto.setOnClickListener(v -> switchMode(false));
        btnCapture.setOnClickListener(v -> captureAndAnalyzePhoto());
        btnGallery.setOnClickListener(v -> galleryLauncher.launch("image/*"));
        btnRetake.setOnClickListener(v -> switchMode(false));

        tabBtnOverview.setOnClickListener(v -> selectTab(0));
        tabBtnFields.setOnClickListener(v -> selectTab(1));
        tabBtnTda.setOnClickListener(v -> selectTab(2));
        tabBtnStress.setOnClickListener(v -> selectTab(3));
        tabBtnBench.setOnClickListener(v -> selectTab(4));

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                == PackageManager.PERMISSION_GRANTED) {
            startCamera();
        } else {
            ActivityCompat.requestPermissions(
                    this, new String[]{Manifest.permission.CAMERA}, REQ_CAMERA);
        }
    }

    private void selectTab(int tabIdx) {
        tabOverview.setVisibility(tabIdx == 0 ? View.VISIBLE : View.GONE);
        tabFields.setVisibility(tabIdx == 1 ? View.VISIBLE : View.GONE);
        tabTda.setVisibility(tabIdx == 2 ? View.VISIBLE : View.GONE);
        tabStress.setVisibility(tabIdx == 3 ? View.VISIBLE : View.GONE);
        tabBench.setVisibility(tabIdx == 4 ? View.VISIBLE : View.GONE);

        Button[] btns = {tabBtnOverview, tabBtnFields, tabBtnTda, tabBtnStress, tabBtnBench};
        for (int i = 0; i < btns.length; i++) {
            btns[i].setBackgroundColor(Color.parseColor(i == tabIdx ? "#1F6FEB" : "#21262D"));
            btns[i].setTextColor(Color.parseColor(i == tabIdx ? "#FFFFFF" : "#C9D1D9"));
        }
    }

    private void handleGalleryUri(Uri uri) {
        if (uri == null) return;
        cameraExecutor.execute(() -> {
            try (InputStream is = getContentResolver().openInputStream(uri)) {
                Bitmap bmp = BitmapFactory.decodeStream(is);
                if (bmp != null) {
                    lastCapturedBitmap = bmp;
                    runPhotoAnalysis(bmp);
                }
            } catch (Exception e) {
                runOnUiThread(() -> Toast.makeText(
                        this, "Failed to load gallery image", Toast.LENGTH_SHORT).show());
            }
        });
    }

    private void switchMode(boolean live) {
        isLiveMode = live;
        photoResultScroll.setVisibility(View.GONE);
        cameraContainer.setVisibility(View.VISIBLE);
        if (live) {
            btnModeLive.setBackgroundColor(Color.parseColor("#238636"));
            btnModePhoto.setBackgroundColor(Color.parseColor("#30363D"));
            liveInterfacesPanel.setVisibility(View.VISIBLE);
            overlayView.setVisibility(View.VISIBLE);
            tvLiveHud.setVisibility(View.VISIBLE);
            tvLiveLegend.setVisibility(View.VISIBLE);
            photoActionRow.setVisibility(View.GONE);
        } else {
            btnModeLive.setBackgroundColor(Color.parseColor("#30363D"));
            btnModePhoto.setBackgroundColor(Color.parseColor("#1F6FEB"));
            liveInterfacesPanel.setVisibility(View.GONE);
            overlayView.setVisibility(View.GONE);
            tvLiveHud.setVisibility(View.GONE);
            tvLiveLegend.setVisibility(View.GONE);
            photoActionRow.setVisibility(View.VISIBLE);
        }
    }

    private void updateHeaderBadge() {
        ModelCatalog.ModelSpec m = ModelCatalog.MODELS.get(selectedModelIdx);
        ModelCatalog.DomainSpec d = ModelCatalog.DOMAINS.get(selectedDomainIdx);
        String stress = ModelCatalog.STRESS_MODES[selectedStressIdx];
        tvActiveModel.setText(String.format(
                Locale.US, "%s %s • %s • %s", m.isOurs ? "★" : "•", m.name, d.name, stress));
        tvHeatmapLabel.setText(ModelCatalog.FILTRATION_MODES[selectedFiltrationIdx]);
    }

    private void showSettingsDialog() {
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        layout.setPadding(48, 28, 48, 12);

        TextView t1 = new TextView(this);
        t1.setText("1. Classification Model (Ours + Baselines):");
        t1.setPadding(0, 6, 0, 6);
        layout.addView(t1);

        Spinner spModel = new Spinner(this);
        spModel.setAdapter(new ArrayAdapter<>(
                this, android.R.layout.simple_spinner_dropdown_item,
                ModelCatalog.getModelDisplayNames()));
        spModel.setSelection(selectedModelIdx);
        layout.addView(spModel);

        TextView t2 = new TextView(this);
        t2.setText("2. Dataset Domain Preset:");
        t2.setPadding(0, 18, 0, 6);
        layout.addView(t2);

        Spinner spDomain = new Spinner(this);
        spDomain.setAdapter(new ArrayAdapter<>(
                this, android.R.layout.simple_spinner_dropdown_item,
                ModelCatalog.getDomainNames()));
        spDomain.setSelection(selectedDomainIdx);
        layout.addView(spDomain);

        TextView t3 = new TextView(this);
        t3.setText("3. Active Filtration Channel:");
        t3.setPadding(0, 18, 0, 6);
        layout.addView(t3);

        Spinner spFilt = new Spinner(this);
        spFilt.setAdapter(new ArrayAdapter<>(
                this, android.R.layout.simple_spinner_dropdown_item,
                ModelCatalog.FILTRATION_MODES));
        spFilt.setSelection(selectedFiltrationIdx);
        layout.addView(spFilt);

        TextView t4 = new TextView(this);
        t4.setText("4. Stress / Perturbation Test:");
        t4.setPadding(0, 18, 0, 6);
        layout.addView(t4);

        Spinner spStress = new Spinner(this);
        spStress.setAdapter(new ArrayAdapter<>(
                this, android.R.layout.simple_spinner_dropdown_item,
                ModelCatalog.STRESS_MODES));
        spStress.setSelection(selectedStressIdx);
        layout.addView(spStress);

        new AlertDialog.Builder(this)
                .setTitle("MFP-TDA Research Lab Settings")
                .setView(layout)
                .setPositiveButton("Apply", (dlg, which) -> {
                    selectedModelIdx = spModel.getSelectedItemPosition();
                    selectedDomainIdx = spDomain.getSelectedItemPosition();
                    selectedFiltrationIdx = spFilt.getSelectedItemPosition();
                    selectedStressIdx = spStress.getSelectedItemPosition();
                    lastAnalysisTimeMs = 0;
                    updateHeaderBadge();
                    if (photoResultScroll.getVisibility() == View.VISIBLE
                            && lastCapturedBitmap != null) {
                        cameraExecutor.execute(() -> runPhotoAnalysis(lastCapturedBitmap));
                    }
                })
                .setNegativeButton("Cancel", null)
                .show();
    }

    private void startCamera() {
        ListenableFuture<ProcessCameraProvider> future =
                ProcessCameraProvider.getInstance(this);
        future.addListener(() -> {
            try {
                ProcessCameraProvider provider = future.get();
                Preview preview = new Preview.Builder().build();
                preview.setSurfaceProvider(previewView.getSurfaceProvider());

                imageCapture = new ImageCapture.Builder()
                        .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                        .build();

                ImageAnalysis analysis = new ImageAnalysis.Builder()
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build();

                analysis.setAnalyzer(cameraExecutor, image -> {
                    try {
                        long now = System.currentTimeMillis();
                        if (!isLiveMode || (now - lastAnalysisTimeMs) < 90) {
                            return;
                        }
                        lastAnalysisTimeMs = now;
                        ModelCatalog.ModelSpec m = ModelCatalog.MODELS.get(selectedModelIdx);
                        ModelCatalog.DomainSpec d = ModelCatalog.DOMAINS.get(selectedDomainIdx);
                        TdaEngine.AnalysisResult res = TdaEngine.analyzeImageProxy(
                                image, selectedFiltrationIdx, m, d);
                        runOnUiThread(() -> renderLiveResult(res, m));
                    } catch (Throwable ignored) {
                    } finally {
                        image.close();
                    }
                });

                provider.unbindAll();
                provider.bindToLifecycle(
                        this,
                        CameraSelector.DEFAULT_BACK_CAMERA,
                        preview,
                        imageCapture,
                        analysis);
            } catch (Exception e) {
                Toast.makeText(this, "Camera init error: " + e.getMessage(), Toast.LENGTH_LONG)
                        .show();
            }
        }, ContextCompat.getMainExecutor(this));
    }

    private void renderLiveResult(TdaEngine.AnalysisResult res, ModelCatalog.ModelSpec model) {
        if (!isLiveMode) return;
        overlayView.updateGenerators(res.h0Pairs, res.h1Pairs, res.isTopologicalModel, res.altMarkers);
        ivLiveHeatmap.setImageBitmap(res.activeHeatmap);
        tvHeatmapLabel.setText(res.activeMapTitle);
        livePdView.updateDiagram(res.h0Pairs, res.h1Pairs);
        liveBarView.updateBars(res.h0Pairs, res.h1Pairs);

        if (res.isTopologicalModel) {
            tvLiveHud.setText(String.format(
                    Locale.US, "● H0: %d  ▲ H1: %d  |  %.1f ms",
                    res.beta0, res.beta1, res.elapsedMs));
            tvLiveLegend.setText("○ H0=Peaks  △ H1=Loops");
        } else {
            tvLiveHud.setText(String.format(
                    Locale.US, "■ %s  |  %.1f ms",
                    model.name, res.elapsedMs));
            tvLiveLegend.setText("□ Peak Attention");
        }
        tvLiveMeaning.setText(res.plainEnglishSummary);
        tvLivePrediction.setText(String.format(
                Locale.US, "%s (%.1f%%)", res.predictedClass, res.confidence * 100f));
        tvLiveStats.setText(String.format(
                Locale.US,
                "Model: %s (%s)\nRank: %s • Curv: %.3f\nHOG: %.3f • LBP: %.2f",
                model.name, model.paramsLabel, model.friedmanRank,
                res.meanCurvature, res.hogEnergy, res.lbpUniformity));
    }

    private void captureAndAnalyzePhoto() {
        if (imageCapture == null) return;
        Toast.makeText(this, "Capturing & running full multi-model lab...",
                Toast.LENGTH_SHORT).show();
        imageCapture.takePicture(cameraExecutor, new ImageCapture.OnImageCapturedCallback() {
            @Override
            public void onCaptureSuccess(@NonNull ImageProxy image) {
                Bitmap raw = null;
                try {
                    raw = imageProxyToBitmap(image);
                } finally {
                    image.close();
                }
                if (raw == null) return;
                lastCapturedBitmap = raw;
                runPhotoAnalysis(raw);
            }

            @Override
            public void onError(@NonNull ImageCaptureException exception) {
                runOnUiThread(() -> Toast.makeText(
                        MainActivity.this,
                        "Capture failed: " + exception.getMessage(),
                        Toast.LENGTH_SHORT).show());
            }
        });
    }

    private void runPhotoAnalysis(Bitmap raw) {
        ModelCatalog.ModelSpec m = ModelCatalog.MODELS.get(selectedModelIdx);
        ModelCatalog.DomainSpec d = ModelCatalog.DOMAINS.get(selectedDomainIdx);
        int stressIdx = selectedStressIdx;
        int filtIdx = selectedFiltrationIdx;

        Bitmap stressed = TdaEngine.applyStress(raw, stressIdx);
        TdaEngine.AnalysisResult res = TdaEngine.analyzeBitmap(stressed, filtIdx, m, d, true);
        Bitmap annotated = drawGeneratorsOnPhoto(stressed, res);

        TdaEngine.StressResult stressRes = TdaEngine.runStressTest(raw, m, d, filtIdx);
        List<TdaEngine.BenchEntry> benchList = TdaEngine.runBenchmarkAll(stressed, m, d, filtIdx);

        runOnUiThread(() -> {
            cameraContainer.setVisibility(View.GONE);
            liveInterfacesPanel.setVisibility(View.GONE);
            photoResultScroll.setVisibility(View.VISIBLE);

            // Tab 1: Overview
            tvInputLabel.setText("Input (" + ModelCatalog.STRESS_MODES[stressIdx] + ")");
            tvPhotoActiveLabel.setText(m.name);
            ivPhotoInput.setImageBitmap(stressed);
            ivPhotoAnnotated.setImageBitmap(annotated);
            tvOverviewMetrics.setText(String.format(
                    Locale.US,
                    "Latency: %.1f ms   |   %s   |   %s (%.1f%%)",
                    res.elapsedMs,
                    res.isTopologicalModel
                            ? String.format(Locale.US, "H0=%d, H1=%d", res.beta0, res.beta1)
                            : "Non-TDA",
                    res.predictedClass, res.confidence * 100f));
            tvPhotoReport.setText(String.format(
                    Locale.US,
                    "What This Means — %s (%s)\n"
                            + "%s\n\n"
                            + "• Summary: %s\n"
                            + "• Params: %s  |  Friedman Rank: %s\n"
                            + "• Domain: %s (%s)  |  Stress: %s\n"
                            + "• HOG Energy: %.3f  |  LBP Uniformity: %.2f  |  Curvature: %.3f",
                    m.name, m.category, res.modelFeatureNote, res.plainEnglishSummary,
                    m.paramsLabel, m.friedmanRank, d.name, d.source,
                    ModelCatalog.STRESS_MODES[stressIdx],
                    res.hogEnergy, res.lbpUniformity, res.meanCurvature));

            // Tab 2: Fields
            ivPhotoInt.setImageBitmap(res.intBitmap);
            ivPhotoCurv.setImageBitmap(res.curvBitmap);
            ivPhotoDir.setImageBitmap(res.dirBitmap);
            ivPhotoCoupled.setImageBitmap(res.coupledBitmap);
            tvPhotoCoupledTitle.setText(res.activeMapTitle);

            // Tab 3: TDA
            photoPdView.updateDiagram(res.h0Pairs, res.h1Pairs);
            photoBarView.updateBars(res.h0Pairs, res.h1Pairs);
            tvTdaMeaning.setText(String.format(
                    Locale.US,
                    "What This Means — Persistence Diagram & Barcodes:\n"
                            + "• Red Circles / Bars (H0=%d): Isolated bright/dark focal regions.\n"
                            + "• Cyan Triangles / Bars (H1=%d): Enclosed loops, rings, or cavities.\n"
                            + "• Total Persistence: %.3f  |  Max Lifespan: %.3f  |  Entropy: %.3f\n"
                            + "• Points far from the diagonal & longer bars represent true signal rather than noise.",
                    res.beta0, res.beta1, res.totalPersistence, res.maxPersistence, res.topoEntropy));

            // Tab 4: Stress
            ivStressClean.setImageBitmap(stressRes.cleanMap);
            ivStressRot.setImageBitmap(stressRes.rotMap);
            ivStressNoise.setImageBitmap(stressRes.noiseMap);
            tvStressReport.setText(String.format(
                    Locale.US,
                    "Active Model: %s\n"
                            + "• 90° Rotation Cosine Similarity: %.3f\n"
                            + "• Gaussian Noise (σ=12) Cosine Similarity: %.3f\n\n"
                            + "What This Means:\n"
                            + "Higher cosine similarity (closer to 1.000) means the model's feature representation stays stable when the camera rotates or experiences sensor noise.",
                    m.name, stressRes.rotCosine, stressRes.noiseCosine));

            // Tab 5: Bench (2-column visual comparison cards)
            populateBenchGrid(benchList);
        });
    }

    private void populateBenchGrid(List<TdaEngine.BenchEntry> entries) {
        benchGridContainer.removeAllViews();
        LinearLayout currentRow = null;
        for (int i = 0; i < entries.size(); i++) {
            if (i % 2 == 0) {
                currentRow = new LinearLayout(this);
                currentRow.setOrientation(LinearLayout.HORIZONTAL);
                LinearLayout.LayoutParams rlp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT,
                        LinearLayout.LayoutParams.WRAP_CONTENT);
                rlp.bottomMargin = 12;
                currentRow.setLayoutParams(rlp);
                benchGridContainer.addView(currentRow);
            }
            TdaEngine.BenchEntry entry = entries.get(i);
            LinearLayout card = new LinearLayout(this);
            card.setOrientation(LinearLayout.VERTICAL);
            card.setBackgroundColor(Color.parseColor(entry.model.isOurs ? "#162436" : "#161B22"));
            card.setPadding(10, 10, 10, 10);
            LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                    0, LinearLayout.LayoutParams.WRAP_CONTENT, 1.0f);
            if (i % 2 == 0) clp.rightMargin = 6;
            else clp.leftMargin = 6;
            card.setLayoutParams(clp);

            TextView tvTitle = new TextView(this);
            tvTitle.setText((entry.model.isOurs ? "★ " : "• ") + entry.model.name);
            tvTitle.setTextColor(Color.parseColor(entry.model.isOurs ? "#58A6FF" : "#F0F6FC"));
            tvTitle.setTextSize(11.5f);
            tvTitle.setTypeface(null, android.graphics.Typeface.BOLD);
            card.addView(tvTitle);

            ImageView iv = new ImageView(this);
            iv.setImageBitmap(entry.result.activeHeatmap);
            iv.setScaleType(ImageView.ScaleType.FIT_CENTER);
            LinearLayout.LayoutParams ilp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, 240);
            ilp.topMargin = 6;
            ilp.bottomMargin = 6;
            iv.setLayoutParams(ilp);
            card.addView(iv);

            TextView tvMeta = new TextView(this);
            tvMeta.setText(String.format(
                    Locale.US,
                    "%s (%.0f%%) • %.1f ms\n%s",
                    entry.result.predictedClass,
                    entry.result.confidence * 100f,
                    entry.result.elapsedMs,
                    entry.result.activeMapTitle));
            tvMeta.setTextColor(Color.parseColor("#8B949E"));
            tvMeta.setTextSize(10f);
            card.addView(tvMeta);

            if (currentRow != null) currentRow.addView(card);
        }
        // If odd count, add spacer
        if (entries.size() % 2 == 1 && currentRow != null) {
            View spacer = new View(this);
            LinearLayout.LayoutParams slp = new LinearLayout.LayoutParams(
                    0, LinearLayout.LayoutParams.WRAP_CONTENT, 1.0f);
            slp.leftMargin = 6;
            spacer.setLayoutParams(slp);
            currentRow.addView(spacer);
        }
    }

    private static Bitmap imageProxyToBitmap(ImageProxy image) {
        ByteBuffer buf = image.getPlanes()[0].getBuffer();
        byte[] bytes = new byte[buf.remaining()];
        buf.get(bytes);
        Bitmap bmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.length);
        if (bmp == null) return null;
        int rot = image.getImageInfo().getRotationDegrees();
        if (rot == 0) return bmp;
        Matrix m = new Matrix();
        m.postRotate(rot);
        return Bitmap.createBitmap(bmp, 0, 0, bmp.getWidth(), bmp.getHeight(), m, true);
    }

    private static Bitmap drawGeneratorsOnPhoto(Bitmap src, TdaEngine.AnalysisResult res) {
        Bitmap out = src.copy(Bitmap.Config.ARGB_8888, true);
        Canvas canvas = new Canvas(out);
        float w = out.getWidth();
        float h = out.getHeight();
        float scale = Math.max(2.5f, Math.min(w, h) / 140f);

        if (!res.isTopologicalModel) {
            Paint pAlt = new Paint(Paint.ANTI_ALIAS_FLAG);
            pAlt.setStyle(Paint.Style.STROKE);
            pAlt.setColor(Color.parseColor("#FFD60A"));
            pAlt.setStrokeWidth(scale * 1.6f);
            if (res.altMarkers != null) {
                for (float[] pt : res.altMarkers) {
                    float cx = pt[0] * w;
                    float cy = pt[1] * h;
                    canvas.drawRect(
                            cx - scale * 5f, cy - scale * 5f,
                            cx + scale * 5f, cy + scale * 5f, pAlt);
                }
            }
            return out;
        }

        Paint p0 = new Paint(Paint.ANTI_ALIAS_FLAG);
        p0.setStyle(Paint.Style.STROKE);
        p0.setColor(Color.parseColor("#FF3B30"));
        p0.setStrokeWidth(scale * 1.6f);

        Paint p1 = new Paint(Paint.ANTI_ALIAS_FLAG);
        p1.setStyle(Paint.Style.STROKE);
        p1.setColor(Color.parseColor("#00E5FF"));
        p1.setStrokeWidth(scale * 1.6f);

        for (int i = 0; i < Math.min(5, res.h0Pairs.size()); i++) {
            TdaEngine.PersistencePair p = res.h0Pairs.get(i);
            float cx = (p.birthC + 0.5f) / TdaEngine.GRID_SIZE * w;
            float cy = (p.birthR + 0.5f) / TdaEngine.GRID_SIZE * h;
            canvas.drawCircle(cx, cy, scale * 4.5f, p0);
        }
        for (int i = 0; i < Math.min(5, res.h1Pairs.size()); i++) {
            TdaEngine.PersistencePair p = res.h1Pairs.get(i);
            float cx = (p.deathC + 0.5f) / TdaEngine.GRID_SIZE * w;
            float cy = (p.deathR + 0.5f) / TdaEngine.GRID_SIZE * h;
            Path tri = new Path();
            tri.moveTo(cx, cy - scale * 5f);
            tri.lineTo(cx - scale * 4.5f, cy + scale * 4f);
            tri.lineTo(cx + scale * 4.5f, cy + scale * 4f);
            tri.close();
            canvas.drawPath(tri, p1);
        }
        return out;
    }

    @Override
    public void onRequestPermissionsResult(
            int requestCode, @NonNull String[] permissions, @NonNull int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == REQ_CAMERA
                && grantResults.length > 0
                && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            startCamera();
        } else {
            Toast.makeText(this, "Camera permission is required.", Toast.LENGTH_LONG).show();
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (cameraExecutor != null) cameraExecutor.shutdown();
    }
}
