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

import java.nio.ByteBuffer;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends AppCompatActivity {

    private static final int REQ_CAMERA = 1001;

    private PreviewView previewView;
    private OverlayView overlayView;
    private FrameLayout cameraContainer;
    private LinearLayout liveInterfacesPanel;
    private ScrollView photoResultScroll;

    private TextView tvActiveModel;
    private TextView tvLiveHud;
    private TextView tvLiveMeaning;
    private TextView tvHeatmapLabel;
    private TextView tvLivePrediction;
    private TextView tvLiveStats;
    private ImageView ivLiveHeatmap;
    private PersistenceDiagramView livePdView;
    private PersistenceBarView liveBarView;

    private Button btnModeLive;
    private Button btnModePhoto;
    private Button btnCapture;

    private ImageView ivPhotoAnnotated;
    private ImageView ivPhotoInt;
    private ImageView ivPhotoCurv;
    private ImageView ivPhotoDir;
    private ImageView ivPhotoCoupled;
    private PersistenceDiagramView photoPdView;
    private PersistenceBarView photoBarView;
    private TextView tvPhotoReport;
    private TextView tvPhotoExplainGuide;

    private volatile int selectedModelIdx = 0;
    private volatile int selectedDomainIdx = 0;
    private volatile int selectedFiltrationIdx = 0;
    private volatile boolean isLiveMode = true;
    private long lastAnalysisTimeMs = 0;
    private Bitmap lastCapturedBitmap = null;

    private ImageCapture imageCapture;
    private ExecutorService cameraExecutor;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        previewView = findViewById(R.id.previewView);
        overlayView = findViewById(R.id.overlayView);
        cameraContainer = findViewById(R.id.cameraContainer);
        liveInterfacesPanel = findViewById(R.id.liveInterfacesPanel);
        photoResultScroll = findViewById(R.id.photoResultScroll);

        tvActiveModel = findViewById(R.id.tvActiveModel);
        tvLiveHud = findViewById(R.id.tvLiveHud);
        tvLiveMeaning = findViewById(R.id.tvLiveMeaning);
        tvHeatmapLabel = findViewById(R.id.tvHeatmapLabel);
        tvLivePrediction = findViewById(R.id.tvLivePrediction);
        tvLiveStats = findViewById(R.id.tvLiveStats);
        ivLiveHeatmap = findViewById(R.id.ivLiveHeatmap);
        livePdView = findViewById(R.id.livePdView);
        liveBarView = findViewById(R.id.liveBarView);

        btnModeLive = findViewById(R.id.btnModeLive);
        btnModePhoto = findViewById(R.id.btnModePhoto);
        btnCapture = findViewById(R.id.btnCapture);
        Button btnSettings = findViewById(R.id.btnSettings);
        Button btnRetake = findViewById(R.id.btnRetake);

        ivPhotoAnnotated = findViewById(R.id.ivPhotoAnnotated);
        ivPhotoInt = findViewById(R.id.ivPhotoInt);
        ivPhotoCurv = findViewById(R.id.ivPhotoCurv);
        ivPhotoDir = findViewById(R.id.ivPhotoDir);
        ivPhotoCoupled = findViewById(R.id.ivPhotoCoupled);
        photoPdView = findViewById(R.id.photoPdView);
        photoBarView = findViewById(R.id.photoBarView);
        tvPhotoReport = findViewById(R.id.tvPhotoReport);
        tvPhotoExplainGuide = findViewById(R.id.tvPhotoExplainGuide);

        cameraExecutor = Executors.newSingleThreadExecutor();

        updateHeaderBadge();
        btnSettings.setOnClickListener(v -> showSettingsDialog());
        btnModeLive.setOnClickListener(v -> switchMode(true));
        btnModePhoto.setOnClickListener(v -> switchMode(false));
        btnCapture.setOnClickListener(v -> captureAndAnalyzePhoto());
        btnRetake.setOnClickListener(v -> switchMode(false));

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                == PackageManager.PERMISSION_GRANTED) {
            startCamera();
        } else {
            ActivityCompat.requestPermissions(
                    this, new String[]{Manifest.permission.CAMERA}, REQ_CAMERA);
        }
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
            btnCapture.setVisibility(View.GONE);
        } else {
            btnModeLive.setBackgroundColor(Color.parseColor("#30363D"));
            btnModePhoto.setBackgroundColor(Color.parseColor("#1F6FEB"));
            liveInterfacesPanel.setVisibility(View.GONE);
            overlayView.setVisibility(View.GONE);
            tvLiveHud.setVisibility(View.GONE);
            btnCapture.setVisibility(View.VISIBLE);
        }
    }

    private void updateHeaderBadge() {
        ModelCatalog.ModelSpec m = ModelCatalog.MODELS.get(selectedModelIdx);
        ModelCatalog.DomainSpec d = ModelCatalog.DOMAINS.get(selectedDomainIdx);
        tvActiveModel.setText(String.format(
                Locale.US, "%s %s • %s", m.isOurs ? "★" : "•", m.name, d.name));
        tvHeatmapLabel.setText(ModelCatalog.FILTRATION_MODES[selectedFiltrationIdx]);
    }

    private void showSettingsDialog() {
        LinearLayout layout = new LinearLayout(this);
        layout.setOrientation(LinearLayout.VERTICAL);
        layout.setPadding(48, 32, 48, 16);

        TextView t1 = new TextView(this);
        t1.setText("Select Classification Model (Ours + Baselines):");
        t1.setPadding(0, 8, 0, 8);
        layout.addView(t1);

        Spinner spModel = new Spinner(this);
        spModel.setAdapter(new ArrayAdapter<>(
                this, android.R.layout.simple_spinner_dropdown_item,
                ModelCatalog.getModelDisplayNames()));
        spModel.setSelection(selectedModelIdx);
        layout.addView(spModel);

        TextView t2 = new TextView(this);
        t2.setText("Select Dataset Domain Preset:");
        t2.setPadding(0, 24, 0, 8);
        layout.addView(t2);

        Spinner spDomain = new Spinner(this);
        spDomain.setAdapter(new ArrayAdapter<>(
                this, android.R.layout.simple_spinner_dropdown_item,
                ModelCatalog.getDomainNames()));
        spDomain.setSelection(selectedDomainIdx);
        layout.addView(spDomain);

        TextView t3 = new TextView(this);
        t3.setText("Select Active Filtration Channel:");
        t3.setPadding(0, 24, 0, 8);
        layout.addView(t3);

        Spinner spFilt = new Spinner(this);
        spFilt.setAdapter(new ArrayAdapter<>(
                this, android.R.layout.simple_spinner_dropdown_item,
                ModelCatalog.FILTRATION_MODES));
        spFilt.setSelection(selectedFiltrationIdx);
        layout.addView(spFilt);

        new AlertDialog.Builder(this)
                .setTitle("MFP-TDA Model & Filtration Settings")
                .setView(layout)
                .setPositiveButton("Apply", (dlg, which) -> {
                    selectedModelIdx = spModel.getSelectedItemPosition();
                    selectedDomainIdx = spDomain.getSelectedItemPosition();
                    selectedFiltrationIdx = spFilt.getSelectedItemPosition();
                    lastAnalysisTimeMs = 0;
                    updateHeaderBadge();
                    // Immediately re-analyze captured photo if user is currently viewing it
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
                        // Thread-safe direct YUV luminance extraction (never calls PreviewView.getBitmap)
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
        } else {
            tvLiveHud.setText(String.format(
                    Locale.US, "■ %s  |  %.1f ms",
                    model.name, res.elapsedMs));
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
        Toast.makeText(this, "Capturing & computing 2D multi-filtration topology...",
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
        TdaEngine.AnalysisResult res = TdaEngine.analyzeBitmap(
                raw, selectedFiltrationIdx, m, d, true);
        Bitmap annotated = drawGeneratorsOnPhoto(raw, res);

        runOnUiThread(() -> {
            cameraContainer.setVisibility(View.GONE);
            liveInterfacesPanel.setVisibility(View.GONE);
            photoResultScroll.setVisibility(View.VISIBLE);

            ivPhotoAnnotated.setImageBitmap(annotated);
            ivPhotoInt.setImageBitmap(res.intBitmap);
            ivPhotoCurv.setImageBitmap(res.curvBitmap);
            ivPhotoDir.setImageBitmap(res.dirBitmap);
            ivPhotoCoupled.setImageBitmap(res.coupledBitmap);
            photoPdView.updateDiagram(res.h0Pairs, res.h1Pairs);
            photoBarView.updateBars(res.h0Pairs, res.h1Pairs);

            tvPhotoReport.setText(String.format(
                    Locale.US,
                    "Active Model: %s (%s)\n"
                            + "Params: %s  |  Friedman Rank: %s\n"
                            + "Domain Preset: %s (%s)\n"
                            + "Predicted Class: %s (Confidence: %.1f%%)\n"
                            + "Model Behavior: %s\n"
                            + "----------------------------------------\n"
                            + "Summary: %s\n"
                            + "  • H0 Focal Peaks (β0): %d  |  H1 Loops (β1): %d\n"
                            + "  • Total Persistence: %.3f  |  Max Lifespan: %.3f\n"
                            + "  • Topological Entropy: %.3f  |  Curvature: %.3f\n"
                            + "  • HOG Gradient Energy: %.3f  |  LBP Uniformity: %.2f\n"
                            + "  • On-Device Runtime: %.2f ms",
                    m.name, m.category, m.paramsLabel, m.friedmanRank,
                    d.name, d.source, res.predictedClass, res.confidence * 100f,
                    res.modelFeatureNote, res.plainEnglishSummary,
                    res.beta0, res.beta1, res.totalPersistence, res.maxPersistence,
                    res.topoEntropy, res.meanCurvature,
                    res.hogEnergy, res.lbpUniformity, res.elapsedMs));

            tvPhotoExplainGuide.setText(
                    "What Every Visual & Metric Means:\n"
                            + "• Red Circles (H0 Births): Isolated bright/dark focal regions, nodules, or objects.\n"
                            + "• Cyan Triangles (H1 Loops): Enclosed rings, boundaries, cavities, or vessel loops.\n"
                            + "• Intensity (Φ_sup): Tracks brightness/darkness; invariant to smooth warps.\n"
                            + "• Curvature (Φ_κ): Structure-tensor coherence highlighting sharp ridges & edges.\n"
                            + "• Directional (F_dir): Angled height sweep giving rotation-invariant shape info.\n"
                            + "• Coupled (Φ_0.50): Binds intensity + curvature together (dark purple = strongest).\n"
                            + "• PD & Barcodes: Points/bars further from the diagonal/longer bars = true signal (not noise).");
        });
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

        Paint p0 = new Paint(Paint.ANTI_ALIAS_FLAG);
        p0.setStyle(Paint.Style.STROKE);
        p0.setColor(Color.parseColor("#FF3B30"));
        p0.setStrokeWidth(scale * 1.6f);

        Paint p1 = new Paint(Paint.ANTI_ALIAS_FLAG);
        p1.setStyle(Paint.Style.STROKE);
        p1.setColor(Color.parseColor("#00E5FF"));
        p1.setStrokeWidth(scale * 1.6f);

        if (!res.isTopologicalModel) {
            Paint pAlt = new Paint(Paint.ANTI_ALIAS_FLAG);
            pAlt.setStyle(Paint.Style.STROKE);
            pAlt.setColor(Color.parseColor("#FFD60A"));
            pAlt.setStrokeWidth(scale * 1.6f);
            if (res.altMarkers != null) {
                for (float[] pt : res.altMarkers) {
                    float cx = pt[0] * w;
                    float cy = pt[1] * h;
                    canvas.drawRect(cx - scale * 5f, cy - scale * 5f, cx + scale * 5f, cy + scale * 5f, pAlt);
                }
            }
            return out;
        }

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
