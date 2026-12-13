package com.mfptda.vision;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Path;
import android.util.AttributeSet;
import android.view.View;

import java.util.List;

/**
 * Draws live H0 births (red circles) and H1 loops (cyan triangles) directly over the camera feed.
 */
public class OverlayView extends View {

    private final Paint h0Paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint h1Paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint altPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint labelPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private List<TdaEngine.PersistencePair> h0Pairs;
    private List<TdaEngine.PersistencePair> h1Pairs;
    private List<float[]> altMarkers;
    private boolean isTopo = true;

    public OverlayView(Context context, AttributeSet attrs) {
        super(context, attrs);
        h0Paint.setStyle(Paint.Style.STROKE);
        h0Paint.setColor(Color.parseColor("#FF3B30"));
        h0Paint.setStrokeWidth(5.0f);

        h1Paint.setStyle(Paint.Style.STROKE);
        h1Paint.setColor(Color.parseColor("#00E5FF"));
        h1Paint.setStrokeWidth(5.0f);

        altPaint.setStyle(Paint.Style.STROKE);
        altPaint.setColor(Color.parseColor("#FFD60A"));
        altPaint.setStrokeWidth(5.0f);

        labelPaint.setColor(Color.WHITE);
        labelPaint.setTextSize(26f);
    }

    public void updateGenerators(
            List<TdaEngine.PersistencePair> h0,
            List<TdaEngine.PersistencePair> h1,
            boolean isTopo,
            List<float[]> altMarkers) {
        this.h0Pairs = h0;
        this.h1Pairs = h1;
        this.isTopo = isTopo;
        this.altMarkers = altMarkers;
        postInvalidate();
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        float w = getWidth();
        float h = getHeight();
        if (w <= 0 || h <= 0) return;

        if (!isTopo) {
            if (altMarkers != null) {
                for (float[] pt : altMarkers) {
                    float cx = pt[0] * w;
                    float cy = pt[1] * h;
                    canvas.drawRect(cx - 18f, cy - 18f, cx + 18f, cy + 18f, altPaint);
                }
            }
            return;
        }

        if (h0Pairs != null) {
            int limit = Math.min(5, h0Pairs.size());
            for (int i = 0; i < limit; i++) {
                TdaEngine.PersistencePair p = h0Pairs.get(i);
                float cx = (p.birthC + 0.5f) / TdaEngine.GRID_SIZE * w;
                float cy = (p.birthR + 0.5f) / TdaEngine.GRID_SIZE * h;
                canvas.drawCircle(cx, cy, 16f, h0Paint);
            }
        }
        if (h1Pairs != null) {
            int limit = Math.min(5, h1Pairs.size());
            for (int i = 0; i < limit; i++) {
                TdaEngine.PersistencePair p = h1Pairs.get(i);
                float cx = (p.deathC + 0.5f) / TdaEngine.GRID_SIZE * w;
                float cy = (p.deathR + 0.5f) / TdaEngine.GRID_SIZE * h;
                Path tri = new Path();
                tri.moveTo(cx, cy - 18f);
                tri.lineTo(cx - 16f, cy + 14f);
                tri.lineTo(cx + 16f, cy + 14f);
                tri.close();
                canvas.drawPath(tri, h1Paint);
            }
        }
    }
}
