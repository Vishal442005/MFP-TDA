package com.mfptda.vision;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.DashPathEffect;
import android.graphics.Paint;
import android.graphics.Path;
import android.util.AttributeSet;
import android.view.View;

import java.util.List;

/**
 * Renders a real-time Persistence Diagram (Birth vs. Death) for H0 and H1 topological features.
 */
public class PersistenceDiagramView extends View {

    private final Paint bgPaint = new Paint();
    private final Paint diagPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint axisPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint h0Paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint h1Paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);

    private List<TdaEngine.PersistencePair> h0Pairs;
    private List<TdaEngine.PersistencePair> h1Pairs;

    public PersistenceDiagramView(Context context, AttributeSet attrs) {
        super(context, attrs);
        bgPaint.setColor(Color.parseColor("#161B22"));

        diagPaint.setColor(Color.parseColor("#8B949E"));
        diagPaint.setStrokeWidth(2.5f);
        diagPaint.setStyle(Paint.Style.STROKE);
        diagPaint.setPathEffect(new DashPathEffect(new float[]{10f, 8f}, 0f));

        axisPaint.setColor(Color.parseColor("#30363D"));
        axisPaint.setStrokeWidth(2.5f);

        h0Paint.setColor(Color.parseColor("#FF5252"));
        h0Paint.setStyle(Paint.Style.FILL);

        h1Paint.setColor(Color.parseColor("#40C4FF"));
        h1Paint.setStyle(Paint.Style.FILL);

        textPaint.setColor(Color.parseColor("#C9D1D9"));
        textPaint.setTextSize(22f);
    }

    public void updateDiagram(
            List<TdaEngine.PersistencePair> h0,
            List<TdaEngine.PersistencePair> h1) {
        this.h0Pairs = h0;
        this.h1Pairs = h1;
        postInvalidate();
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        int w = getWidth();
        int h = getHeight();
        if (w <= 0 || h <= 0) return;

        canvas.drawRect(0, 0, w, h, bgPaint);

        float pad = 28f;
        float x0 = pad;
        float y0 = h - pad;
        float x1 = w - pad;
        float y1 = pad;

        canvas.drawLine(x0, y0, x1, y0, axisPaint);
        canvas.drawLine(x0, y0, x0, y1, axisPaint);
        canvas.drawLine(x0, y0, x1, y1, diagPaint);
        canvas.drawText("PD (Birth vs Death)", x0 + 8f, y1 + 18f, textPaint);

        float plotW = Math.max(1f, x1 - x0);
        float plotH = Math.max(1f, y0 - y1);

        if (h0Pairs != null) {
            for (TdaEngine.PersistencePair p : h0Pairs) {
                float px = x0 + clamp01(p.birth) * plotW;
                float py = y0 - clamp01(p.death) * plotH;
                canvas.drawCircle(px, py, 6.5f, h0Paint);
            }
        }
        if (h1Pairs != null) {
            for (TdaEngine.PersistencePair p : h1Pairs) {
                float px = x0 + clamp01(p.birth) * plotW;
                float py = y0 - clamp01(p.death) * plotH;
                Path tri = new Path();
                tri.moveTo(px, py - 7f);
                tri.lineTo(px - 6f, py + 5f);
                tri.lineTo(px + 6f, py + 5f);
                tri.close();
                canvas.drawPath(tri, h1Paint);
            }
        }
    }

    private static float clamp01(float v) {
        return Math.max(0f, Math.min(1f, v));
    }
}
