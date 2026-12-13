package com.mfptda.vision;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.util.AttributeSet;
import android.view.View;

import java.util.List;

/**
 * Renders top H0 and H1 persistence barcode lifespans (birth -> death) for intuitive understanding.
 */
public class PersistenceBarView extends View {

    private final Paint bgPaint = new Paint();
    private final Paint h0Paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint h1Paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private List<TdaEngine.PersistencePair> h0Pairs;
    private List<TdaEngine.PersistencePair> h1Pairs;

    public PersistenceBarView(Context context, AttributeSet attrs) {
        super(context, attrs);
        bgPaint.setColor(Color.parseColor("#161B22"));
        h0Paint.setColor(Color.parseColor("#FF5252"));
        h0Paint.setStrokeWidth(7f);
        h1Paint.setColor(Color.parseColor("#40C4FF"));
        h1Paint.setStrokeWidth(7f);
        textPaint.setColor(Color.parseColor("#C9D1D9"));
        textPaint.setTextSize(22f);
    }

    public void updateBars(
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
        canvas.drawText("Top Lifespan Barcodes (H0 red, H1 cyan)", 14f, 24f, textPaint);

        float padX = 16f;
        float plotW = Math.max(1f, w - 2 * padX);
        float y = 42f;
        float step = Math.max(10f, (h - 50f) / 8f);

        if (h0Pairs != null) {
            for (int i = 0; i < Math.min(4, h0Pairs.size()); i++) {
                TdaEngine.PersistencePair p = h0Pairs.get(i);
                float x1 = padX + Math.max(0f, Math.min(1f, p.birth)) * plotW;
                float x2 = padX + Math.max(0f, Math.min(1f, p.death)) * plotW;
                canvas.drawLine(x1, y, Math.max(x1 + 4f, x2), y, h0Paint);
                y += step;
            }
        }
        if (h1Pairs != null) {
            for (int i = 0; i < Math.min(4, h1Pairs.size()); i++) {
                TdaEngine.PersistencePair p = h1Pairs.get(i);
                float x1 = padX + Math.max(0f, Math.min(1f, p.birth)) * plotW;
                float x2 = padX + Math.max(0f, Math.min(1f, p.death)) * plotW;
                canvas.drawLine(x1, y, Math.max(x1 + 4f, x2), y, h1Paint);
                y += step;
            }
        }
    }
}
