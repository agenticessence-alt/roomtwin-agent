package com.agenticessence.roomtwin.scanner;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.RectF;
import android.os.SystemClock;
import android.util.AttributeSet;
import android.view.View;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;

/**
 * Transparent full-screen HUD overlay stacked directly over the live camera {@code ImageView}.
 * Computes exact {@code fitCenter} video bounds so object detection boxes, center rangefinder
 * crosshair, and tap-to-measure reticles align 1:1 with the rendered RealSense feed.
 */
public class LiveOverlayView extends View {

    private static final int COLOR_CYAN = 0xFF00E5FF;
    private static final int COLOR_CYAN_FILL = 0x1A00E5FF;
    private static final int COLOR_AMBER = 0xFFFFB300;
    private static final int COLOR_AMBER_FILL = 0x1AFFB300;
    private static final int COLOR_PILL_BG = 0xCC060D1A;
    private static final int COLOR_TEXT_LIGHT = 0xFFEAF8FF;
    private static final int COLOR_CROSSHAIR = 0xCC00E5FF;
    private static final int COLOR_TAP_GREEN = 0xFF00E676;

    private static final long TAP_DURATION_MS = 5000L;
    private static final long TAP_FADE_WINDOW_MS = 1200L;
    private static final float METERS_TO_FEET = 3.28084f;

    private final Object mStateLock = new Object();
    private int mVideoWidth = 640;
    private int mVideoHeight = 480;
    private List<DepthObjectDetector.Detection> mDetections = Collections.emptyList();
    private boolean mDetectionsEnabled = false;
    private float mCenterDistanceMeters = -1.0f;

    // Tap-to-measure state
    private boolean mHasTapMeasure = false;
    private float mTapNormX = 0.5f;
    private float mTapNormY = 0.5f;
    private float mTapDistanceMeters = -1.0f;
    private long mTapTimestampMs = 0L;

    // Reusable drawing geometry & Paints (zero allocations in onDraw)
    private final RectF mVideoRect = new RectF();
    private final RectF mBoxRect = new RectF();
    private final RectF mPillRect = new RectF();

    private final Paint mBoxFillPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint mBoxBorderPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint mCornerPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint mPillBgPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint mPillBorderPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint mLabelTextPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint mCrosshairPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint mCrosshairTextPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint mTapRingPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint mTapGlowPaint = new Paint(Paint.ANTI_ALIAS_FLAG);

    private float mDensity = 1.0f;

    private final Runnable mFadeTickRunnable = new Runnable() {
        @Override
        public void run() {
            boolean keepTicking;
            synchronized (mStateLock) {
                if (!mHasTapMeasure) {
                    keepTicking = false;
                } else {
                    long elapsed = SystemClock.uptimeMillis() - mTapTimestampMs;
                    if (elapsed >= TAP_DURATION_MS) {
                        mHasTapMeasure = false;
                        keepTicking = false;
                    } else {
                        keepTicking = true;
                    }
                }
            }
            invalidate();
            if (keepTicking) {
                postDelayed(this, 40L);
            }
        }
    };

    public LiveOverlayView(Context context) {
        super(context);
        init(context);
    }

    public LiveOverlayView(Context context, @Nullable AttributeSet attrs) {
        super(context, attrs);
        init(context);
    }

    public LiveOverlayView(Context context, @Nullable AttributeSet attrs, int defStyleAttr) {
        super(context, attrs, defStyleAttr);
        init(context);
    }

    private void init(Context context) {
        setWillNotDraw(false);
        mDensity = context.getResources().getDisplayMetrics().density;

        mBoxFillPaint.setStyle(Paint.Style.FILL);

        mBoxBorderPaint.setStyle(Paint.Style.STROKE);
        mBoxBorderPaint.setStrokeWidth(1.0f * mDensity);

        mCornerPaint.setStyle(Paint.Style.STROKE);
        mCornerPaint.setStrokeWidth(2.6f * mDensity);
        mCornerPaint.setStrokeCap(Paint.Cap.ROUND);

        mPillBgPaint.setStyle(Paint.Style.FILL);
        mPillBgPaint.setColor(COLOR_PILL_BG);

        mPillBorderPaint.setStyle(Paint.Style.STROKE);
        mPillBorderPaint.setStrokeWidth(1.0f * mDensity);

        mLabelTextPaint.setColor(COLOR_TEXT_LIGHT);
        mLabelTextPaint.setTextSize(11.5f * mDensity);
        mLabelTextPaint.setFakeBoldText(true);

        mCrosshairPaint.setStyle(Paint.Style.STROKE);
        mCrosshairPaint.setColor(COLOR_CROSSHAIR);
        mCrosshairPaint.setStrokeWidth(1.4f * mDensity);
        mCrosshairPaint.setStrokeCap(Paint.Cap.ROUND);

        mCrosshairTextPaint.setColor(COLOR_TEXT_LIGHT);
        mCrosshairTextPaint.setTextSize(11.0f * mDensity);
        mCrosshairTextPaint.setFakeBoldText(true);
        mCrosshairTextPaint.setTextAlign(Paint.Align.CENTER);

        mTapRingPaint.setStyle(Paint.Style.STROKE);
        mTapRingPaint.setStrokeWidth(2.0f * mDensity);

        mTapGlowPaint.setStyle(Paint.Style.STROKE);
        mTapGlowPaint.setStrokeWidth(5.5f * mDensity);
    }

    public void setVideoAspect(int videoWidth, int videoHeight) {
        if (videoWidth <= 0 || videoHeight <= 0) {
            return;
        }
        boolean changed;
        synchronized (mStateLock) {
            changed = (mVideoWidth != videoWidth || mVideoHeight != videoHeight);
            mVideoWidth = videoWidth;
            mVideoHeight = videoHeight;
        }
        if (changed) {
            postInvalidate();
        }
    }

    public void setDetections(@Nullable List<DepthObjectDetector.Detection> detections, boolean enabled) {
        List<DepthObjectDetector.Detection> snapshot = (detections == null || detections.isEmpty())
                ? Collections.<DepthObjectDetector.Detection>emptyList()
                : new ArrayList<>(detections);
        synchronized (mStateLock) {
            mDetections = snapshot;
            mDetectionsEnabled = enabled;
        }
        postInvalidate();
    }

    public void setCenterDistanceMeters(float meters) {
        synchronized (mStateLock) {
            mCenterDistanceMeters = meters;
        }
        postInvalidate();
    }

    public void setTapMeasure(float normX, float normY, float meters) {
        synchronized (mStateLock) {
            mHasTapMeasure = true;
            mTapNormX = clamp01(normX);
            mTapNormY = clamp01(normY);
            mTapDistanceMeters = meters;
            mTapTimestampMs = SystemClock.uptimeMillis();
        }
        removeCallbacks(mFadeTickRunnable);
        postDelayed(mFadeTickRunnable, TAP_DURATION_MS - TAP_FADE_WINDOW_MS);
        postInvalidate();
    }

    public void clearTapMeasure() {
        synchronized (mStateLock) {
            mHasTapMeasure = false;
            mTapDistanceMeters = -1.0f;
        }
        removeCallbacks(mFadeTickRunnable);
        postInvalidate();
    }

    /**
     * Converts a view-space touch coordinate {@code (touchX, touchY)} to normalized video
     * coordinates {@code [0..1, 0..1]}, or returns {@code null} if the touch fell outside
     * the center-fitted camera frame.
     */
    @Nullable
    public float[] screenToNormalizedVideo(float touchX, float touchY) {
        int vw = getWidth();
        int vh = getHeight();
        if (vw <= 0 || vh <= 0) {
            return null;
        }
        int vidW;
        int vidH;
        synchronized (mStateLock) {
            vidW = mVideoWidth;
            vidH = mVideoHeight;
        }
        RectF bounds = computeFitCenterRect(vw, vh, vidW, vidH, new RectF());
        if (bounds.width() <= 0f || bounds.height() <= 0f || !bounds.contains(touchX, touchY)) {
            return null;
        }
        float nx = (touchX - bounds.left) / bounds.width();
        float ny = (touchY - bounds.top) / bounds.height();
        return new float[]{clamp01(nx), clamp01(ny)};
    }

    @Override
    protected void onDetachedFromWindow() {
        super.onDetachedFromWindow();
        removeCallbacks(mFadeTickRunnable);
    }

    @Override
    protected void onDraw(@NonNull Canvas canvas) {
        super.onDraw(canvas);
        int vw = getWidth();
        int vh = getHeight();
        if (vw <= 0 || vh <= 0) {
            return;
        }

        final int vidW;
        final int vidH;
        final List<DepthObjectDetector.Detection> detections;
        final boolean detectionsEnabled;
        final float centerDist;
        final boolean hasTap;
        final float tapNx;
        final float tapNy;
        final float tapDist;
        final long tapTs;

        synchronized (mStateLock) {
            vidW = mVideoWidth;
            vidH = mVideoHeight;
            detections = mDetections;
            detectionsEnabled = mDetectionsEnabled;
            centerDist = mCenterDistanceMeters;
            hasTap = mHasTapMeasure;
            tapNx = mTapNormX;
            tapNy = mTapNormY;
            tapDist = mTapDistanceMeters;
            tapTs = mTapTimestampMs;
        }

        computeFitCenterRect(vw, vh, vidW, vidH, mVideoRect);

        if (detectionsEnabled && !detections.isEmpty()) {
            drawDetections(canvas, detections);
        }

        if (centerDist > 0.05f && !Float.isNaN(centerDist)) {
            drawCenterRangefinder(canvas, centerDist);
        }

        if (hasTap) {
            long elapsed = SystemClock.uptimeMillis() - tapTs;
            if (elapsed < TAP_DURATION_MS) {
                float alpha = 1.0f;
                long fadeStart = TAP_DURATION_MS - TAP_FADE_WINDOW_MS;
                if (elapsed > fadeStart) {
                    alpha = Math.max(0.0f, 1.0f - (float) (elapsed - fadeStart) / (float) TAP_FADE_WINDOW_MS);
                }
                drawTapMeasureReticle(canvas, tapNx, tapNy, tapDist, alpha);
            }
        }
    }

    private void drawDetections(Canvas canvas, List<DepthObjectDetector.Detection> detections) {
        float vLeft = mVideoRect.left;
        float vTop = mVideoRect.top;
        float vW = mVideoRect.width();
        float vH = mVideoRect.height();

        float pillPadH = 7.0f * mDensity;
        float pillPadV = 4.0f * mDensity;
        float pillRadius = 5.0f * mDensity;
        Paint.FontMetrics fm = mLabelTextPaint.getFontMetrics();
        float textHeight = fm.descent - fm.ascent;

        for (int i = 0; i < detections.size(); i++) {
            DepthObjectDetector.Detection d = detections.get(i);
            float l = vLeft + d.left * vW;
            float t = vTop + d.top * vH;
            float r = vLeft + d.right * vW;
            float b = vTop + d.bottom * vH;
            if (r - l < 4f || b - t < 4f) {
                continue;
            }

            int accent = d.fromMlModel ? COLOR_CYAN : COLOR_AMBER;
            int fill = d.fromMlModel ? COLOR_CYAN_FILL : COLOR_AMBER_FILL;

            mBoxRect.set(l, t, r, b);
            mBoxFillPaint.setColor(fill);
            canvas.drawRect(mBoxRect, mBoxFillPaint);

            mBoxBorderPaint.setColor((accent & 0x00FFFFFF) | 0x55000000);
            canvas.drawRect(mBoxRect, mBoxBorderPaint);

            // Sci-fi corner brackets
            float cornerLen = Math.min(18.0f * mDensity, Math.min(r - l, b - t) * 0.28f);
            mCornerPaint.setColor(accent);
            // Top-left
            canvas.drawLine(l, t, l + cornerLen, t, mCornerPaint);
            canvas.drawLine(l, t, l, t + cornerLen, mCornerPaint);
            // Top-right
            canvas.drawLine(r - cornerLen, t, r, t, mCornerPaint);
            canvas.drawLine(r, t, r, t + cornerLen, mCornerPaint);
            // Bottom-left
            canvas.drawLine(l, b - cornerLen, l, b, mCornerPaint);
            canvas.drawLine(l, b, l + cornerLen, b, mCornerPaint);
            // Bottom-right
            canvas.drawLine(r - cornerLen, b, r, b, mCornerPaint);
            canvas.drawLine(r, b - cornerLen, r, b, mCornerPaint);

            // Crisp dark pill tag
            String tag = formatDetectionTag(d);
            float textW = mLabelTextPaint.measureText(tag);
            float pillW = textW + pillPadH * 2f;
            float pillH = textHeight + pillPadV * 2f;

            float pillLeft = Math.max(4f * mDensity, Math.min(getWidth() - pillW - 4f * mDensity, l));
            float pillTop = t - pillH - 4f * mDensity;
            if (pillTop < 4f * mDensity) {
                pillTop = t + 4f * mDensity;
            }
            mPillRect.set(pillLeft, pillTop, pillLeft + pillW, pillTop + pillH);
            mPillBgPaint.setAlpha(212);
            canvas.drawRoundRect(mPillRect, pillRadius, pillRadius, mPillBgPaint);
            mPillBorderPaint.setColor((accent & 0x00FFFFFF) | 0xAA000000);
            canvas.drawRoundRect(mPillRect, pillRadius, pillRadius, mPillBorderPaint);

            float textY = pillTop + pillPadV - fm.ascent;
            canvas.drawText(tag, pillLeft + pillPadH, textY, mLabelTextPaint);
        }
    }

    private void drawCenterRangefinder(Canvas canvas, float meters) {
        float cx = mVideoRect.centerX();
        float cy = mVideoRect.centerY();
        float gap = 5.0f * mDensity;
        float arm = 12.0f * mDensity;

        // Subtle center reticle ticks
        canvas.drawLine(cx - gap - arm, cy, cx - gap, cy, mCrosshairPaint);
        canvas.drawLine(cx + gap, cy, cx + gap + arm, cy, mCrosshairPaint);
        canvas.drawLine(cx, cy - gap - arm, cx, cy - gap, mCrosshairPaint);
        canvas.drawLine(cx, cy + gap, cx, cy + gap + arm, mCrosshairPaint);
        canvas.drawCircle(cx, cy, 1.8f * mDensity, mCrosshairPaint);

        // Live distance readout pill beneath crosshair
        float feet = meters * METERS_TO_FEET;
        String readout = String.format(Locale.US, "%.2fm · %.1fft", meters, feet);
        float textW = mCrosshairTextPaint.measureText(readout);
        Paint.FontMetrics fm = mCrosshairTextPaint.getFontMetrics();
        float textH = fm.descent - fm.ascent;
        float padH = 8.0f * mDensity;
        float padV = 3.5f * mDensity;
        float pillW = textW + padH * 2f;
        float pillH = textH + padV * 2f;
        float pillTop = cy + gap + arm + 6.0f * mDensity;

        mPillRect.set(cx - pillW * 0.5f, pillTop, cx + pillW * 0.5f, pillTop + pillH);
        mPillBgPaint.setAlpha(185);
        canvas.drawRoundRect(mPillRect, pillH * 0.5f, pillH * 0.5f, mPillBgPaint);
        mPillBorderPaint.setColor(0x6600E5FF);
        canvas.drawRoundRect(mPillRect, pillH * 0.5f, pillH * 0.5f, mPillBorderPaint);

        mCrosshairTextPaint.setAlpha(240);
        canvas.drawText(readout, cx, pillTop + padV - fm.ascent, mCrosshairTextPaint);
    }

    private void drawTapMeasureReticle(Canvas canvas, float normX, float normY, float meters, float alpha) {
        float px = mVideoRect.left + normX * mVideoRect.width();
        float py = mVideoRect.top + normY * mVideoRect.height();
        int a255 = Math.max(0, Math.min(255, Math.round(alpha * 255.0f)));
        boolean valid = meters > 0.05f && !Float.isNaN(meters);
        int baseColor = valid ? COLOR_TAP_GREEN : COLOR_AMBER;

        // Outer soft glow ring + sharp inner reticle
        mTapGlowPaint.setColor((baseColor & 0x00FFFFFF) | ((a255 / 4) << 24));
        canvas.drawCircle(px, py, 16.0f * mDensity, mTapGlowPaint);

        mTapRingPaint.setColor((baseColor & 0x00FFFFFF) | (a255 << 24));
        canvas.drawCircle(px, py, 14.0f * mDensity, mTapRingPaint);
        canvas.drawCircle(px, py, 3.0f * mDensity, mTapRingPaint);

        float tickIn = 10.0f * mDensity;
        float tickOut = 20.0f * mDensity;
        canvas.drawLine(px - tickOut, py, px - tickIn, py, mTapRingPaint);
        canvas.drawLine(px + tickIn, py, px + tickOut, py, mTapRingPaint);
        canvas.drawLine(px, py - tickOut, px, py - tickIn, mTapRingPaint);
        canvas.drawLine(px, py + tickIn, px, py + tickOut, mTapRingPaint);

        String text = valid
                ? String.format(Locale.US, "%.2fm / %.1fft", meters, meters * METERS_TO_FEET)
                : "NO DEPTH";

        float textW = mCrosshairTextPaint.measureText(text);
        Paint.FontMetrics fm = mCrosshairTextPaint.getFontMetrics();
        float textH = fm.descent - fm.ascent;
        float padH = 9.0f * mDensity;
        float padV = 4.0f * mDensity;
        float pillW = textW + padH * 2f;
        float pillH = textH + padV * 2f;

        float pillCx = Math.max(pillW * 0.5f + 6f * mDensity,
                Math.min(getWidth() - pillW * 0.5f - 6f * mDensity, px));
        float pillTop = py - tickOut - pillH - 6.0f * mDensity;
        if (pillTop < 6.0f * mDensity) {
            pillTop = py + tickOut + 6.0f * mDensity;
        }

        mPillRect.set(pillCx - pillW * 0.5f, pillTop, pillCx + pillW * 0.5f, pillTop + pillH);
        mPillBgPaint.setAlpha((int) (220 * alpha));
        canvas.drawRoundRect(mPillRect, pillH * 0.5f, pillH * 0.5f, mPillBgPaint);
        mPillBorderPaint.setColor((baseColor & 0x00FFFFFF) | (a255 << 24));
        canvas.drawRoundRect(mPillRect, pillH * 0.5f, pillH * 0.5f, mPillBorderPaint);

        mCrosshairTextPaint.setAlpha(a255);
        canvas.drawText(text, pillCx, pillTop + padV - fm.ascent, mCrosshairTextPaint);
    }

    private static String formatDetectionTag(DepthObjectDetector.Detection d) {
        StringBuilder sb = new StringBuilder(40);
        sb.append(d.label);
        if (d.fromMlModel) {
            sb.append(' ').append(Math.round(d.confidence * 100.0f)).append('%');
        }
        if (d.distanceMeters > 0.05f && !Float.isNaN(d.distanceMeters)) {
            sb.append(String.format(Locale.US, " · %.2fm", d.distanceMeters));
            if (d.widthMeters > 0.02f && d.heightMeters > 0.02f) {
                if (d.widthMeters < 1.0f && d.heightMeters < 1.0f) {
                    sb.append(String.format(
                            Locale.US,
                            " (%d×%dcm)",
                            Math.round(d.widthMeters * 100.0f),
                            Math.round(d.heightMeters * 100.0f)
                    ));
                } else {
                    sb.append(String.format(
                            Locale.US,
                            " (%.1f×%.1fm)",
                            d.widthMeters,
                            d.heightMeters
                    ));
                }
            }
        }
        return sb.toString();
    }

    private static RectF computeFitCenterRect(int viewW, int viewH, int vidW, int vidH, RectF out) {
        if (viewW <= 0 || viewH <= 0 || vidW <= 0 || vidH <= 0) {
            out.set(0f, 0f, viewW, viewH);
            return out;
        }
        float viewAspect = (float) viewW / (float) viewH;
        float videoAspect = (float) vidW / (float) vidH;
        float drawW;
        float drawH;
        float offsetX;
        float offsetY;
        if (videoAspect > viewAspect) {
            drawW = viewW;
            drawH = viewW / videoAspect;
            offsetX = 0f;
            offsetY = (viewH - drawH) * 0.5f;
        } else {
            drawH = viewH;
            drawW = viewH * videoAspect;
            offsetX = (viewW - drawW) * 0.5f;
            offsetY = 0f;
        }
        out.set(offsetX, offsetY, offsetX + drawW, offsetY + drawH);
        return out;
    }

    private static float clamp01(float v) {
        if (Float.isNaN(v) || v < 0.0f) return 0.0f;
        if (v > 1.0f) return 1.0f;
        return v;
    }
}
