package com.agenticessence.roomtwin.scanner;

import android.graphics.Bitmap;

import androidx.annotation.Nullable;

import java.util.Arrays;

/**
 * High-performance reusable-buffer renderer for all 9 Intel RealSense D435i feed modes.
 * Uses double-buffered {@link Bitmap}s and a single reused {@code int[]} pixel buffer per
 * output resolution to avoid GC churn at 30fps and prevent tearing while the UI thread draws.
 */
public class FrameRenderer {

    private static final int VOID_COLOR = 0xFF060A12;
    private static final int LIDAR_BG_COLOR = 0xFF050912;
    private static final int DIVIDER_CYAN = 0xFF00E5FF;

    private static final float MIN_DEPTH_M = 0.25f;
    private static final float MAX_DEPTH_M = 5.00f;
    private static final float DEFAULT_DEPTH_SCALE = 0.001f;

    private static final int[] JET_LUT = buildTurboJetLut();
    private static final int[] INFERNO_LUT = buildInfernoLut();

    private int mWidth = 0;
    private int mHeight = 0;
    private int[] mPixels = null;
    private final Bitmap[] mBitmaps = new Bitmap[2];
    private int mSwapIndex = 0;

    // Reusable scratch buffers for IR auto-contrast and LiDAR Sobel pass
    private final int[] mIrHistogram = new int[256];
    private final int[] mIrLut = new int[256];
    private int[] mDepthMmScratch = null;

    /**
     * Converts raw little-endian Z16 depth bytes into an unsigned-16-bit-backed {@code short[]} array.
     * Callers must mask each element with {@code & 0xFFFF} when reading depth counts.
     */
    public static short[] bytesToUnsignedShorts(@Nullable byte[] rawDepthBytes, int pixelCount) {
        return bytesToUnsignedShorts(rawDepthBytes, pixelCount, null);
    }

    /**
     * Zero-allocation overload of {@link #bytesToUnsignedShorts(byte[], int)} that writes into
     * {@code reuse} when its length matches {@code pixelCount}.
     */
    public static short[] bytesToUnsignedShorts(
            @Nullable byte[] rawDepthBytes,
            int pixelCount,
            @Nullable short[] reuse
    ) {
        if (rawDepthBytes == null || pixelCount <= 0) {
            return new short[0];
        }
        int count = Math.min(pixelCount, rawDepthBytes.length >>> 1);
        short[] out = (reuse != null && reuse.length == count) ? reuse : new short[count];
        for (int i = 0, b = 0; i < count; i++, b += 2) {
            int lo = rawDepthBytes[b] & 0xFF;
            int hi = rawDepthBytes[b + 1] & 0xFF;
            out[i] = (short) (lo | (hi << 8));
        }
        return out;
    }

    public synchronized void release() {
        mPixels = null;
        mDepthMmScratch = null;
        mWidth = 0;
        mHeight = 0;
        mBitmaps[0] = null;
        mBitmaps[1] = null;
    }

    @Nullable
    public synchronized Bitmap renderRgb(@Nullable byte[] rgb8, int w, int h) {
        if (rgb8 == null || w <= 0 || h <= 0) {
            return null;
        }
        int pixelCount = w * h;
        if (rgb8.length < pixelCount * 3) {
            return null;
        }
        Bitmap target = prepareTarget(w, h);
        int[] pixels = mPixels;
        for (int i = 0, src = 0; i < pixelCount; i++, src += 3) {
            int r = rgb8[src] & 0xFF;
            int g = rgb8[src + 1] & 0xFF;
            int b = rgb8[src + 2] & 0xFF;
            pixels[i] = 0xFF000000 | (r << 16) | (g << 8) | b;
        }
        target.setPixels(pixels, 0, w, 0, 0, w, h);
        return target;
    }

    @Nullable
    public synchronized Bitmap renderDepthJet(
            @Nullable short[] depthZ16,
            int w,
            int h,
            float depthScale
    ) {
        return renderDepthWithLut(depthZ16, w, h, depthScale, JET_LUT);
    }

    @Nullable
    public synchronized Bitmap renderDepthThermal(
            @Nullable short[] depthZ16,
            int w,
            int h,
            float depthScale
    ) {
        return renderDepthWithLut(depthZ16, w, h, depthScale, INFERNO_LUT);
    }

    @Nullable
    public synchronized Bitmap renderRgbDepthBlend(
            @Nullable byte[] rgb8,
            @Nullable short[] depthZ16,
            int w,
            int h,
            float depthScale,
            float alpha
    ) {
        if (w <= 0 || h <= 0) {
            return null;
        }
        if (rgb8 == null || rgb8.length < w * h * 3) {
            return renderDepthThermal(depthZ16, w, h, depthScale);
        }
        if (depthZ16 == null || depthZ16.length < w * h) {
            return renderRgb(rgb8, w, h);
        }

        float clampedAlpha = Float.isNaN(alpha) ? 0.45f : Math.max(0.0f, Math.min(1.0f, alpha));
        int aFixed = Math.round(clampedAlpha * 256.0f);
        int invAFixed = 256 - aFixed;
        float scale = sanitizeDepthScale(depthScale);
        float invSpan = 255.0f / (MAX_DEPTH_M - MIN_DEPTH_M);

        int pixelCount = w * h;
        Bitmap target = prepareTarget(w, h);
        int[] pixels = mPixels;

        for (int i = 0, src = 0; i < pixelCount; i++, src += 3) {
            int rr = rgb8[src] & 0xFF;
            int rg = rgb8[src + 1] & 0xFF;
            int rb = rgb8[src + 2] & 0xFF;

            int raw = depthZ16[i] & 0xFFFF;
            if (raw == 0) {
                pixels[i] = 0xFF000000 | (rr << 16) | (rg << 8) | rb;
                continue;
            }
            float meters = raw * scale;
            int idx = depthMetersToLutIndex(meters, invSpan);
            int dColor = JET_LUT[idx];
            int dr = (dColor >>> 16) & 0xFF;
            int dg = (dColor >>> 8) & 0xFF;
            int db = dColor & 0xFF;

            int outR = (rr * invAFixed + dr * aFixed) >>> 8;
            int outG = (rg * invAFixed + dg * aFixed) >>> 8;
            int outB = (rb * invAFixed + db * aFixed) >>> 8;
            pixels[i] = 0xFF000000 | (outR << 16) | (outG << 8) | outB;
        }
        target.setPixels(pixels, 0, w, 0, 0, w, h);
        return target;
    }

    @Nullable
    public synchronized Bitmap renderRgbDepthSplit(
            @Nullable byte[] rgb8,
            @Nullable short[] depthZ16,
            int w,
            int h,
            float depthScale
    ) {
        if (w <= 0 || h <= 0) {
            return null;
        }
        int pixelCount = w * h;
        boolean hasRgb = rgb8 != null && rgb8.length >= pixelCount * 3;
        boolean hasDepth = depthZ16 != null && depthZ16.length >= pixelCount;
        if (!hasRgb && !hasDepth) {
            return null;
        }

        float scale = sanitizeDepthScale(depthScale);
        float invSpan = 255.0f / (MAX_DEPTH_M - MIN_DEPTH_M);
        int outW = w * 2;

        Bitmap target = prepareTarget(outW, h);
        int[] pixels = mPixels;

        for (int y = 0; y < h; y++) {
            int srcRow = y * w;
            int dstRow = y * outW;
            // Left half: full RGB frame (0..w-1)
            if (hasRgb) {
                for (int x = 0; x < w; x++) {
                    int src = (srcRow + x) * 3;
                    int r = rgb8[src] & 0xFF;
                    int g = rgb8[src + 1] & 0xFF;
                    int b = rgb8[src + 2] & 0xFF;
                    pixels[dstRow + x] = 0xFF000000 | (r << 16) | (g << 8) | b;
                }
            } else {
                Arrays.fill(pixels, dstRow, dstRow + w, VOID_COLOR);
            }
            // Right half: full Depth Jet frame (w..2*w-1)
            if (hasDepth) {
                for (int x = 0; x < w; x++) {
                    int raw = depthZ16[srcRow + x] & 0xFFFF;
                    if (raw == 0) {
                        pixels[dstRow + w + x] = VOID_COLOR;
                    } else {
                        pixels[dstRow + w + x] = JET_LUT[depthMetersToLutIndex(raw * scale, invSpan)];
                    }
                }
            } else {
                Arrays.fill(pixels, dstRow + w, dstRow + outW, VOID_COLOR);
            }
            // Subtle crisp cyan divider line (2px wide)
            if (w > 1) {
                pixels[dstRow + w - 1] = DIVIDER_CYAN;
                pixels[dstRow + w] = DIVIDER_CYAN;
            }
        }
        target.setPixels(pixels, 0, outW, 0, 0, outW, h);
        return target;
    }

    @Nullable
    public synchronized Bitmap renderIrGray(
            @Nullable byte[] y8,
            int w,
            int h,
            boolean nightTint
    ) {
        if (y8 == null || w <= 0 || h <= 0) {
            return null;
        }
        int pixelCount = w * h;
        if (y8.length < pixelCount) {
            return null;
        }
        buildAutoContrastIrLut(y8, null, pixelCount, nightTint);

        Bitmap target = prepareTarget(w, h);
        int[] pixels = mPixels;
        int[] lut = mIrLut;
        for (int i = 0; i < pixelCount; i++) {
            pixels[i] = lut[y8[i] & 0xFF];
        }
        target.setPixels(pixels, 0, w, 0, 0, w, h);
        return target;
    }

    @Nullable
    public synchronized Bitmap renderIrStereo(
            @Nullable byte[] leftY8,
            @Nullable byte[] rightY8,
            int w,
            int h
    ) {
        if (w <= 0 || h <= 0) {
            return null;
        }
        int singleCount = w * h;
        boolean hasLeft = leftY8 != null && leftY8.length >= singleCount;
        boolean hasRight = rightY8 != null && rightY8.length >= singleCount;
        if (!hasLeft && !hasRight) {
            return null;
        }

        buildAutoContrastIrLut(hasLeft ? leftY8 : null, hasRight ? rightY8 : null, singleCount, false);

        int outW = w * 2;
        Bitmap target = prepareTarget(outW, h);
        int[] pixels = mPixels;
        int[] lut = mIrLut;

        for (int y = 0; y < h; y++) {
            int srcRow = y * w;
            int dstRow = y * outW;
            if (hasLeft) {
                for (int x = 0; x < w; x++) {
                    pixels[dstRow + x] = lut[leftY8[srcRow + x] & 0xFF];
                }
            } else {
                Arrays.fill(pixels, dstRow, dstRow + w, VOID_COLOR);
            }
            if (hasRight) {
                for (int x = 0; x < w; x++) {
                    pixels[dstRow + w + x] = lut[rightY8[srcRow + x] & 0xFF];
                }
            } else {
                Arrays.fill(pixels, dstRow + w, dstRow + outW, VOID_COLOR);
            }
            // Crisp cyan center divider between Left and Right IR cameras
            if (w > 1) {
                pixels[dstRow + w - 1] = DIVIDER_CYAN;
                pixels[dstRow + w] = DIVIDER_CYAN;
            }
        }
        target.setPixels(pixels, 0, outW, 0, 0, outW, h);
        return target;
    }

    @Nullable
    public synchronized Bitmap renderLidarEdges(
            @Nullable short[] depthZ16,
            int w,
            int h,
            float depthScale
    ) {
        if (depthZ16 == null || w <= 0 || h <= 0) {
            return null;
        }
        int pixelCount = w * h;
        if (depthZ16.length < pixelCount) {
            return null;
        }

        float scaleMm = sanitizeDepthScale(depthScale) * 1000.0f;
        if (mDepthMmScratch == null || mDepthMmScratch.length != pixelCount) {
            mDepthMmScratch = new int[pixelCount];
        }
        int[] depthMm = mDepthMmScratch;
        for (int i = 0; i < pixelCount; i++) {
            int raw = depthZ16[i] & 0xFFFF;
            if (raw == 0) {
                depthMm[i] = 0;
            } else {
                int mm = Math.round(raw * scaleMm);
                depthMm[i] = (mm >= 150 && mm <= 6000) ? mm : 0;
            }
        }

        Bitmap target = prepareTarget(w, h);
        int[] pixels = mPixels;
        Arrays.fill(pixels, LIDAR_BG_COLOR);

        for (int y = 1; y < h - 1; y++) {
            int row = y * w;
            int rowUp = row - w;
            int rowDn = row + w;

            for (int x = 1; x < w - 1; x++) {
                int idx = row + x;
                int c = depthMm[idx];
                if (c == 0) {
                    continue;
                }

                // Subtle depth-shaded dark surface fill
                int shade = Math.max(0, 255 - (c * 255) / 5500);
                int baseR = 5 + (shade >> 5);
                int baseG = 10 + (shade >> 3);
                int baseB = 20 + (shade >> 2);

                // Sobel depth discontinuity detector (missing neighbors clamped to c or silhouette boost)
                int tl = depthMm[rowUp + x - 1];
                int tc = depthMm[rowUp + x];
                int tr = depthMm[rowUp + x + 1];
                int ml = depthMm[row + x - 1];
                int mr = depthMm[row + x + 1];
                int bl = depthMm[rowDn + x - 1];
                int bc = depthMm[rowDn + x];
                int br = depthMm[rowDn + x + 1];

                int validNeighbors = 0;
                if (tl > 0) validNeighbors++; else tl = c;
                if (tc > 0) validNeighbors++; else tc = c;
                if (tr > 0) validNeighbors++; else tr = c;
                if (ml > 0) validNeighbors++; else ml = c;
                if (mr > 0) validNeighbors++; else mr = c;
                if (bl > 0) validNeighbors++; else bl = c;
                if (bc > 0) validNeighbors++; else bc = c;
                if (br > 0) validNeighbors++; else br = c;

                int gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
                int gy = -tl - 2 * tc - tr + bl + 2 * bc + br;
                int grad = (Math.abs(gx) + Math.abs(gy)) >>> 2; // approx mm jump across pixel

                // Silhouette boundary boost where object meets invalid depth shadow
                boolean isSilhouette = validNeighbors <= 5 && validNeighbors >= 2;
                int edgeThreshold = Math.max(55, c / 22);

                // Topographic 0.5m (500mm) iso-contour lines
                int rem = c % 500;
                int distToIso = Math.min(rem, 500 - rem);
                boolean isContour = distToIso <= 16;

                int outR = baseR;
                int outG = baseG;
                int outB = baseB;

                if (isContour) {
                    float isoStrength = 1.0f - (distToIso / 17.0f);
                    if (c < 1500) {
                        // Close contours: glowing amber
                        outR = Math.min(255, outR + Math.round(240 * isoStrength));
                        outG = Math.min(255, outG + Math.round(165 * isoStrength));
                        outB = Math.min(255, outB + Math.round(20 * isoStrength));
                    } else if (c < 3200) {
                        // Mid contours: electric cyan
                        outR = Math.min(255, outR + Math.round(20 * isoStrength));
                        outG = Math.min(255, outG + Math.round(215 * isoStrength));
                        outB = Math.min(255, outB + Math.round(235 * isoStrength));
                    } else {
                        // Far contours: deep cobalt
                        outR = Math.min(255, outR + Math.round(45 * isoStrength));
                        outG = Math.min(255, outG + Math.round(120 * isoStrength));
                        outB = Math.min(255, outB + Math.round(230 * isoStrength));
                    }
                }

                if (grad > edgeThreshold || isSilhouette) {
                    float edgeIntensity = isSilhouette
                            ? 0.85f
                            : Math.min(1.0f, (grad - edgeThreshold) / (edgeThreshold * 2.2f));
                    if (c < 1400) {
                        // Near edges pop crisp amber-white
                        outR = Math.min(255, outR + Math.round(255 * edgeIntensity));
                        outG = Math.min(255, outG + Math.round(210 * edgeIntensity));
                        outB = Math.min(255, outB + Math.round(115 * edgeIntensity));
                    } else {
                        // Mid/far edges pop neon cyan
                        outR = Math.min(255, outR + Math.round(70 * edgeIntensity));
                        outG = Math.min(255, outG + Math.round(240 * edgeIntensity));
                        outB = Math.min(255, outB + Math.round(255 * edgeIntensity));
                    }
                }

                pixels[idx] = 0xFF000000 | (outR << 16) | (outG << 8) | outB;
            }
        }

        target.setPixels(pixels, 0, w, 0, 0, w, h);
        return target;
    }

    // ---- Internal Helpers ----

    @Nullable
    private Bitmap renderDepthWithLut(
            @Nullable short[] depthZ16,
            int w,
            int h,
            float depthScale,
            int[] lut
    ) {
        if (depthZ16 == null || w <= 0 || h <= 0) {
            return null;
        }
        int pixelCount = w * h;
        if (depthZ16.length < pixelCount) {
            return null;
        }
        float scale = sanitizeDepthScale(depthScale);
        float invSpan = 255.0f / (MAX_DEPTH_M - MIN_DEPTH_M);

        Bitmap target = prepareTarget(w, h);
        int[] pixels = mPixels;

        for (int i = 0; i < pixelCount; i++) {
            int raw = depthZ16[i] & 0xFFFF;
            if (raw == 0) {
                pixels[i] = VOID_COLOR;
            } else {
                pixels[i] = lut[depthMetersToLutIndex(raw * scale, invSpan)];
            }
        }
        target.setPixels(pixels, 0, w, 0, 0, w, h);
        return target;
    }

    private Bitmap prepareTarget(int w, int h) {
        if (mWidth != w || mHeight != h || mPixels == null || mBitmaps[0] == null || mBitmaps[1] == null) {
            mWidth = w;
            mHeight = h;
            mPixels = new int[w * h];
            mBitmaps[0] = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
            mBitmaps[1] = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
            mSwapIndex = 0;
        } else {
            mSwapIndex ^= 1;
        }
        return mBitmaps[mSwapIndex];
    }

    private void buildAutoContrastIrLut(
            @Nullable byte[] a,
            @Nullable byte[] b,
            int pixelCount,
            boolean nightTint
    ) {
        Arrays.fill(mIrHistogram, 0);
        int totalSamples = 0;
        // Stride by 4 for fast percentile estimation (~0.1ms at 640x480)
        if (a != null) {
            for (int i = 0; i < pixelCount; i += 4) {
                mIrHistogram[a[i] & 0xFF]++;
                totalSamples++;
            }
        }
        if (b != null) {
            for (int i = 0; i < pixelCount; i += 4) {
                mIrHistogram[b[i] & 0xFF]++;
                totalSamples++;
            }
        }

        int lowTarget = Math.max(1, (int) (totalSamples * 0.02f));
        int highTarget = Math.max(lowTarget + 1, (int) (totalSamples * 0.985f));
        int acc = 0;
        int pLow = 0;
        int pHigh = 255;
        boolean foundLow = false;
        for (int i = 0; i < 256; i++) {
            acc += mIrHistogram[i];
            if (!foundLow && acc >= lowTarget) {
                pLow = i;
                foundLow = true;
            }
            if (acc >= highTarget) {
                pHigh = i;
                break;
            }
        }

        int span = Math.max(28, pHigh - pLow);
        for (int i = 0; i < 256; i++) {
            int v = ((i - pLow) * 255) / span;
            if (v < 0) v = 0;
            else if (v > 255) v = 255;

            if (nightTint) {
                // Crisp phosphor green-cyan night-vision curve with bright white-mint highlights
                int boost = (v > 195) ? ((v - 195) * 3) : 0;
                int r = Math.min(255, (v * 42) / 255 + boost);
                int g = Math.min(255, (v * 260) / 255);
                int bl = Math.min(255, (v * 150) / 255 + (boost * 2) / 3);
                mIrLut[i] = 0xFF000000 | (r << 16) | (g << 8) | bl;
            } else {
                mIrLut[i] = 0xFF000000 | (v << 16) | (v << 8) | v;
            }
        }
    }

    private static float sanitizeDepthScale(float depthScale) {
        return (Float.isNaN(depthScale) || Float.isInfinite(depthScale) || depthScale <= 0.0f)
                ? DEFAULT_DEPTH_SCALE
                : depthScale;
    }

    /**
     * Maps depth in meters to LUT index where 255 = close (0.25m) and 0 = far (5.0m).
     */
    private static int depthMetersToLutIndex(float meters, float invSpan) {
        if (meters <= MIN_DEPTH_M) {
            return 255;
        }
        if (meters >= MAX_DEPTH_M) {
            return 0;
        }
        int idx = 255 - Math.round((meters - MIN_DEPTH_M) * invSpan);
        if (idx < 0) return 0;
        if (idx > 255) return 255;
        return idx;
    }

    /**
     * Precomputes a 256-entry perceptual Turbo/Jet colormap:
     * 0 = deep blue (far) -> cyan -> emerald -> yellow -> orange -> 255 = vivid red (close).
     */
    private static int[] buildTurboJetLut() {
        int[][] stops = new int[][]{
                {0, 18, 34, 115},
                {36, 32, 95, 210},
                {80, 16, 178, 224},
                {124, 34, 218, 134},
                {168, 195, 232, 48},
                {208, 252, 146, 28},
                {240, 232, 46, 26},
                {255, 168, 12, 22}
        };
        return interpolateStops(stops);
    }

    /**
     * Precomputes a 256-entry Inferno/Thermal colormap:
     * 0 = deep indigo/black (far) -> purple -> magenta -> orange -> 255 = yellow/white (close).
     */
    private static int[] buildInfernoLut() {
        int[][] stops = new int[][]{
                {0, 6, 4, 22},
                {42, 40, 11, 84},
                {88, 101, 21, 110},
                {134, 159, 42, 99},
                {178, 212, 72, 66},
                {214, 245, 125, 21},
                {240, 250, 194, 40},
                {255, 252, 255, 196}
        };
        return interpolateStops(stops);
    }

    private static int[] interpolateStops(int[][] stops) {
        int[] lut = new int[256];
        for (int s = 0; s < stops.length - 1; s++) {
            int i0 = stops[s][0];
            int i1 = stops[s + 1][0];
            int span = Math.max(1, i1 - i0);
            for (int i = i0; i <= i1; i++) {
                float t = (float) (i - i0) / (float) span;
                int r = Math.round(stops[s][1] + (stops[s + 1][1] - stops[s][1]) * t);
                int g = Math.round(stops[s][2] + (stops[s + 1][2] - stops[s][2]) * t);
                int b = Math.round(stops[s][3] + (stops[s + 1][3] - stops[s][3]) * t);
                lut[i] = 0xFF000000 | (r << 16) | (g << 8) | b;
            }
        }
        return lut;
    }
}
