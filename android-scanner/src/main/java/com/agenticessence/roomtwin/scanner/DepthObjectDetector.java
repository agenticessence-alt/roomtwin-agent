package com.agenticessence.roomtwin.scanner;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import android.content.res.AssetManager;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.Rect;
import android.util.Log;

import androidx.annotation.Nullable;

import org.tensorflow.lite.DataType;
import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.Tensor;

import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

/**
 * Real-time on-device 2D ML + 3D Depth object detector (100% offline).
 *
 * <ul>
 *   <li>When {@code assets/efficientdet_lite0.tflite} is present and an RGB frame is provided,
 *       runs TFLite EfficientDet-Lite0 with NMS and fuses each detection box with median
 *       inner-region RealSense depth to compute exact distance and physical 3D width/height.</li>
 *   <li>When ML is unavailable OR in Depth-only / IR Night Vision modes ({@code rgbBitmap == null}),
 *       falls back cleanly to a fast 80x60 3D Depth Connected-Component object detector.</li>
 * </ul>
 */
public class DepthObjectDetector {

    private static final String TAG = "DepthObjectDetector";
    private static final String MODEL_ASSET = "efficientdet_lite0.tflite";
    private static final String LABELS_ASSET = "coco_labels.txt";

    private static final float ML_SCORE_THRESHOLD = 0.42f;
    private static final float ML_NMS_IOU_THRESHOLD = 0.45f;
    private static final int ML_MAX_DETECTIONS = 12;

    private static final float MIN_VALID_DEPTH_M = 0.15f;
    private static final float MAX_VALID_DEPTH_M = 10.0f;
    private static final float DEFAULT_DEPTH_SCALE = 0.001f;

    // 3D Depth Connected-Component detector constants
    private static final int GRID_W = 80;
    private static final int GRID_H = 60;
    private static final float SEG_MIN_DEPTH_M = 0.30f;
    private static final float SEG_MAX_DEPTH_M = 4.20f;
    private static final int SEG_MIN_CELLS = 18;
    private static final int SEG_MAX_DETECTIONS = 8;

    public static final class Detection {
        public final float left, top, right, bottom;
        public final String label;
        public final float confidence;
        public final float distanceMeters;
        public final float widthMeters, heightMeters;
        public final boolean fromMlModel;

        public Detection(
                float left,
                float top,
                float right,
                float bottom,
                String label,
                float confidence,
                float distanceMeters,
                float widthMeters,
                float heightMeters,
                boolean fromMlModel
        ) {
            this.left = clamp01(left);
            this.top = clamp01(top);
            this.right = clamp01(right);
            this.bottom = clamp01(bottom);
            this.label = (label != null && !label.isEmpty()) ? label : "object";
            this.confidence = confidence;
            this.distanceMeters = distanceMeters;
            this.widthMeters = widthMeters;
            this.heightMeters = heightMeters;
            this.fromMlModel = fromMlModel;
        }
    }

    private final Object mLock = new Object();
    private Interpreter mInterpreter;
    private volatile boolean mMlAvailable = false;
    private boolean mClosed = false;

    private List<String> mLabels = Collections.emptyList();
    private int mInputW = 320;
    private int mInputH = 320;
    private DataType mInputType = DataType.UINT8;

    // Output tensor indices resolved dynamically from shapes/names
    private int mOutBoxesIdx = 0;
    private int mOutClassesIdx = 1;
    private int mOutScoresIdx = 2;
    private int mOutCountIdx = 3;
    private boolean mOutputOrderAmbiguous = false;
    private int mMaxModelOutputs = 25;

    // Reusable ML inference buffers (zero per-frame GC churn)
    private Bitmap mScaledBitmap;
    private Canvas mScaledCanvas;
    private final Paint mScalePaint = new Paint(Paint.FILTER_BITMAP_FLAG);
    private final Rect mSrcRect = new Rect();
    private final Rect mDstRect = new Rect();
    private int[] mInputPixels;
    private ByteBuffer mInputBuffer;
    private float[][][] mOutBoxes;
    private float[][] mOutArrA;
    private float[][] mOutArrB;
    private float[] mOutCount;

    // Reusable 3D depth segmentation buffers
    private final float[] mGridDepth = new float[GRID_W * GRID_H];
    private final boolean[] mGridVisited = new boolean[GRID_W * GRID_H];
    private final int[] mBfsQueue = new int[GRID_W * GRID_H];
    private final float[] mCompDepths = new float[GRID_W * GRID_H];

    public DepthObjectDetector(@Nullable Context context) {
        if (context == null) {
            return;
        }
        try {
            AssetManager assets = context.getApplicationContext().getAssets();
            ByteBuffer modelBuffer = loadModelBuffer(assets, MODEL_ASSET);
            if (modelBuffer == null) {
                Log.i(TAG, "ML model asset not present; using 3D Depth object detector fallback");
                return;
            }

            List<String> loadedLabels = loadLabelsFromAsset(assets, LABELS_ASSET);
            if (loadedLabels.isEmpty()) {
                loadedLabels = tryExtractEmbeddedLabels(assets, MODEL_ASSET);
            }
            if (loadedLabels.isEmpty()) {
                loadedLabels = Arrays.asList(DEFAULT_COCO_LABELS);
            }
            mLabels = loadedLabels;

            Interpreter.Options options = new Interpreter.Options();
            options.setNumThreads(Math.min(4, Math.max(2, Runtime.getRuntime().availableProcessors() / 2)));

            Interpreter interpreter = new Interpreter(modelBuffer, options);
            if (!inspectAndAllocateTensors(interpreter)) {
                interpreter.close();
                Log.w(TAG, "Unexpected TFLite model tensor layout; falling back to 3D Depth detector");
                return;
            }

            mInterpreter = interpreter;
            mMlAvailable = true;
            Log.i(TAG, String.format(
                    Locale.US,
                    "Loaded EfficientDet-Lite0 (%dx%d %s, %d labels, outputs=%d)",
                    mInputW, mInputH, mInputType, mLabels.size(), mMaxModelOutputs
            ));
        } catch (Throwable t) {
            Log.w(TAG, "TFLite init unavailable, using 3D Depth detector fallback: " + t.getMessage());
            mMlAvailable = false;
            if (mInterpreter != null) {
                try {
                    mInterpreter.close();
                } catch (Throwable ignored) {
                }
                mInterpreter = null;
            }
        }
    }

    public boolean isMlAvailable() {
        return mMlAvailable && !mClosed;
    }

    public void close() {
        synchronized (mLock) {
            mClosed = true;
            mMlAvailable = false;
            if (mInterpreter != null) {
                try {
                    mInterpreter.close();
                } catch (Throwable ignored) {
                }
                mInterpreter = null;
            }
            mScaledBitmap = null;
            mScaledCanvas = null;
            mInputPixels = null;
            mInputBuffer = null;
        }
    }

    public List<Detection> detect(
            @Nullable Bitmap rgbBitmap,
            @Nullable short[] depthZ16,
            int depthW,
            int depthH,
            float depthScale,
            float fx,
            float fy
    ) {
        synchronized (mLock) {
            if (mClosed) {
                return Collections.emptyList();
            }
            if (mMlAvailable && mInterpreter != null && rgbBitmap != null && !rgbBitmap.isRecycled()
                    && rgbBitmap.getWidth() > 0 && rgbBitmap.getHeight() > 0) {
                try {
                    return runMlDetectionLocked(rgbBitmap, depthZ16, depthW, depthH, depthScale, fx, fy);
                } catch (Throwable t) {
                    Log.w(TAG, "ML inference error, falling back to depth detection: " + t.getMessage());
                }
            }
            return runDepthObjectDetectionLocked(depthZ16, depthW, depthH, depthScale, fx, fy);
        }
    }

    /**
     * Samples the median valid depth (in meters) around a normalized coordinate {@code (normX, normY)}
     * inside a square window of {@code +-radiusPx} pixels. Returns {@code -1f} if no valid depth exists.
     */
    public static float sampleMedianDepthMeters(
            @Nullable short[] depthZ16,
            int w,
            int h,
            float depthScale,
            float normX,
            float normY,
            int radiusPx
    ) {
        if (depthZ16 == null || w <= 0 || h <= 0 || depthZ16.length < w * h) {
            return -1.0f;
        }
        float scale = sanitizeDepthScale(depthScale);
        int cx = Math.max(0, Math.min(w - 1, Math.round(clamp01(normX) * (w - 1))));
        int cy = Math.max(0, Math.min(h - 1, Math.round(clamp01(normY) * (h - 1))));
        int r = Math.max(0, Math.min(32, radiusPx));

        int x0 = Math.max(0, cx - r);
        int x1 = Math.min(w - 1, cx + r);
        int y0 = Math.max(0, cy - r);
        int y1 = Math.min(h - 1, cy + r);

        int maxCount = (x1 - x0 + 1) * (y1 - y0 + 1);
        int step = (maxCount > 256) ? 2 : 1;
        int[] samples = new int[Math.min(maxCount, 289)];
        int count = 0;

        for (int y = y0; y <= y1 && count < samples.length; y += step) {
            int row = y * w;
            for (int x = x0; x <= x1 && count < samples.length; x += step) {
                int raw = depthZ16[row + x] & 0xFFFF;
                if (raw > 0) {
                    float m = raw * scale;
                    if (m >= MIN_VALID_DEPTH_M && m <= MAX_VALID_DEPTH_M) {
                        samples[count++] = raw;
                    }
                }
            }
        }
        if (count == 0) {
            return -1.0f;
        }
        Arrays.sort(samples, 0, count);
        int medianRaw = samples[count >>> 1];
        return medianRaw * scale;
    }

    // ---- ML Detection (EfficientDet-Lite0 + Depth Fusion) ----

    private List<Detection> runMlDetectionLocked(
            Bitmap rgbBitmap,
            @Nullable short[] depthZ16,
            int depthW,
            int depthH,
            float depthScale,
            float fx,
            float fy
    ) {
        mSrcRect.set(0, 0, rgbBitmap.getWidth(), rgbBitmap.getHeight());
        mDstRect.set(0, 0, mInputW, mInputH);
        mScaledCanvas.drawBitmap(rgbBitmap, mSrcRect, mDstRect, mScalePaint);
        mScaledBitmap.getPixels(mInputPixels, 0, mInputW, 0, 0, mInputW, mInputH);

        mInputBuffer.rewind();
        int totalPx = mInputW * mInputH;
        if (mInputType == DataType.UINT8) {
            for (int i = 0; i < totalPx; i++) {
                int px = mInputPixels[i];
                mInputBuffer.put((byte) ((px >>> 16) & 0xFF));
                mInputBuffer.put((byte) ((px >>> 8) & 0xFF));
                mInputBuffer.put((byte) (px & 0xFF));
            }
        } else {
            for (int i = 0; i < totalPx; i++) {
                int px = mInputPixels[i];
                mInputBuffer.putFloat((((px >>> 16) & 0xFF) - 127.5f) / 127.5f);
                mInputBuffer.putFloat((((px >>> 8) & 0xFF) - 127.5f) / 127.5f);
                mInputBuffer.putFloat(((px & 0xFF) - 127.5f) / 127.5f);
            }
        }
        mInputBuffer.rewind();

        Object[] inputs = new Object[]{mInputBuffer};
        Map<Integer, Object> outputs = new HashMap<>(4);
        outputs.put(mOutBoxesIdx, mOutBoxes);
        outputs.put(mOutClassesIdx, mOutArrA);
        outputs.put(mOutScoresIdx, mOutArrB);
        if (mOutCountIdx >= 0) {
            outputs.put(mOutCountIdx, mOutCount);
        }

        mInterpreter.runForMultipleInputsOutputs(inputs, outputs);

        float[] classRow = mOutArrA[0];
        float[] scoreRow = mOutArrB[0];

        // Resolve class vs score arrays dynamically when TFLite exported generic StatefulPartitionedCall names
        if (mOutputOrderAmbiguous) {
            if (looksLikeScores(classRow) && !looksLikeScores(scoreRow)) {
                int tmp = mOutClassesIdx;
                mOutClassesIdx = mOutScoresIdx;
                mOutScoresIdx = tmp;
                float[] tmpRow = classRow;
                classRow = scoreRow;
                scoreRow = tmpRow;
                mOutputOrderAmbiguous = false;
            } else if (looksLikeScores(scoreRow) && !looksLikeScores(classRow)) {
                mOutputOrderAmbiguous = false;
            }
        }

        int numDet = mMaxModelOutputs;
        if (mOutCountIdx >= 0) {
            int reported = Math.round(mOutCount[0]);
            if (reported > 0 && reported <= mMaxModelOutputs) {
                numDet = reported;
            }
        }

        List<RawCandidate> candidates = new ArrayList<>();
        for (int i = 0; i < numDet; i++) {
            float score = scoreRow[i];
            if (Float.isNaN(score) || score < ML_SCORE_THRESHOLD || score > 1.01f) {
                continue;
            }
            float[] box = mOutBoxes[0][i];
            // TFLite DetectionPostProcess format: [ymin, xmin, ymax, xmax]
            float top = clamp01(box[0]);
            float left = clamp01(box[1]);
            float bottom = clamp01(box[2]);
            float right = clamp01(box[3]);
            if ((right - left) < 0.02f || (bottom - top) < 0.02f) {
                continue;
            }

            int classIdx = Math.round(classRow[i]);
            String label = lookupLabel(classIdx);
            if ("???".equals(label)) {
                continue;
            }
            candidates.add(new RawCandidate(left, top, right, bottom, label, Math.min(1.0f, score)));
        }

        List<RawCandidate> kept = applyNms(candidates, ML_NMS_IOU_THRESHOLD, ML_MAX_DETECTIONS);
        if (kept.isEmpty()) {
            return Collections.emptyList();
        }

        boolean hasDepth = depthZ16 != null && depthW > 0 && depthH > 0 && depthZ16.length >= depthW * depthH;
        float effFx = (fx > 10.0f) ? fx : (615.0f * (depthW > 0 ? depthW : 640) / 640.0f);
        float effFy = (fy > 10.0f) ? fy : (615.0f * (depthH > 0 ? depthH : 480) / 480.0f);

        List<Detection> results = new ArrayList<>(kept.size());
        for (RawCandidate c : kept) {
            float distM = -1.0f;
            float widthM = 0.0f;
            float heightM = 0.0f;
            if (hasDepth) {
                distM = sampleInnerBoxMedianDepth(
                        depthZ16, depthW, depthH, depthScale,
                        c.left, c.top, c.right, c.bottom
                );
                if (distM > 0.0f) {
                    widthM = ((c.right - c.left) * depthW * distM) / effFx;
                    heightM = ((c.bottom - c.top) * depthH * distM) / effFy;
                }
            }
            results.add(new Detection(
                    c.left, c.top, c.right, c.bottom,
                    c.label, c.score, distM, widthM, heightM, true
            ));
        }
        return results;
    }

    // ---- 3D Depth Connected-Component Object Detector (Fallback & Depth/IR modes) ----

    private List<Detection> runDepthObjectDetectionLocked(
            @Nullable short[] depthZ16,
            int depthW,
            int depthH,
            float depthScale,
            float fx,
            float fy
    ) {
        if (depthZ16 == null || depthW <= 0 || depthH <= 0 || depthZ16.length < depthW * depthH) {
            return Collections.emptyList();
        }

        float scale = sanitizeDepthScale(depthScale);
        float effFx = (fx > 10.0f) ? fx : (615.0f * depthW / 640.0f);
        float effFy = (fy > 10.0f) ? fy : (615.0f * depthH / 480.0f);

        // 1. Downsample depth into 80x60 grid using 2x2 valid-sample average per cell to suppress noise
        for (int gy = 0; gy < GRID_H; gy++) {
            int sy0 = (gy * depthH) / GRID_H;
            int sy1 = Math.min(depthH - 1, sy0 + Math.max(1, (depthH / GRID_H) / 2));
            int rowOut = gy * GRID_W;
            for (int gx = 0; gx < GRID_W; gx++) {
                int sx0 = (gx * depthW) / GRID_W;
                int sx1 = Math.min(depthW - 1, sx0 + Math.max(1, (depthW / GRID_W) / 2));

                float sum = 0.0f;
                int valid = 0;
                int r00 = depthZ16[sy0 * depthW + sx0] & 0xFFFF;
                int r01 = depthZ16[sy0 * depthW + sx1] & 0xFFFF;
                int r10 = depthZ16[sy1 * depthW + sx0] & 0xFFFF;
                int r11 = depthZ16[sy1 * depthW + sx1] & 0xFFFF;

                if (r00 > 0) { float d = r00 * scale; if (d >= SEG_MIN_DEPTH_M && d <= SEG_MAX_DEPTH_M) { sum += d; valid++; } }
                if (r01 > 0) { float d = r01 * scale; if (d >= SEG_MIN_DEPTH_M && d <= SEG_MAX_DEPTH_M) { sum += d; valid++; } }
                if (r10 > 0) { float d = r10 * scale; if (d >= SEG_MIN_DEPTH_M && d <= SEG_MAX_DEPTH_M) { sum += d; valid++; } }
                if (r11 > 0) { float d = r11 * scale; if (d >= SEG_MIN_DEPTH_M && d <= SEG_MAX_DEPTH_M) { sum += d; valid++; } }

                mGridDepth[rowOut + gx] = (valid > 0) ? (sum / valid) : 0.0f;
                mGridVisited[rowOut + gx] = false;
            }
        }

        // 2. BFS connected components with adaptive depth-jump threshold
        List<Detection> rawComponents = new ArrayList<>();
        int totalCells = GRID_W * GRID_H;

        for (int start = 0; start < totalCells; start++) {
            if (mGridVisited[start] || mGridDepth[start] <= 0.0f) {
                continue;
            }
            int qHead = 0;
            int qTail = 0;
            mBfsQueue[qTail++] = start;
            mGridVisited[start] = true;

            int minX = GRID_W, maxX = 0, minY = GRID_H, maxY = 0;
            int compCount = 0;

            while (qHead < qTail) {
                int idx = mBfsQueue[qHead++];
                int cy = idx / GRID_W;
                int cx = idx - cy * GRID_W;
                float dCur = mGridDepth[idx];

                mCompDepths[compCount++] = dCur;
                if (cx < minX) minX = cx;
                if (cx > maxX) maxX = cx;
                if (cy < minY) minY = cy;
                if (cy > maxY) maxY = cy;

                // Adaptive depth jump threshold: 7cm near, scales gently with distance
                float jumpThresh = Math.max(0.075f, 0.055f * dCur);

                if (cx > 0) {
                    int n = idx - 1;
                    if (!mGridVisited[n] && mGridDepth[n] > 0.0f && Math.abs(mGridDepth[n] - dCur) <= jumpThresh) {
                        mGridVisited[n] = true;
                        mBfsQueue[qTail++] = n;
                    }
                }
                if (cx < GRID_W - 1) {
                    int n = idx + 1;
                    if (!mGridVisited[n] && mGridDepth[n] > 0.0f && Math.abs(mGridDepth[n] - dCur) <= jumpThresh) {
                        mGridVisited[n] = true;
                        mBfsQueue[qTail++] = n;
                    }
                }
                if (cy > 0) {
                    int n = idx - GRID_W;
                    if (!mGridVisited[n] && mGridDepth[n] > 0.0f && Math.abs(mGridDepth[n] - dCur) <= jumpThresh) {
                        mGridVisited[n] = true;
                        mBfsQueue[qTail++] = n;
                    }
                }
                if (cy < GRID_H - 1) {
                    int n = idx + GRID_W;
                    if (!mGridVisited[n] && mGridDepth[n] > 0.0f && Math.abs(mGridDepth[n] - dCur) <= jumpThresh) {
                        mGridVisited[n] = true;
                        mBfsQueue[qTail++] = n;
                    }
                }
            }

            if (compCount < SEG_MIN_CELLS) {
                continue;
            }
            // Skip whole-frame background blobs (> 75% of grid)
            if (compCount > (int) (totalCells * 0.75f)) {
                continue;
            }

            int boxWCells = (maxX - minX + 1);
            int boxHCells = (maxY - minY + 1);
            if (boxWCells < 3 || boxHCells < 3) {
                continue;
            }

            Arrays.sort(mCompDepths, 0, compCount);
            float medianDist = mCompDepths[compCount >>> 1];

            float left = (float) minX / (float) GRID_W;
            float top = (float) minY / (float) GRID_H;
            float right = (float) (maxX + 1) / (float) GRID_W;
            float bottom = (float) (maxY + 1) / (float) GRID_H;

            float widthM = ((right - left) * depthW * medianDist) / effFx;
            float heightM = ((bottom - top) * depthH * medianDist) / effFy;
            if (widthM < 0.06f && heightM < 0.06f) {
                continue;
            }

            float fillRatio = (float) compCount / (float) (boxWCells * boxHCells);
            float confidence = Math.max(0.55f, Math.min(0.95f, 0.50f + fillRatio * 0.45f));
            String label = classifyPhysicalDimensions(widthM, heightM, medianDist);

            rawComponents.add(new Detection(
                    left, top, right, bottom,
                    label, confidence, medianDist, widthM, heightM, false
            ));
        }

        if (rawComponents.isEmpty()) {
            return Collections.emptyList();
        }

        // Prioritize closest foreground objects first, suppress heavily overlapping boxes
        Collections.sort(rawComponents, new Comparator<Detection>() {
            @Override
            public int compare(Detection a, Detection b) {
                return Float.compare(a.distanceMeters, b.distanceMeters);
            }
        });

        List<Detection> filtered = new ArrayList<>(SEG_MAX_DETECTIONS);
        for (Detection cand : rawComponents) {
            boolean suppressed = false;
            for (Detection kept : filtered) {
                if (computeIoU(cand.left, cand.top, cand.right, cand.bottom,
                        kept.left, kept.top, kept.right, kept.bottom) > 0.60f) {
                    suppressed = true;
                    break;
                }
            }
            if (!suppressed) {
                filtered.add(cand);
                if (filtered.size() >= SEG_MAX_DETECTIONS) {
                    break;
                }
            }
        }
        return filtered;
    }

    private static String classifyPhysicalDimensions(float widthM, float heightM, float distM) {
        if (widthM >= 1.65f && heightM >= 1.25f) {
            return "Wall / Large";
        }
        if (heightM >= 1.10f && widthM >= 0.28f && widthM <= 1.15f) {
            return "Person / Tall Obj";
        }
        if (widthM >= 0.72f && heightM >= 0.25f && heightM <= 1.15f) {
            return "Surface / Desk";
        }
        if (distM <= 1.05f && widthM < 0.72f) {
            return "Near Object";
        }
        if (widthM >= 0.14f && heightM >= 0.14f) {
            return "Box / Item";
        }
        return "Near Object";
    }

    // ---- Tensor Inspection & Asset Loading ----

    private boolean inspectAndAllocateTensors(Interpreter interpreter) {
        if (interpreter.getInputTensorCount() < 1 || interpreter.getOutputTensorCount() < 3) {
            return false;
        }
        Tensor inTensor = interpreter.getInputTensor(0);
        int[] inShape = inTensor.shape();
        if (inShape == null || inShape.length != 4 || inShape[3] != 3) {
            return false;
        }
        mInputH = inShape[1];
        mInputW = inShape[2];
        mInputType = inTensor.dataType();
        if (mInputW <= 0 || mInputH <= 0 || (mInputType != DataType.UINT8 && mInputType != DataType.FLOAT32)) {
            return false;
        }

        int outCount = interpreter.getOutputTensorCount();
        int boxesIdx = -1;
        int countIdx = -1;
        int[] rank2Indices = new int[]{-1, -1};
        int rank2Found = 0;

        for (int i = 0; i < outCount; i++) {
            Tensor t = interpreter.getOutputTensor(i);
            int[] s = t.shape();
            if (s == null) {
                continue;
            }
            if (s.length == 3 && s[0] == 1 && s[2] == 4) {
                boxesIdx = i;
                mMaxModelOutputs = s[1];
            } else if (s.length == 1 && s[0] == 1) {
                countIdx = i;
            } else if (s.length == 2 && s[0] == 1 && rank2Found < 2) {
                rank2Indices[rank2Found++] = i;
                if (mMaxModelOutputs <= 0) {
                    mMaxModelOutputs = s[1];
                }
            }
        }

        if (boxesIdx < 0 || rank2Found < 2 || mMaxModelOutputs <= 0) {
            return false;
        }

        mOutBoxesIdx = boxesIdx;
        mOutCountIdx = countIdx;

        // Disambiguate classes vs scores via tensor names when available
        String name0 = safeLower(interpreter.getOutputTensor(rank2Indices[0]).name());
        String name1 = safeLower(interpreter.getOutputTensor(rank2Indices[1]).name());
        if (name0.contains("score") || name1.contains("class") || name1.contains("category")) {
            mOutScoresIdx = rank2Indices[0];
            mOutClassesIdx = rank2Indices[1];
            mOutputOrderAmbiguous = false;
        } else if (name1.contains("score") || name0.contains("class") || name0.contains("category")) {
            mOutClassesIdx = rank2Indices[0];
            mOutScoresIdx = rank2Indices[1];
            mOutputOrderAmbiguous = false;
        } else {
            // Standard TFLite DetectionPostProcess default order: [boxes, classes, scores, count]
            // We also verify dynamically on first inference via looksLikeScores()!
            mOutClassesIdx = rank2Indices[0];
            mOutScoresIdx = rank2Indices[1];
            mOutputOrderAmbiguous = true;
        }

        mScaledBitmap = Bitmap.createBitmap(mInputW, mInputH, Bitmap.Config.ARGB_8888);
        mScaledCanvas = new Canvas(mScaledBitmap);
        mInputPixels = new int[mInputW * mInputH];

        int bytesPerChannel = (mInputType == DataType.UINT8) ? 1 : 4;
        mInputBuffer = ByteBuffer.allocateDirect(mInputW * mInputH * 3 * bytesPerChannel);
        mInputBuffer.order(ByteOrder.nativeOrder());

        mOutBoxes = new float[1][mMaxModelOutputs][4];
        mOutArrA = new float[1][mMaxModelOutputs];
        mOutArrB = new float[1][mMaxModelOutputs];
        mOutCount = new float[1];
        return true;
    }

    @Nullable
    private static ByteBuffer loadModelBuffer(AssetManager assets, String assetName) {
        try (AssetFileDescriptor afd = assets.openFd(assetName);
             FileInputStream fis = new FileInputStream(afd.getFileDescriptor())) {
            FileChannel channel = fis.getChannel();
            return channel.map(FileChannel.MapMode.READ_ONLY, afd.getStartOffset(), afd.getDeclaredLength());
        } catch (IOException ignored) {
            // Fallback for compressed assets
        }

        try (InputStream is = assets.open(assetName)) {
            ByteArrayOutputStream baos = new ByteArrayOutputStream();
            byte[] buf = new byte[16384];
            int n;
            while ((n = is.read(buf)) != -1) {
                baos.write(buf, 0, n);
            }
            byte[] bytes = baos.toByteArray();
            ByteBuffer direct = ByteBuffer.allocateDirect(bytes.length);
            direct.order(ByteOrder.nativeOrder());
            direct.put(bytes);
            direct.rewind();
            return direct;
        } catch (IOException e) {
            return null;
        }
    }

    private static List<String> loadLabelsFromAsset(AssetManager assets, String assetName) {
        List<String> list = new ArrayList<>();
        try (InputStream is = assets.open(assetName);
             BufferedReader br = new BufferedReader(new InputStreamReader(is, StandardCharsets.UTF_8))) {
            String line;
            while ((line = br.readLine()) != null) {
                String trimmed = line.trim();
                if (!trimmed.isEmpty()) {
                    list.add(trimmed);
                }
            }
        } catch (IOException ignored) {
        }
        // Normalize 91-line SSD MobileNet labelmap (leading "???" at index 0) to 0-indexed COCO
        if (list.size() == 91 && "???".equals(list.get(0))) {
            list.remove(0);
        }
        return list;
    }

    /**
     * TFLite metadata models append a ZIP archive containing {@code labelmap.txt} to the end of
     * the FlatBuffer. If {@code coco_labels.txt} is absent, extract it automatically.
     */
    private static List<String> tryExtractEmbeddedLabels(AssetManager assets, String modelAsset) {
        List<String> list = new ArrayList<>();
        try (InputStream is = assets.open(modelAsset);
             ZipInputStream zis = new ZipInputStream(is)) {
            ZipEntry entry;
            while ((entry = zis.getNextEntry()) != null) {
                String name = safeLower(entry.getName());
                if (name.endsWith(".txt") && (name.contains("label") || name.contains("coco"))) {
                    BufferedReader br = new BufferedReader(new InputStreamReader(zis, StandardCharsets.UTF_8));
                    String line;
                    while ((line = br.readLine()) != null) {
                        String trimmed = line.trim();
                        if (!trimmed.isEmpty()) {
                            list.add(trimmed);
                        }
                    }
                    break;
                }
            }
        } catch (Exception ignored) {
        }
        if (list.size() == 91 && "???".equals(list.get(0))) {
            list.remove(0);
        }
        return list;
    }

    private String lookupLabel(int classIdx) {
        if (classIdx >= 0 && classIdx < mLabels.size()) {
            return mLabels.get(classIdx);
        }
        if (classIdx >= 0 && classIdx < DEFAULT_COCO_LABELS.length) {
            return DEFAULT_COCO_LABELS[classIdx];
        }
        return "object #" + classIdx;
    }

    // ---- Geometry, Depth Sampling & NMS Helpers ----

    private static float sampleInnerBoxMedianDepth(
            short[] depthZ16,
            int w,
            int h,
            float depthScale,
            float left,
            float top,
            float right,
            float bottom
    ) {
        float scale = sanitizeDepthScale(depthScale);
        // Sample inner 50% core region to avoid background spillover around object edges
        float padX = (right - left) * 0.25f;
        float padY = (bottom - top) * 0.25f;
        int x0 = Math.max(0, Math.min(w - 1, Math.round((left + padX) * (w - 1))));
        int x1 = Math.max(x0, Math.min(w - 1, Math.round((right - padX) * (w - 1))));
        int y0 = Math.max(0, Math.min(h - 1, Math.round((top + padY) * (h - 1))));
        int y1 = Math.max(y0, Math.min(h - 1, Math.round((bottom - padY) * (h - 1))));

        int spanX = Math.max(1, x1 - x0 + 1);
        int spanY = Math.max(1, y1 - y0 + 1);
        int stepX = Math.max(1, spanX / 12);
        int stepY = Math.max(1, spanY / 12);

        int[] samples = new int[169];
        int count = 0;
        for (int y = y0; y <= y1 && count < samples.length; y += stepY) {
            int row = y * w;
            for (int x = x0; x <= x1 && count < samples.length; x += stepX) {
                int raw = depthZ16[row + x] & 0xFFFF;
                if (raw > 0) {
                    float m = raw * scale;
                    if (m >= MIN_VALID_DEPTH_M && m <= MAX_VALID_DEPTH_M) {
                        samples[count++] = raw;
                    }
                }
            }
        }
        if (count == 0) {
            return sampleMedianDepthMeters(
                    depthZ16, w, h, depthScale,
                    (left + right) * 0.5f, (top + bottom) * 0.5f, 8
            );
        }
        Arrays.sort(samples, 0, count);
        return samples[count >>> 1] * scale;
    }

    private static boolean looksLikeScores(float[] arr) {
        int fractionalInUnit = 0;
        int aboveOne = 0;
        for (float v : arr) {
            if (Float.isNaN(v)) {
                continue;
            }
            if (v > 1.005f || v < -0.005f) {
                aboveOne++;
            } else if (v > 0.001f && v < 0.999f) {
                fractionalInUnit++;
            }
        }
        return aboveOne == 0 && fractionalInUnit > 0;
    }

    private static List<RawCandidate> applyNms(List<RawCandidate> candidates, float iouThreshold, int maxCount) {
        if (candidates.isEmpty()) {
            return Collections.emptyList();
        }
        Collections.sort(candidates, new Comparator<RawCandidate>() {
            @Override
            public int compare(RawCandidate a, RawCandidate b) {
                return Float.compare(b.score, a.score);
            }
        });
        List<RawCandidate> selected = new ArrayList<>(Math.min(maxCount, candidates.size()));
        for (RawCandidate cand : candidates) {
            boolean keep = true;
            for (RawCandidate prev : selected) {
                float iou = computeIoU(cand.left, cand.top, cand.right, cand.bottom,
                        prev.left, prev.top, prev.right, prev.bottom);
                float thresh = cand.label.equals(prev.label) ? iouThreshold : 0.72f;
                if (iou > thresh) {
                    keep = false;
                    break;
                }
            }
            if (keep) {
                selected.add(cand);
                if (selected.size() >= maxCount) {
                    break;
                }
            }
        }
        return selected;
    }

    private static float computeIoU(
            float l1, float t1, float r1, float b1,
            float l2, float t2, float r2, float b2
    ) {
        float interL = Math.max(l1, l2);
        float interT = Math.max(t1, t2);
        float interR = Math.min(r1, r2);
        float interB = Math.min(b1, b2);
        float interW = Math.max(0.0f, interR - interL);
        float interH = Math.max(0.0f, interB - interT);
        float interArea = interW * interH;
        if (interArea <= 0.0f) {
            return 0.0f;
        }
        float area1 = Math.max(0.0f, r1 - l1) * Math.max(0.0f, b1 - t1);
        float area2 = Math.max(0.0f, r2 - l2) * Math.max(0.0f, b2 - t2);
        float union = area1 + area2 - interArea;
        return (union > 0.0f) ? (interArea / union) : 0.0f;
    }

    private static float sanitizeDepthScale(float depthScale) {
        return (Float.isNaN(depthScale) || Float.isInfinite(depthScale) || depthScale <= 0.0f)
                ? DEFAULT_DEPTH_SCALE
                : depthScale;
    }

    private static float clamp01(float v) {
        if (Float.isNaN(v) || v < 0.0f) return 0.0f;
        if (v > 1.0f) return 1.0f;
        return v;
    }

    private static String safeLower(@Nullable String s) {
        return (s == null) ? "" : s.toLowerCase(Locale.US);
    }

    private static final class RawCandidate {
        final float left, top, right, bottom;
        final String label;
        final float score;

        RawCandidate(float left, float top, float right, float bottom, String label, float score) {
            this.left = left;
            this.top = top;
            this.right = right;
            this.bottom = bottom;
            this.label = label;
            this.score = score;
        }
    }

    // Standard 0-indexed 90-slot COCO labelmap matching EfficientDet-Lite0 / TF Object Detection API
    private static final String[] DEFAULT_COCO_LABELS = new String[]{
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
            "traffic light", "fire hydrant", "???", "stop sign", "parking meter", "bench", "bird",
            "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "???",
            "backpack", "umbrella", "???", "???", "handbag", "tie", "suitcase", "frisbee", "skis",
            "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
            "surfboard", "tennis racket", "bottle", "???", "wine glass", "cup", "fork", "knife",
            "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
            "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "???",
            "dining table", "???", "???", "toilet", "???", "tv", "laptop", "mouse", "remote",
            "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
            "???", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
    };
}
