package com.agenticessence.roomtwin.scanner;

import android.Manifest;
import android.content.ActivityNotFoundException;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.util.Log;
import android.view.Display;
import android.view.KeyEvent;
import android.view.Surface;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.view.inputmethod.EditorInfo;
import android.view.inputmethod.InputMethodManager;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.appcompat.widget.AppCompatButton;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;
import androidx.core.graphics.Insets;
import androidx.core.view.OnApplyWindowInsetsListener;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;

import com.intel.realsense.librealsense.Align;
import com.intel.realsense.librealsense.Colorizer;
import com.intel.realsense.librealsense.Config;
import com.intel.realsense.librealsense.DepthFrame;
import com.intel.realsense.librealsense.DepthSensor;
import com.intel.realsense.librealsense.Device;
import com.intel.realsense.librealsense.DeviceList;
import com.intel.realsense.librealsense.DeviceListener;
import com.intel.realsense.librealsense.Extension;
import com.intel.realsense.librealsense.Frame;
import com.intel.realsense.librealsense.FrameSet;
import com.intel.realsense.librealsense.GLRsSurfaceView;
import com.intel.realsense.librealsense.Intrinsic;
import com.intel.realsense.librealsense.Pipeline;
import com.intel.realsense.librealsense.PipelineProfile;
import com.intel.realsense.librealsense.RsContext;
import com.intel.realsense.librealsense.StreamFormat;
import com.intel.realsense.librealsense.StreamType;
import com.intel.realsense.librealsense.VideoFrame;
import com.intel.realsense.librealsense.VideoStreamProfile;

import java.lang.reflect.Field;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.atomic.AtomicBoolean;

public class MainActivity extends AppCompatActivity implements SensorEventListener {

    private static final String TAG = "RoomTwinScanner";
    private static final int PERMISSIONS_REQUEST_CAMERA = 1001;
    private static final String PREFS_NAME = "roomtwin_scanner_prefs";
    private static final String KEY_BACKEND_URL = "backend_url";

    private static final int STREAM_WIDTH = 640;
    private static final int STREAM_HEIGHT = 480;
    private static final int STREAM_FPS = 15;
    private static final int DOWNSAMPLE_FACTOR = 4;
    private static final long AUTO_CAPTURE_INTERVAL_MS = 800L;

    private static final float FALLBACK_FX = 615.0f;
    private static final float FALLBACK_FY = 615.0f;
    private static final float FALLBACK_CX = 320.0f;
    private static final float FALLBACK_CY = 240.0f;
    private static final float FALLBACK_DEPTH_SCALE = 0.001f;
    private static final float[] DEFAULT_POSE_XYZ = new float[]{0.0f, 1.15f, 0.0f};

    // UI views
    private volatile GLRsSurfaceView mGLSurfaceView;
    private TextView mBadgeCameraStatus;
    private EditText mEditBackendUrl;
    private TextView mTxtKeyframeCount;
    private TextView mTxtStatus;
    private TextView mTxtImuTelemetry;
    private LinearLayout mDisconnectedOverlay;
    private AppCompatButton mBtnToggleMapping;
    private AppCompatButton mBtnSnapFrame;
    private AppCompatButton mBtnOpenWebUi;

    // Permissions & RealSense SDK handles
    private boolean mPermissionsGranted = false;
    private volatile boolean mActivityResumed = false;
    private final ExecutorService mRealSenseExecutor = Executors.newSingleThreadExecutor();
    private final Object mNativeHandlesLock = new Object();
    private boolean mStreamLoopActive = false;
    private boolean mPendingNativeClose = false;
    private RsContext mRsContext;
    private Pipeline mPipeline;
    private Align mAlign;
    private Colorizer mColorizer;
    private volatile boolean mIsStreaming = false;
    private Thread mStreamingThread;
    private volatile float mDepthScale = FALLBACK_DEPTH_SCALE;

    // Android IMU orientation (SensorManager)
    private SensorManager mSensorManager;
    private Sensor mRotationVectorSensor;
    private Sensor mAccelerometerSensor;
    private Sensor mMagnetometerSensor;
    private final float[] mGravity = new float[3];
    private final float[] mGeomagnetic = new float[3];
    private boolean mHasGravity = false;
    private boolean mHasGeomagnetic = false;
    private final float[] mRotationMatrix = new float[9];
    private final float[] mRemappedMatrix = new float[9];
    private final float[] mOrientationAngles = new float[3];
    private volatile float mRawYawDeg = 0.0f;
    private volatile float mOriginYawDeg = 0.0f;
    private volatile float mPitchDeg = 0.0f;
    private volatile float mRollDeg = 0.0f;
    private long mLastImuUiUpdateMs = 0L;

    // Mapping / Ingest state
    private final IngestClient mIngestClient = new IngestClient();
    private final ExecutorService mNetworkExecutor = Executors.newSingleThreadExecutor();
    private final AtomicBoolean mFrameUploadInFlight = new AtomicBoolean(false);
    private final AtomicBoolean mSnapRequested = new AtomicBoolean(false);
    private final AtomicBoolean mSessionBusy = new AtomicBoolean(false);
    private volatile boolean mIsMapping = false;
    private volatile String mActiveIngestId = null;
    private volatile String mActiveBackendUrl = IngestClient.DEFAULT_BACKEND_URL;
    private volatile long mLastCaptureTimeMs = 0L;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        mGLSurfaceView = findViewById(R.id.glSurfaceView);
        mBadgeCameraStatus = findViewById(R.id.badgeCameraStatus);
        mEditBackendUrl = findViewById(R.id.editBackendUrl);
        mTxtKeyframeCount = findViewById(R.id.txtKeyframeCount);
        mTxtStatus = findViewById(R.id.txtStatus);
        mTxtImuTelemetry = findViewById(R.id.txtImuTelemetry);
        mDisconnectedOverlay = findViewById(R.id.disconnectedOverlay);
        mBtnToggleMapping = findViewById(R.id.btnToggleMapping);
        mBtnSnapFrame = findViewById(R.id.btnSnapFrame);
        mBtnOpenWebUi = findViewById(R.id.btnOpenWebUi);

        // Restore saved backend URL (defaults to http://127.0.0.1:8090)
        SharedPreferences prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE);
        String savedUrl = prefs.getString(KEY_BACKEND_URL, IngestClient.DEFAULT_BACKEND_URL);
        mEditBackendUrl.setText(savedUrl);

        setupWindowInsets();
        setupUrlEditor();
        setupImuSensors();
        setupButtons();

        // Android 9+ requires runtime CAMERA permission for UVC / RealSense devices
        if (Build.VERSION.SDK_INT > Build.VERSION_CODES.O
                && ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(this, new String[]{Manifest.permission.CAMERA}, PERMISSIONS_REQUEST_CAMERA);
        } else {
            mPermissionsGranted = true;
        }
    }

    private void setupWindowInsets() {
        final View rootView = findViewById(R.id.rootLayout);
        final View topHudBar = findViewById(R.id.topHudBar);
        final View bottomControlBar = findViewById(R.id.bottomControlBar);
        if (rootView == null || topHudBar == null || bottomControlBar == null) {
            return;
        }

        final ViewGroup.MarginLayoutParams topLpInit = (ViewGroup.MarginLayoutParams) topHudBar.getLayoutParams();
        final int topBaseStart = topLpInit.getMarginStart();
        final int topBaseTop = topLpInit.topMargin;
        final int topBaseEnd = topLpInit.getMarginEnd();

        final ViewGroup.MarginLayoutParams bottomLpInit = (ViewGroup.MarginLayoutParams) bottomControlBar.getLayoutParams();
        final int bottomBaseStart = bottomLpInit.getMarginStart();
        final int bottomBaseEnd = bottomLpInit.getMarginEnd();
        final int bottomBaseBottom = bottomLpInit.bottomMargin;

        ViewCompat.setOnApplyWindowInsetsListener(rootView, new OnApplyWindowInsetsListener() {
            @NonNull
            @Override
            public WindowInsetsCompat onApplyWindowInsets(@NonNull View v, @NonNull WindowInsetsCompat windowInsets) {
                Insets insets = windowInsets.getInsets(
                        WindowInsetsCompat.Type.systemBars() | WindowInsetsCompat.Type.displayCutout()
                );
                boolean isRtl = ViewCompat.getLayoutDirection(v) == ViewCompat.LAYOUT_DIRECTION_RTL;
                int insetStart = isRtl ? insets.right : insets.left;
                int insetEnd = isRtl ? insets.left : insets.right;

                ViewGroup.MarginLayoutParams topLp = (ViewGroup.MarginLayoutParams) topHudBar.getLayoutParams();
                topLp.setMarginStart(topBaseStart + insetStart);
                topLp.topMargin = topBaseTop + insets.top;
                topLp.setMarginEnd(topBaseEnd + insetEnd);
                topHudBar.setLayoutParams(topLp);

                ViewGroup.MarginLayoutParams bottomLp = (ViewGroup.MarginLayoutParams) bottomControlBar.getLayoutParams();
                bottomLp.setMarginStart(bottomBaseStart + insetStart);
                bottomLp.setMarginEnd(bottomBaseEnd + insetEnd);
                bottomLp.bottomMargin = bottomBaseBottom + insets.bottom;
                bottomControlBar.setLayoutParams(bottomLp);

                return windowInsets;
            }
        });
        ViewCompat.requestApplyInsets(rootView);
    }

    private void setupUrlEditor() {
        mEditBackendUrl.setOnEditorActionListener(new TextView.OnEditorActionListener() {
            @Override
            public boolean onEditorAction(TextView v, int actionId, KeyEvent event) {
                boolean isDone = actionId == EditorInfo.IME_ACTION_DONE
                        || actionId == EditorInfo.IME_ACTION_GO
                        || actionId == EditorInfo.IME_ACTION_SEND
                        || (event != null
                        && event.getKeyCode() == KeyEvent.KEYCODE_ENTER
                        && event.getAction() == KeyEvent.ACTION_DOWN);
                if (isDone) {
                    String saved = readAndPersistBackendUrl();
                    v.clearFocus();
                    hideKeyboard(v);
                    if (!mIsMapping) {
                        setStatusText("Backend URL saved: " + saved, false);
                    }
                    return true;
                }
                return false;
            }
        });
    }

    private void hideKeyboard(View view) {
        InputMethodManager imm = (InputMethodManager) getSystemService(Context.INPUT_METHOD_SERVICE);
        if (imm != null && view != null) {
            imm.hideSoftInputFromWindow(view.getWindowToken(), 0);
        }
    }

    private void setupImuSensors() {
        mSensorManager = (SensorManager) getSystemService(Context.SENSOR_SERVICE);
        if (mSensorManager != null) {
            mRotationVectorSensor = mSensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR);
            if (mRotationVectorSensor == null) {
                mAccelerometerSensor = mSensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER);
                mMagnetometerSensor = mSensorManager.getDefaultSensor(Sensor.TYPE_MAGNETIC_FIELD);
            }
        }
    }

    private void setupButtons() {
        mBtnToggleMapping.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                if (mSessionBusy.get()) {
                    return;
                }
                if (!mIsMapping) {
                    beginMappingSession();
                } else {
                    finishMappingSession();
                }
            }
        });

        mBtnSnapFrame.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                if (!mIsStreaming) {
                    showBannerAndToast("Connect Intel RealSense D435i via USB-C first", true);
                    return;
                }
                if (!mIsMapping || mActiveIngestId == null) {
                    showBannerAndToast("Tap Start Mapping first to open a scan session", true);
                    return;
                }
                mSnapRequested.set(true);
                setStatusText("SNAPPING KEYFRAME...", false);
            }
        });

        mBtnOpenWebUi.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                String url = readAndPersistBackendUrl();
                try {
                    Intent browserIntent = new Intent(Intent.ACTION_VIEW, Uri.parse(url));
                    startActivity(browserIntent);
                } catch (ActivityNotFoundException e) {
                    showBannerAndToast("No browser found to open " + url, true);
                }
            }
        });
    }

    private String readAndPersistBackendUrl() {
        String normalized = IngestClient.normalizeBaseUrl(mEditBackendUrl.getText().toString());
        mEditBackendUrl.setText(normalized);
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
                .edit()
                .putString(KEY_BACKEND_URL, normalized)
                .apply();
        return normalized;
    }

    @Override
    public void onRequestPermissionsResult(
            int requestCode,
            @NonNull String[] permissions,
            @NonNull int[] grantResults
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == PERMISSIONS_REQUEST_CAMERA) {
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                mPermissionsGranted = true;
                if (mActivityResumed) {
                    initRealSense();
                }
            } else {
                showBannerAndToast("CAMERA permission is required to access Intel RealSense D435i", true);
            }
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        mActivityResumed = true;
        if (mGLSurfaceView != null) {
            mGLSurfaceView.onResume();
        }
        registerImuSensors();
        if (mPermissionsGranted) {
            initRealSense();
        }
    }

    @Override
    protected void onPause() {
        super.onPause();
        mActivityResumed = false;
        mIsStreaming = false;
        unregisterImuSensors();
        releaseRealSense();
        if (mGLSurfaceView != null) {
            mGLSurfaceView.onPause();
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        mActivityResumed = false;
        mIsMapping = false;
        mIsStreaming = false;
        mNetworkExecutor.shutdownNow();
        final GLRsSurfaceView glView = mGLSurfaceView;
        mGLSurfaceView = null;
        if (!mRealSenseExecutor.isShutdown()) {
            try {
                mRealSenseExecutor.execute(new Runnable() {
                    @Override
                    public void run() {
                        releaseRealSenseInternal();
                        if (glView != null) {
                            try {
                                glView.close();
                            } catch (Exception ignored) {
                            }
                        }
                    }
                });
            } catch (RejectedExecutionException ignored) {
                if (glView != null) {
                    try {
                        glView.close();
                    } catch (Exception ignored2) {
                    }
                }
            }
            mRealSenseExecutor.shutdown();
        } else if (glView != null) {
            try {
                glView.close();
            } catch (Exception ignored) {
            }
        }
    }

    // ---- Android IMU Orientation ----

    private void registerImuSensors() {
        if (mSensorManager == null) {
            return;
        }
        if (mRotationVectorSensor != null) {
            mSensorManager.registerListener(this, mRotationVectorSensor, SensorManager.SENSOR_DELAY_GAME);
        } else {
            if (mAccelerometerSensor != null) {
                mSensorManager.registerListener(this, mAccelerometerSensor, SensorManager.SENSOR_DELAY_GAME);
            }
            if (mMagnetometerSensor != null) {
                mSensorManager.registerListener(this, mMagnetometerSensor, SensorManager.SENSOR_DELAY_GAME);
            }
        }
    }

    private void unregisterImuSensors() {
        if (mSensorManager != null) {
            mSensorManager.unregisterListener(this);
        }
    }

    @Override
    public void onSensorChanged(SensorEvent event) {
        if (event == null || event.sensor == null) {
            return;
        }
        boolean updated = false;
        int type = event.sensor.getType();
        if (type == Sensor.TYPE_ROTATION_VECTOR) {
            SensorManager.getRotationMatrixFromVector(mRotationMatrix, event.values);
            updated = true;
        } else if (type == Sensor.TYPE_ACCELEROMETER) {
            System.arraycopy(event.values, 0, mGravity, 0, 3);
            mHasGravity = true;
            if (mHasGeomagnetic) {
                updated = SensorManager.getRotationMatrix(mRotationMatrix, null, mGravity, mGeomagnetic);
            }
        } else if (type == Sensor.TYPE_MAGNETIC_FIELD) {
            System.arraycopy(event.values, 0, mGeomagnetic, 0, 3);
            mHasGeomagnetic = true;
            if (mHasGravity) {
                updated = SensorManager.getRotationMatrix(mRotationMatrix, null, mGravity, mGeomagnetic);
            }
        }

        if (!updated) {
            return;
        }

        // Remap camera-forward coordinate system according to current display rotation
        int axisX;
        int axisY;
        switch (getDisplayRotation()) {
            case Surface.ROTATION_90:
                axisX = SensorManager.AXIS_Z;
                axisY = SensorManager.AXIS_MINUS_X;
                break;
            case Surface.ROTATION_270:
                axisX = SensorManager.AXIS_MINUS_Z;
                axisY = SensorManager.AXIS_X;
                break;
            default:
                axisX = SensorManager.AXIS_X;
                axisY = SensorManager.AXIS_Z;
                break;
        }
        SensorManager.remapCoordinateSystem(
                mRotationMatrix,
                axisX,
                axisY,
                mRemappedMatrix
        );
        SensorManager.getOrientation(mRemappedMatrix, mOrientationAngles);

        mRawYawDeg = (float) Math.toDegrees(mOrientationAngles[0]);
        mPitchDeg = (float) Math.toDegrees(mOrientationAngles[1]);
        mRollDeg = (float) Math.toDegrees(mOrientationAngles[2]);

        long now = System.currentTimeMillis();
        if (now - mLastImuUiUpdateMs >= 200L) {
            mLastImuUiUpdateMs = now;
            final float relYaw = wrapAngleDeg(mRawYawDeg - mOriginYawDeg);
            final float pitch = mPitchDeg;
            final float roll = mRollDeg;
            runOnUiThread(new Runnable() {
                @Override
                public void run() {
                    mTxtImuTelemetry.setText(
                            String.format(Locale.US, "YAW %.0f° · PIT %.0f° · ROL %.0f°", relYaw, pitch, roll)
                    );
                }
            });
        }
    }

    @Override
    public void onAccuracyChanged(Sensor sensor, int accuracy) {
        // No-op
    }

    @SuppressWarnings("deprecation")
    private int getDisplayRotation() {
        Display display = null;
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            display = getDisplay();
        }
        if (display == null) {
            WindowManager wm = getWindowManager();
            if (wm != null) {
                display = wm.getDefaultDisplay();
            }
        }
        return (display != null) ? display.getRotation() : Surface.ROTATION_90;
    }

    private static float wrapAngleDeg(float deg) {
        float wrapped = deg % 360.0f;
        if (wrapped > 180.0f) {
            wrapped -= 360.0f;
        } else if (wrapped < -180.0f) {
            wrapped += 360.0f;
        }
        return wrapped;
    }

    // ---- Intel RealSense D435i Lifecycle ----

    private final DeviceListener mDeviceListener = new DeviceListener() {
        @Override
        public void onDeviceAttach() {
            // Dispatch asynchronously so DeviceWatcher monitor never nests with MainActivity/RealSense locks
            if (mRealSenseExecutor.isShutdown()) {
                return;
            }
            try {
                mRealSenseExecutor.execute(new Runnable() {
                    @Override
                    public void run() {
                        if (!mActivityResumed || mRsContext == null) {
                            return;
                        }
                        updateCameraUi(true);
                        startStreamingInternal();
                    }
                });
            } catch (RejectedExecutionException ignored) {
            }
        }

        @Override
        public void onDeviceDetach() {
            if (mRealSenseExecutor.isShutdown()) {
                return;
            }
            try {
                mRealSenseExecutor.execute(new Runnable() {
                    @Override
                    public void run() {
                        stopStreamingInternal();
                        updateCameraUi(false);
                    }
                });
            } catch (RejectedExecutionException ignored) {
            }
        }
    };

    private void initRealSense() {
        if (mRealSenseExecutor.isShutdown()) {
            return;
        }
        try {
            mRealSenseExecutor.execute(new Runnable() {
                @Override
                public void run() {
                    initRealSenseInternal();
                }
            });
        } catch (RejectedExecutionException ignored) {
        }
    }

    private void releaseRealSense() {
        if (mRealSenseExecutor.isShutdown()) {
            return;
        }
        try {
            mRealSenseExecutor.execute(new Runnable() {
                @Override
                public void run() {
                    releaseRealSenseInternal();
                }
            });
        } catch (RejectedExecutionException ignored) {
        }
    }

    private void initRealSenseInternal() {
        if (!mActivityResumed || mRsContext != null) {
            return;
        }
        RsContext ctx = null;
        Pipeline pipeline = null;
        Align align = null;
        Colorizer colorizer = null;
        try {
            RsContext.init(getApplicationContext());
            ctx = new RsContext();
            pipeline = new Pipeline();
            align = new Align(StreamType.COLOR);
            colorizer = new Colorizer();

            synchronized (mNativeHandlesLock) {
                mPipeline = pipeline;
                mAlign = align;
                mColorizer = colorizer;
            }
            mRsContext = ctx;
            // Register callback outside any streaming/native-handle lock to avoid AB-BA deadlock with DeviceWatcher
            ctx.setDevicesChangedCallback(mDeviceListener);

            try (DeviceList dl = ctx.queryDevices()) {
                if (dl.getDeviceCount() > 0 && mActivityResumed) {
                    updateCameraUi(true);
                    startStreamingInternal();
                } else {
                    updateCameraUi(false);
                }
            }
        } catch (Exception e) {
            Log.e(TAG, "RealSense init failed", e);
            if (mRsContext == null && ctx != null) {
                try {
                    ctx.close();
                } catch (Exception ignored) {
                }
            }
            if (mPipeline == null) {
                closeNativeHandles(align, colorizer, pipeline);
            }
            releaseRealSenseInternal();
            updateCameraUi(false);
            setStatusText("RealSense init error: " + e.getMessage(), true);
        }
    }

    private void releaseRealSenseInternal() {
        // Close RsContext (removing DeviceWatcher listener) outside any lock held by streaming
        RsContext ctx = mRsContext;
        mRsContext = null;
        if (ctx != null) {
            try {
                ctx.close();
            } catch (Exception ignored) {
            }
        }

        stopStreamingInternal();

        Align alignToClose = null;
        Colorizer colorizerToClose = null;
        Pipeline pipelineToClose = null;
        synchronized (mNativeHandlesLock) {
            if (mStreamLoopActive) {
                // Defer native handle destruction to streamLoop()'s finally block to prevent UAF/SIGSEGV
                mPendingNativeClose = true;
            } else {
                alignToClose = mAlign;
                colorizerToClose = mColorizer;
                pipelineToClose = mPipeline;
            }
            mAlign = null;
            mColorizer = null;
            mPipeline = null;
        }
        closeNativeHandles(alignToClose, colorizerToClose, pipelineToClose);
    }

    private static void closeNativeHandles(Align align, Colorizer colorizer, Pipeline pipeline) {
        if (align != null) {
            try {
                align.close();
            } catch (Exception ignored) {
            }
        }
        if (colorizer != null) {
            try {
                colorizer.close();
            } catch (Exception ignored) {
            }
        }
        if (pipeline != null) {
            try {
                pipeline.close();
            } catch (Exception ignored) {
            }
        }
    }

    private void configAndStartPipeline(Pipeline pipeline) throws Exception {
        // Prefer 640x480 @ 15fps Z16 + RGB8 (lowers phone USB-C power draw)
        try (Config config = new Config()) {
            config.enableStream(StreamType.DEPTH, -1, STREAM_WIDTH, STREAM_HEIGHT, StreamFormat.Z16, STREAM_FPS);
            config.enableStream(StreamType.COLOR, -1, STREAM_WIDTH, STREAM_HEIGHT, StreamFormat.RGB8, STREAM_FPS);
            try (PipelineProfile pp = pipeline.start(config)) {
                readDepthScaleFromProfile(pp);
                return;
            }
        } catch (Exception primaryError) {
            Log.w(TAG, "640x480@15fps failed, retrying USB-2.0 safe auto-fps profile: " + primaryError.getMessage());
        }

        try (Config fallback = new Config()) {
            fallback.enableStream(StreamType.DEPTH, STREAM_WIDTH, STREAM_HEIGHT, StreamFormat.Z16);
            fallback.enableStream(StreamType.COLOR, STREAM_WIDTH, STREAM_HEIGHT, StreamFormat.RGB8);
            try (PipelineProfile pp = pipeline.start(fallback)) {
                readDepthScaleFromProfile(pp);
            }
        }
    }

    private void readDepthScaleFromProfile(PipelineProfile pp) {
        if (pp == null) {
            return;
        }
        try (Device dev = pp.getDevice()) {
            if (dev == null) {
                return;
            }
            List<com.intel.realsense.librealsense.Sensor> sensors = dev.querySensors();
            if (sensors == null) {
                return;
            }
            for (com.intel.realsense.librealsense.Sensor s : sensors) {
                if (s != null && s.is(Extension.DEPTH_SENSOR)) {
                    DepthSensor ds = s.as(Extension.DEPTH_SENSOR);
                    float scale = ds.getDepthScale();
                    if (!Float.isNaN(scale) && scale > 0.0f) {
                        mDepthScale = scale;
                    }
                    break;
                }
            }
        } catch (Exception e) {
            Log.w(TAG, "Could not query DepthSensor scale, keeping fallback " + mDepthScale, e);
        }
    }

    private void startStreamingInternal() {
        final Pipeline pipeline;
        final Align align;
        final Colorizer colorizer;
        synchronized (mNativeHandlesLock) {
            if (!mActivityResumed || mIsStreaming || mStreamLoopActive || mPipeline == null || mAlign == null || mColorizer == null) {
                return;
            }
            pipeline = mPipeline;
            align = mAlign;
            colorizer = mColorizer;
        }
        try {
            GLRsSurfaceView glView = mGLSurfaceView;
            if (glView != null) {
                glView.clear();
            }
            configAndStartPipeline(pipeline);
            if (!mActivityResumed) {
                try {
                    pipeline.stop();
                } catch (Exception ignored) {
                }
                return;
            }
            synchronized (mNativeHandlesLock) {
                mStreamLoopActive = true;
                mPendingNativeClose = false;
            }
            mIsStreaming = true;
            Thread streamThread = new Thread(new Runnable() {
                @Override
                public void run() {
                    streamLoop(pipeline, align, colorizer);
                }
            }, "RealSenseStreamThread");
            mStreamingThread = streamThread;
            try {
                streamThread.start();
            } catch (Throwable startError) {
                mIsStreaming = false;
                mStreamingThread = null;
                synchronized (mNativeHandlesLock) {
                    mStreamLoopActive = false;
                }
                try {
                    pipeline.stop();
                } catch (Exception ignored) {
                }
                throw startError;
            }
            if (!mIsMapping) {
                setStatusText(getString(R.string.status_camera_ready), false);
            }
        } catch (Exception e) {
            Log.e(TAG, "Failed to start D435i streaming", e);
            mIsStreaming = false;
            setStatusText("D435i start failed: " + e.getMessage(), true);
        }
    }

    private void stopStreamingInternal() {
        boolean wasStreaming = mIsStreaming;
        mIsStreaming = false;
        Thread t = mStreamingThread;
        mStreamingThread = null;
        Pipeline pipeline;
        synchronized (mNativeHandlesLock) {
            pipeline = mPipeline;
        }
        if (t != null) {
            t.interrupt();
        }
        if ((wasStreaming || t != null) && pipeline != null) {
            try {
                pipeline.stop();
            } catch (Exception e) {
                Log.w(TAG, "Pipeline stop warning: " + e.getMessage());
            }
        }
        if (t != null) {
            try {
                t.join(4000L);
            } catch (InterruptedException ignored) {
                Thread.currentThread().interrupt();
            }
            if (t.isAlive()) {
                Log.w(TAG, "RealSenseStreamThread did not exit within 4000ms; deferring native close");
            }
        }
        GLRsSurfaceView glView = mGLSurfaceView;
        if (glView != null) {
            glView.clear();
        }
    }

    private void streamLoop(Pipeline pipeline, Align align, Colorizer colorizer) {
        try {
            while (mIsStreaming && !Thread.currentThread().isInterrupted()) {
                try (FrameSet frames = pipeline.waitForFrames(1500)) {
                    if (!mIsStreaming || Thread.currentThread().isInterrupted()) {
                        break;
                    }
                    FrameSet aligned = frames.applyFilter(align);
                    try {
                        if (!mIsStreaming || Thread.currentThread().isInterrupted()) {
                            break;
                        }
                        maybeDispatchKeyframe(aligned);

                        FrameSet colorized = aligned.applyFilter(colorizer);
                        try {
                            GLRsSurfaceView glView = mGLSurfaceView;
                            if (glView != null && mIsStreaming) {
                                glView.upload(colorized);
                            }
                        } finally {
                            if (colorized != null && colorized != aligned && colorized != frames) {
                                colorized.close();
                            }
                        }
                    } finally {
                        if (aligned != null && aligned != frames) {
                            aligned.close();
                        }
                    }
                } catch (Exception e) {
                    if (mIsStreaming) {
                        Log.w(TAG, "Frame wait/process error: " + e.getMessage());
                    }
                }
            }
        } finally {
            boolean closeNow;
            synchronized (mNativeHandlesLock) {
                mStreamLoopActive = false;
                closeNow = mPendingNativeClose;
                mPendingNativeClose = false;
            }
            if (closeNow) {
                closeNativeHandles(align, colorizer, pipeline);
            }
        }
    }

    // ---- Aligned RGB-D Keyframe Extraction (4x Downsample: 640x480 -> 160x120) ----

    private void maybeDispatchKeyframe(FrameSet aligned) {
        if (!mIsMapping) {
            return;
        }
        final String ingestId = mActiveIngestId;
        if (ingestId == null || ingestId.isEmpty()) {
            return;
        }
        long now = System.currentTimeMillis();
        boolean manualSnap = mSnapRequested.get();
        boolean timerDue = (now - mLastCaptureTimeMs) >= AUTO_CAPTURE_INTERVAL_MS;
        if (!manualSnap && !timerDue) {
            return;
        }
        if (!mFrameUploadInFlight.compareAndSet(false, true)) {
            return;
        }
        if (manualSnap) {
            mSnapRequested.set(false);
        }
        mLastCaptureTimeMs = now;

        try (Frame rawDepth = aligned.first(StreamType.DEPTH, StreamFormat.Z16);
             Frame rawColor = aligned.first(StreamType.COLOR, StreamFormat.RGB8)) {
            if (rawDepth == null || rawColor == null) {
                mFrameUploadInFlight.set(false);
                return;
            }
            if (!rawDepth.is(Extension.DEPTH_FRAME) || !rawColor.is(Extension.VIDEO_FRAME)) {
                mFrameUploadInFlight.set(false);
                return;
            }

            DepthFrame depthFrame = rawDepth.as(Extension.DEPTH_FRAME);
            VideoFrame colorFrame = rawColor.as(Extension.VIDEO_FRAME);

            int dw = depthFrame.getWidth();
            int dh = depthFrame.getHeight();
            int cw = colorFrame.getWidth();
            int ch = colorFrame.getHeight();
            if (dw <= 0 || dh <= 0 || cw <= 0 || ch <= 0) {
                mFrameUploadInFlight.set(false);
                return;
            }

            int depthDataSize = depthFrame.getDataSize();
            int colorDataSize = colorFrame.getDataSize();
            if (depthDataSize < dw * dh * 2 || colorDataSize < cw * ch * 3) {
                mFrameUploadInFlight.set(false);
                return;
            }

            byte[] depthBytes = new byte[depthDataSize];
            byte[] colorBytes = new byte[colorDataSize];
            depthFrame.getData(depthBytes);
            colorFrame.getData(colorBytes);

            float frameDepthScale = depthFrame.getUnits();
            if (Float.isNaN(frameDepthScale) || frameDepthScale <= 0.0f) {
                frameDepthScale = mDepthScale;
            }

            // Read real calibrated intrinsics from aligned color VideoStreamProfile (fallback to D435i defaults)
            float[] intr = extractIntrinsicsOrFallback(colorFrame, cw, ch);

            int outW = Math.max(1, dw / DOWNSAMPLE_FACTOR);
            int outH = Math.max(1, dh / DOWNSAMPLE_FACTOR);
            byte[] outDepth = new byte[outW * outH * 2];
            byte[] outRgb = new byte[outW * outH * 3];

            int depthStride = depthFrame.getStride();
            if (depthStride < dw * 2) {
                depthStride = dw * 2;
            }
            int colorStride = colorFrame.getStride();
            if (colorStride < cw * 3) {
                colorStride = cw * 3;
            }

            for (int oy = 0; oy < outH; oy++) {
                int syDepth = Math.min(dh - 1, oy * DOWNSAMPLE_FACTOR);
                int syColor = Math.min(ch - 1, (int) (((long) syDepth * ch) / dh));
                int depthRowOffset = syDepth * depthStride;
                int colorRowOffset = syColor * colorStride;
                int outRowIdx = oy * outW;

                for (int ox = 0; ox < outW; ox++) {
                    int sxDepth = Math.min(dw - 1, ox * DOWNSAMPLE_FACTOR);
                    int sxColor = Math.min(cw - 1, (int) (((long) sxDepth * cw) / dw));

                    int dSrc = depthRowOffset + sxDepth * 2;
                    int dDst = (outRowIdx + ox) * 2;
                    outDepth[dDst] = depthBytes[dSrc];
                    outDepth[dDst + 1] = depthBytes[dSrc + 1];

                    int cSrc = colorRowOffset + sxColor * 3;
                    int cDst = (outRowIdx + ox) * 3;
                    outRgb[cDst] = colorBytes[cSrc];
                    outRgb[cDst + 1] = colorBytes[cSrc + 1];
                    outRgb[cDst + 2] = colorBytes[cSrc + 2];
                }
            }

            float scaleX = (float) outW / (float) cw;
            float scaleY = (float) outH / (float) ch;
            final float fxScaled = intr[0] * scaleX;
            final float fyScaled = intr[1] * scaleY;
            final float cxScaled = intr[2] * scaleX;
            final float cyScaled = intr[3] * scaleY;
            final float depthScaleFinal = frameDepthScale;
            final float yawDeg = wrapAngleDeg(mRawYawDeg - mOriginYawDeg);
            final float pitchDeg = mPitchDeg;
            final float rollDeg = mRollDeg;
            final String backendUrl = mActiveBackendUrl;

            if (mNetworkExecutor.isShutdown()) {
                mFrameUploadInFlight.set(false);
                return;
            }
            mNetworkExecutor.execute(new Runnable() {
                @Override
                public void run() {
                    try {
                        IngestClient.FrameResult res = mIngestClient.sendFrame(
                                backendUrl,
                                ingestId,
                                outW,
                                outH,
                                fxScaled,
                                fyScaled,
                                cxScaled,
                                cyScaled,
                                depthScaleFinal,
                                yawDeg,
                                pitchDeg,
                                rollDeg,
                                DEFAULT_POSE_XYZ,
                                outDepth,
                                outRgb
                        );
                        if (res.ok) {
                            runOnUiThread(new Runnable() {
                                @Override
                                public void run() {
                                    mTxtKeyframeCount.setText(
                                            String.format(Locale.US, "%d FRAMES · %d PTS", res.frameCount, res.pointsAccumulated)
                                    );
                                    if (mIsMapping) {
                                        setStatusText(
                                                String.format(Locale.US, "MAPPING · %dx%d RGB-D · %d FRAMES SENT", outW, outH, res.frameCount),
                                                false
                                        );
                                    }
                                }
                            });
                        } else {
                            setStatusText("Upload warning: " + res.error, true);
                        }
                    } finally {
                        mFrameUploadInFlight.set(false);
                    }
                }
            });
        } catch (Exception e) {
            mFrameUploadInFlight.set(false);
            Log.e(TAG, "Keyframe extraction error", e);
        }
    }

    /**
     * Extracts [fx, fy, ppx, ppy] from VideoStreamProfile's Intrinsic via reflection
     * (librealsense's Java Intrinsic class populates private mFx/mFy/mPpx/mPpy via JNI
     * without public getters), with safe D435i pinhole fallback.
     */
    private static float[] extractIntrinsicsOrFallback(VideoFrame videoFrame, int width, int height) {
        float fallbackFx = FALLBACK_FX * ((float) width / (float) STREAM_WIDTH);
        float fallbackFy = FALLBACK_FY * ((float) height / (float) STREAM_HEIGHT);
        float fallbackCx = (width > 0) ? (width * 0.5f) : FALLBACK_CX;
        float fallbackCy = (height > 0) ? (height * 0.5f) : FALLBACK_CY;

        try (VideoStreamProfile vsp = videoFrame.getProfile()) {
            if (vsp != null) {
                Intrinsic intr = vsp.getIntrinsic();
                if (intr != null) {
                    float fx = readPrivateFloat(intr, "mFx", fallbackFx);
                    float fy = readPrivateFloat(intr, "mFy", fallbackFy);
                    float cx = readPrivateFloat(intr, "mPpx", fallbackCx);
                    float cy = readPrivateFloat(intr, "mPpy", fallbackCy);
                    if (fx > 10.0f && fy > 10.0f) {
                        return new float[]{fx, fy, cx, cy};
                    }
                }
            }
        } catch (Exception e) {
            Log.d(TAG, "Using fallback intrinsics: " + e.getMessage());
        }
        return new float[]{fallbackFx, fallbackFy, fallbackCx, fallbackCy};
    }

    private static float readPrivateFloat(Object target, String fieldName, float fallback) {
        try {
            Field f = target.getClass().getDeclaredField(fieldName);
            f.setAccessible(true);
            float val = f.getFloat(target);
            return Float.isNaN(val) ? fallback : val;
        } catch (Exception ignored) {
            return fallback;
        }
    }

    // ---- Ingest Session Start / Finish ----

    private void beginMappingSession() {
        if (!mIsStreaming) {
            showBannerAndToast("Plug in Intel RealSense D435i via USB-C before starting a scan", true);
            return;
        }
        if (mNetworkExecutor.isShutdown()) {
            return;
        }
        final String backendUrl = readAndPersistBackendUrl();
        mActiveBackendUrl = backendUrl;
        mSessionBusy.set(true);
        setStatusText("Connecting to " + backendUrl + " ...", false);
        mBtnToggleMapping.setEnabled(false);

        try {
            mNetworkExecutor.execute(new Runnable() {
                @Override
                public void run() {
                    final IngestClient.StartResult res = mIngestClient.startSession(backendUrl, "android_d435i");
                    runOnUiThread(new Runnable() {
                        @Override
                        public void run() {
                            mSessionBusy.set(false);
                            mBtnToggleMapping.setEnabled(true);
                            if (res.ok) {
                                mOriginYawDeg = mRawYawDeg;
                                mActiveIngestId = res.ingestId;
                                mLastCaptureTimeMs = 0L;
                                mIsMapping = true;
                                mTxtKeyframeCount.setText(getString(R.string.initial_counter));
                                mBtnToggleMapping.setText(R.string.btn_finish_mapping);
                                mBtnToggleMapping.setBackgroundResource(R.drawable.bg_btn_amber);
                                showBannerAndToast("Mapping started · Slowly pan across the room!", false);
                            } else {
                                showBannerAndToast(res.error, true);
                            }
                        }
                    });
                }
            });
        } catch (RejectedExecutionException e) {
            mSessionBusy.set(false);
            mBtnToggleMapping.setEnabled(true);
        }
    }

    private void finishMappingSession() {
        final String ingestId = mActiveIngestId;
        final String backendUrl = mActiveBackendUrl;
        mIsMapping = false;
        mSnapRequested.set(false);

        if (ingestId == null || ingestId.isEmpty()) {
            resetMappingUi();
            return;
        }
        if (mNetworkExecutor.isShutdown()) {
            mActiveIngestId = null;
            resetMappingUi();
            return;
        }

        mSessionBusy.set(true);
        mBtnToggleMapping.setEnabled(false);
        setStatusText("Building 3D room mesh, RANSAC floor & occupancy grid...", false);

        // Queued on the same single-thread executor so any in-flight sendFrame finishes first
        try {
            mNetworkExecutor.execute(new Runnable() {
                @Override
                public void run() {
                    final IngestClient.FinishResult res = mIngestClient.finishSession(backendUrl, ingestId);
                    runOnUiThread(new Runnable() {
                        @Override
                        public void run() {
                            mSessionBusy.set(false);
                            mActiveIngestId = null;
                            resetMappingUi();
                            if (res.ok) {
                                String summary = String.format(
                                        Locale.US,
                                        "3D Map Ready (%s): %d pts, %d objects from %d frames!",
                                        res.scanId,
                                        res.pointCount,
                                        res.objectCount,
                                        res.frameCount
                                );
                                showBannerAndToast(summary, false);
                            } else {
                                showBannerAndToast("Finish failed: " + res.error, true);
                            }
                        }
                    });
                }
            });
        } catch (RejectedExecutionException e) {
            mSessionBusy.set(false);
            mActiveIngestId = null;
            resetMappingUi();
        }
    }

    private void resetMappingUi() {
        mBtnToggleMapping.setEnabled(true);
        mBtnToggleMapping.setText(R.string.btn_start_mapping);
        mBtnToggleMapping.setBackgroundResource(R.drawable.bg_btn_cyan);
    }

    // ---- HUD Helpers ----

    private void updateCameraUi(final boolean connected) {
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                mDisconnectedOverlay.setVisibility(connected ? View.GONE : View.VISIBLE);
                if (connected) {
                    mBadgeCameraStatus.setText(R.string.badge_connected);
                    mBadgeCameraStatus.setBackgroundResource(R.drawable.bg_badge_connected);
                    mBadgeCameraStatus.setTextColor(ContextCompat.getColor(MainActivity.this, R.color.hud_green));
                } else {
                    mBadgeCameraStatus.setText(R.string.badge_disconnected);
                    mBadgeCameraStatus.setBackgroundResource(R.drawable.bg_badge_disconnected);
                    mBadgeCameraStatus.setTextColor(ContextCompat.getColor(MainActivity.this, R.color.hud_amber));
                    if (!mIsMapping) {
                        setStatusText(getString(R.string.status_idle), false);
                    }
                }
            }
        });
    }

    private void setStatusText(final String message, final boolean isError) {
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                mTxtStatus.setText(message);
                int colorRes = isError ? R.color.hud_amber : R.color.text_primary;
                mTxtStatus.setTextColor(ContextCompat.getColor(MainActivity.this, colorRes));
            }
        });
    }

    private void showBannerAndToast(final String message, final boolean isError) {
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                mTxtStatus.setText(message);
                int colorRes = isError ? R.color.hud_amber : R.color.hud_cyan;
                mTxtStatus.setTextColor(ContextCompat.getColor(MainActivity.this, colorRes));
                Toast.makeText(MainActivity.this, message, isError ? Toast.LENGTH_LONG : Toast.LENGTH_SHORT).show();
            }
        });
    }
}
