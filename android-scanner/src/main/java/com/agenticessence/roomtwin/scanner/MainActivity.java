package com.agenticessence.roomtwin.scanner;

import android.Manifest;
import android.annotation.SuppressLint;
import android.content.ActivityNotFoundException;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.util.Log;
import android.view.Display;
import android.view.HapticFeedbackConstants;
import android.view.KeyEvent;
import android.view.MotionEvent;
import android.view.Surface;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.view.inputmethod.EditorInfo;
import android.view.inputmethod.InputMethodManager;
import android.widget.EditText;
import android.widget.ImageView;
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
import com.intel.realsense.librealsense.Config;
import com.intel.realsense.librealsense.DepthFrame;
import com.intel.realsense.librealsense.DepthSensor;
import com.intel.realsense.librealsense.Device;
import com.intel.realsense.librealsense.DeviceList;
import com.intel.realsense.librealsense.DeviceListener;
import com.intel.realsense.librealsense.Extension;
import com.intel.realsense.librealsense.Frame;
import com.intel.realsense.librealsense.FrameCallback;
import com.intel.realsense.librealsense.FrameSet;
import com.intel.realsense.librealsense.Intrinsic;
import com.intel.realsense.librealsense.Option;
import com.intel.realsense.librealsense.Pipeline;
import com.intel.realsense.librealsense.PipelineProfile;
import com.intel.realsense.librealsense.RsContext;
import com.intel.realsense.librealsense.StreamFormat;
import com.intel.realsense.librealsense.StreamProfile;
import com.intel.realsense.librealsense.StreamType;
import com.intel.realsense.librealsense.VideoFrame;
import com.intel.realsense.librealsense.VideoStreamProfile;

import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

public class MainActivity extends AppCompatActivity implements SensorEventListener {

    private static final String TAG = "RoomTwinScanner";
    private static final int PERMISSIONS_REQUEST_CAMERA = 1001;
    private static final String PREFS_NAME = "roomtwin_scanner_prefs";
    private static final String KEY_BACKEND_URL = "backend_url";

    private static final int STREAM_WIDTH = 640;
    private static final int STREAM_HEIGHT = 480;
    private static final int STREAM_FPS_HIGH = 30;
    private static final int STREAM_FPS_SAFE = 15;
    private static final int IR_STEREO_FALLBACK_W = 424;
    private static final int IR_STEREO_FALLBACK_H = 240;
    private static final int DOWNSAMPLE_FACTOR = 4;
    private static final long AUTO_CAPTURE_INTERVAL_MS = 800L;
    private static final float BLEND_ALPHA = 0.45f;

    private static final float FALLBACK_FX = 615.0f;
    private static final float FALLBACK_FY = 615.0f;
    private static final float FALLBACK_CX = 320.0f;
    private static final float FALLBACK_CY = 240.0f;
    private static final float FALLBACK_DEPTH_SCALE = 0.001f;
    private static final float[] DEFAULT_POSE_XYZ = new float[]{0.0f, 1.15f, 0.0f};

    // Bare-bones Live View UI
    private ImageView mLiveFeedView;
    private LiveOverlayView mLiveOverlayView;
    private TextView mBadgeCameraStatus;
    private AppCompatButton mBtnToggleEmitter;
    private AppCompatButton mBtnToggleScanDrawer;
    private AppCompatButton mBtnCycleMode;
    private AppCompatButton mBtnToggleDetect;
    private LinearLayout mDisconnectedOverlay;

    // Collapsible RoomTwin 3D Room Scanner Drawer UI
    private LinearLayout mScanDrawerContainer;
    private EditText mEditBackendUrl;
    private TextView mTxtKeyframeCount;
    private TextView mTxtStatus;
    private TextView mTxtImuTelemetry;
    private AppCompatButton mBtnToggleMapping;
    private AppCompatButton mBtnSnapFrame;
    private AppCompatButton mBtnOpenWebUi;

    // Live viewer mode & detection state
    private final AtomicReference<CameraFeedMode> mCurrentMode = new AtomicReference<>(CameraFeedMode.RGB);
    private final AtomicReference<String> mDesiredProfileKey = new AtomicReference<>(CameraFeedMode.PROFILE_COLOR_DEPTH);
    private volatile String mActiveProfileKey = CameraFeedMode.PROFILE_COLOR_DEPTH;
    private volatile boolean mCameraConnected = false;
    private volatile boolean mScanDrawerOpen = false;
    private volatile boolean mDetectEnabled = false;
    private volatile boolean mDesiredEmitterEnabled = true;
    private final AtomicBoolean mEmitterDirty = new AtomicBoolean(false);
    private volatile int mLiveFps = 0;

    // Renderers & double-buffered display bitmaps (owned by stream thread)
    private final FrameRenderer mFrameRenderer = new FrameRenderer();
    private final FrameRenderer mDetectRgbRenderer = new FrameRenderer();
    private final Bitmap[] mDisplayBitmaps = new Bitmap[2];
    private final Canvas[] mDisplayCanvases = new Canvas[2];
    private int mDisplaySlot = 0;

    // Dedicated background ML + 3D Depth object detector
    private final ExecutorService mDetectExecutor = Executors.newSingleThreadExecutor();
    private final AtomicBoolean mDetectInFlight = new AtomicBoolean(false);
    private volatile DepthObjectDetector mObjectDetector;
    private Bitmap mDetectRgbCopy;
    private Canvas mDetectRgbCanvas;
    private short[] mDetectDepthCopy;

    // Latest depth snapshot for instant tap-to-measure laser rangefinder
    private final Object mLatestDepthLock = new Object();
    private short[] mLatestDepthZ16;
    private int mLatestDepthW = 0;
    private int mLatestDepthH = 0;
    private float mLatestDepthScale = FALLBACK_DEPTH_SCALE;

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

        // Bare-bones live view controls
        mLiveFeedView = findViewById(R.id.liveFeedView);
        mLiveOverlayView = findViewById(R.id.liveOverlayView);
        mBadgeCameraStatus = findViewById(R.id.badgeCameraStatus);
        mBtnToggleEmitter = findViewById(R.id.btnToggleEmitter);
        mBtnToggleScanDrawer = findViewById(R.id.btnToggleScanDrawer);
        mBtnCycleMode = findViewById(R.id.btnCycleMode);
        mBtnToggleDetect = findViewById(R.id.btnToggleDetect);
        mDisconnectedOverlay = findViewById(R.id.disconnectedOverlay);

        // Collapsible RoomTwin scanner controls
        mScanDrawerContainer = findViewById(R.id.scanDrawerContainer);
        mEditBackendUrl = findViewById(R.id.editBackendUrl);
        mTxtKeyframeCount = findViewById(R.id.txtKeyframeCount);
        mTxtStatus = findViewById(R.id.txtStatus);
        mTxtImuTelemetry = findViewById(R.id.txtImuTelemetry);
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
        setupLiveControls();
        setupScanButtons();
        setupTapToMeasure();
        initObjectDetectorAsync();
        refreshModeUi();
        refreshDetectUi();
        refreshEmitterUi();
        refreshScanDrawerUi();

        // Android 9+ requires runtime CAMERA permission for UVC / RealSense devices
        if (Build.VERSION.SDK_INT > Build.VERSION_CODES.O
                && ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(this, new String[]{Manifest.permission.CAMERA}, PERMISSIONS_REQUEST_CAMERA);
        } else {
            mPermissionsGranted = true;
        }
    }

    private void initObjectDetectorAsync() {
        final Context appContext = getApplicationContext();
        try {
            mDetectExecutor.execute(new Runnable() {
                @Override
                public void run() {
                    try {
                        DepthObjectDetector detector = new DepthObjectDetector(appContext);
                        mObjectDetector = detector;
                        Log.i(TAG, "DepthObjectDetector ready (mlAvailable=" + detector.isMlAvailable() + ")");
                    } catch (Throwable t) {
                        Log.e(TAG, "DepthObjectDetector init failed", t);
                    }
                }
            });
        } catch (RejectedExecutionException ignored) {
        }
    }

    private void setupWindowInsets() {
        final View rootView = findViewById(R.id.rootLayout);
        final View topFloatingBar = findViewById(R.id.topFloatingBar);
        final View scanDrawer = findViewById(R.id.scanDrawerContainer);
        final View bottomControlBar = findViewById(R.id.bottomControlBar);
        if (rootView == null || topFloatingBar == null || bottomControlBar == null) {
            return;
        }

        final ViewGroup.MarginLayoutParams topLpInit = (ViewGroup.MarginLayoutParams) topFloatingBar.getLayoutParams();
        final int topBaseStart = topLpInit.getMarginStart();
        final int topBaseTop = topLpInit.topMargin;
        final int topBaseEnd = topLpInit.getMarginEnd();

        final int drawerBaseStart;
        final int drawerBaseEnd;
        if (scanDrawer != null) {
            ViewGroup.MarginLayoutParams drawerLpInit = (ViewGroup.MarginLayoutParams) scanDrawer.getLayoutParams();
            drawerBaseStart = drawerLpInit.getMarginStart();
            drawerBaseEnd = drawerLpInit.getMarginEnd();
        } else {
            drawerBaseStart = 0;
            drawerBaseEnd = 0;
        }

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

                ViewGroup.MarginLayoutParams topLp = (ViewGroup.MarginLayoutParams) topFloatingBar.getLayoutParams();
                topLp.setMarginStart(topBaseStart + insetStart);
                topLp.topMargin = topBaseTop + insets.top;
                topLp.setMarginEnd(topBaseEnd + insetEnd);
                topFloatingBar.setLayoutParams(topLp);

                if (scanDrawer != null) {
                    ViewGroup.MarginLayoutParams drawerLp = (ViewGroup.MarginLayoutParams) scanDrawer.getLayoutParams();
                    drawerLp.setMarginStart(drawerBaseStart + insetStart);
                    drawerLp.setMarginEnd(drawerBaseEnd + insetEnd);
                    scanDrawer.setLayoutParams(drawerLp);
                }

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

    private void setupLiveControls() {
        // Single-button mode switcher: tap cycles all 9 D435i modes, long-press jumps straight back to RGB
        mBtnCycleMode.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                v.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY);
                CameraFeedMode next = mCurrentMode.get().next();
                if (mIsMapping) {
                    // During an active 3D RoomTwin scan, stay within Color+Depth modes so IngestClient never stalls
                    int guard = 0;
                    while (next.isInfraredMode() && guard < CameraFeedMode.values().length) {
                        next = next.next();
                        guard++;
                    }
                }
                applyFeedMode(next, false);
            }
        });

        mBtnCycleMode.setOnLongClickListener(new View.OnLongClickListener() {
            @Override
            public boolean onLongClick(View v) {
                v.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS);
                applyFeedMode(CameraFeedMode.RGB, true);
                return true;
            }
        });

        // 1-tap ML + 3D Depth Object Detection toggle
        mBtnToggleDetect.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                v.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY);
                mDetectEnabled = !mDetectEnabled;
                if (!mDetectEnabled) {
                    mLiveOverlayView.setDetections(Collections.<DepthObjectDetector.Detection>emptyList(), false);
                } else {
                    DepthObjectDetector det = mObjectDetector;
                    String engine = (det != null && det.isMlAvailable())
                            ? "COCO ML + 3D Depth ON"
                            : "3D Depth Object Detect ON";
                    Toast.makeText(MainActivity.this, engine, Toast.LENGTH_SHORT).show();
                }
                refreshDetectUi();
            }
        });

        // IR Laser Emitter toggle pill (switches active IR dots vs clean night vision)
        mBtnToggleEmitter.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                v.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY);
                mDesiredEmitterEnabled = !mDesiredEmitterEnabled;
                mEmitterDirty.set(true);
                refreshEmitterUi();
                Toast.makeText(
                        MainActivity.this,
                        mDesiredEmitterEnabled ? "IR Laser Projector ON" : "IR Laser OFF (Clean Night Vision)",
                        Toast.LENGTH_SHORT
                ).show();
            }
        });

        // 1-tap SCAN drawer toggle pill
        mBtnToggleScanDrawer.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                v.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY);
                mScanDrawerOpen = !mScanDrawerOpen;
                if (!mScanDrawerOpen) {
                    hideKeyboard(mEditBackendUrl);
                }
                refreshScanDrawerUi();
            }
        });
    }

    @SuppressLint("ClickableViewAccessibility")
    private void setupTapToMeasure() {
        mLiveOverlayView.setOnTouchListener(new View.OnTouchListener() {
            @Override
            public boolean onTouch(View v, MotionEvent event) {
                if (event.getAction() != MotionEvent.ACTION_DOWN) {
                    return false;
                }
                float[] norm = mLiveOverlayView.screenToNormalizedVideo(event.getX(), event.getY());
                if (norm == null) {
                    return false;
                }
                float nx = norm[0];
                float ny = norm[1];

                // In side-by-side split view (2w x h: full RGB left | full Depth right), map tapped half into 0..1 depth
                float sampleX = nx;
                if (mCurrentMode.get() == CameraFeedMode.RGB_DEPTH_SPLIT) {
                    sampleX = (nx < 0.5f) ? (nx * 2.0f) : ((nx - 0.5f) * 2.0f);
                }

                short[] depthSnap;
                int dw;
                int dh;
                float scale;
                synchronized (mLatestDepthLock) {
                    depthSnap = mLatestDepthZ16;
                    dw = mLatestDepthW;
                    dh = mLatestDepthH;
                    scale = mLatestDepthScale;
                }

                if (depthSnap == null || dw <= 0 || dh <= 0) {
                    mLiveOverlayView.clearTapMeasure();
                    if (mCameraConnected) {
                        Toast.makeText(MainActivity.this, "Depth unavailable in current IR stream", Toast.LENGTH_SHORT).show();
                    }
                    return true;
                }

                float meters = DepthObjectDetector.sampleMedianDepthMeters(depthSnap, dw, dh, scale, sampleX, ny, 6);
                if (meters > 0.0f) {
                    mLiveOverlayView.setTapMeasure(nx, ny, meters);
                } else {
                    mLiveOverlayView.clearTapMeasure();
                    Toast.makeText(MainActivity.this, "No valid depth reading at tapped point", Toast.LENGTH_SHORT).show();
                }
                return true;
            }
        });
    }

    private void applyFeedMode(CameraFeedMode mode, boolean showResetToast) {
        mCurrentMode.set(mode);
        mDesiredProfileKey.set(profileKeyForMode(mode));
        refreshModeUi();
        refreshEmitterUi();
        updateTopStatusPill();
        if (showResetToast) {
            Toast.makeText(this, "Reset to RGB Camera", Toast.LENGTH_SHORT).show();
        }
    }

    private String profileKeyForMode(CameraFeedMode mode) {
        if (mIsMapping) {
            return CameraFeedMode.PROFILE_COLOR_DEPTH;
        }
        return mode.getStreamProfileKey();
    }

    private void refreshModeUi() {
        CameraFeedMode mode = mCurrentMode.get();
        mBtnCycleMode.setText(String.format(Locale.US, "MODE: %s  ↻", mode.getShortLabel()));
    }

    private void refreshDetectUi() {
        if (mDetectEnabled) {
            mBtnToggleDetect.setText(R.string.btn_detect_on);
            mBtnToggleDetect.setBackgroundResource(R.drawable.bg_pill_active_cyan);
            mBtnToggleDetect.setTextColor(ContextCompat.getColor(this, R.color.hud_cyan));
        } else {
            mBtnToggleDetect.setText(R.string.btn_detect_off);
            mBtnToggleDetect.setBackgroundResource(R.drawable.bg_pill_translucent);
            mBtnToggleDetect.setTextColor(ContextCompat.getColor(this, R.color.text_secondary));
        }
    }

    private void refreshEmitterUi() {
        CameraFeedMode mode = mCurrentMode.get();
        boolean showEmitter = mode != CameraFeedMode.RGB;
        mBtnToggleEmitter.setVisibility(showEmitter ? View.VISIBLE : View.GONE);
        if (mDesiredEmitterEnabled) {
            mBtnToggleEmitter.setText(R.string.btn_ir_laser_on);
            mBtnToggleEmitter.setBackgroundResource(R.drawable.bg_pill_active_amber);
            mBtnToggleEmitter.setTextColor(ContextCompat.getColor(this, R.color.hud_amber));
        } else {
            mBtnToggleEmitter.setText(R.string.btn_ir_laser_off);
            mBtnToggleEmitter.setBackgroundResource(R.drawable.bg_pill_translucent);
            mBtnToggleEmitter.setTextColor(ContextCompat.getColor(this, R.color.text_secondary));
        }
    }

    private void refreshScanDrawerUi() {
        mScanDrawerContainer.setVisibility(mScanDrawerOpen ? View.VISIBLE : View.GONE);
        if (mIsMapping) {
            mBtnToggleScanDrawer.setText(mScanDrawerOpen ? R.string.btn_scan_pill_active : R.string.btn_scan_pill);
            mBtnToggleScanDrawer.setBackgroundResource(R.drawable.bg_pill_active_amber);
            mBtnToggleScanDrawer.setTextColor(ContextCompat.getColor(this, R.color.hud_amber));
        } else if (mScanDrawerOpen) {
            mBtnToggleScanDrawer.setText(R.string.btn_scan_pill_active);
            mBtnToggleScanDrawer.setBackgroundResource(R.drawable.bg_pill_active_cyan);
            mBtnToggleScanDrawer.setTextColor(ContextCompat.getColor(this, R.color.hud_cyan));
        } else {
            mBtnToggleScanDrawer.setText(R.string.btn_scan_pill);
            mBtnToggleScanDrawer.setBackgroundResource(R.drawable.bg_pill_translucent);
            mBtnToggleScanDrawer.setTextColor(ContextCompat.getColor(this, R.color.text_primary));
        }
    }

    private void updateTopStatusPill() {
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                if (mCameraConnected) {
                    CameraFeedMode mode = mCurrentMode.get();
                    String prefix = mIsMapping ? "● SCAN · " : "● D435i · ";
                    mBadgeCameraStatus.setText(String.format(
                            Locale.US,
                            "%s%s · %dfps",
                            prefix,
                            mode.getShortLabel(),
                            mLiveFps
                    ));
                    if (mIsMapping) {
                        mBadgeCameraStatus.setBackgroundResource(R.drawable.bg_pill_active_amber);
                        mBadgeCameraStatus.setTextColor(ContextCompat.getColor(MainActivity.this, R.color.hud_amber));
                    } else {
                        mBadgeCameraStatus.setBackgroundResource(R.drawable.bg_pill_active_green);
                        mBadgeCameraStatus.setTextColor(ContextCompat.getColor(MainActivity.this, R.color.hud_green));
                    }
                } else {
                    mBadgeCameraStatus.setText(R.string.badge_disconnected);
                    mBadgeCameraStatus.setBackgroundResource(R.drawable.bg_pill_translucent);
                    mBadgeCameraStatus.setTextColor(ContextCompat.getColor(MainActivity.this, R.color.hud_amber));
                }
            }
        });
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

    private void setupScanButtons() {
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
                    showBannerAndToast("Tap START SCAN first to open a scan session", true);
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
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        mActivityResumed = false;
        mIsMapping = false;
        mIsStreaming = false;
        mNetworkExecutor.shutdownNow();

        if (!mDetectExecutor.isShutdown()) {
            try {
                mDetectExecutor.execute(new Runnable() {
                    @Override
                    public void run() {
                        DepthObjectDetector det = mObjectDetector;
                        mObjectDetector = null;
                        if (det != null) {
                            try {
                                det.close();
                            } catch (Exception ignored) {
                            }
                        }
                    }
                });
            } catch (RejectedExecutionException ignored) {
            }
            mDetectExecutor.shutdown();
        }

        if (!mRealSenseExecutor.isShutdown()) {
            try {
                mRealSenseExecutor.execute(new Runnable() {
                    @Override
                    public void run() {
                        releaseRealSenseInternal();
                        mFrameRenderer.release();
                        mDetectRgbRenderer.release();
                    }
                });
            } catch (RejectedExecutionException ignored) {
            }
            mRealSenseExecutor.shutdown();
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
        if (mScanDrawerOpen && now - mLastImuUiUpdateMs >= 200L) {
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
        try {
            RsContext.init(getApplicationContext());
            ctx = new RsContext();
            pipeline = new Pipeline();
            align = new Align(StreamType.COLOR);

            synchronized (mNativeHandlesLock) {
                mPipeline = pipeline;
                mAlign = align;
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
                closeNativeHandles(align, pipeline);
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
        Pipeline pipelineToClose = null;
        synchronized (mNativeHandlesLock) {
            if (mStreamLoopActive) {
                // Defer native handle destruction to streamLoop()'s finally block to prevent UAF/SIGSEGV
                mPendingNativeClose = true;
            } else {
                alignToClose = mAlign;
                pipelineToClose = mPipeline;
            }
            mAlign = null;
            mPipeline = null;
        }
        closeNativeHandles(alignToClose, pipelineToClose);
    }

    private static void closeNativeHandles(Align align, Pipeline pipeline) {
        if (align != null) {
            try {
                align.close();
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

    private void configAndStartPipelineForProfile(Pipeline pipeline, String profileKey) throws Exception {
        if (CameraFeedMode.PROFILE_IR_STEREO.equals(profileKey)) {
            startIrStereoPipeline(pipeline);
        } else if (CameraFeedMode.PROFILE_IR_LEFT.equals(profileKey)) {
            startSingleIrPipeline(pipeline, 1);
        } else if (CameraFeedMode.PROFILE_IR_RIGHT.equals(profileKey)) {
            startSingleIrPipeline(pipeline, 2);
        } else {
            startColorDepthPipeline(pipeline);
        }
    }

    private void startColorDepthPipeline(Pipeline pipeline) throws Exception {
        // Primary: 640x480 @ 30fps Z16 + RGB8 for smooth live view
        try (Config config = new Config()) {
            config.enableStream(StreamType.DEPTH, -1, STREAM_WIDTH, STREAM_HEIGHT, StreamFormat.Z16, STREAM_FPS_HIGH);
            config.enableStream(StreamType.COLOR, -1, STREAM_WIDTH, STREAM_HEIGHT, StreamFormat.RGB8, STREAM_FPS_HIGH);
            try (PipelineProfile pp = pipeline.start(config)) {
                applyDepthSensorSettingsFromProfile(pp);
                return;
            }
        } catch (Exception e30) {
            Log.w(TAG, "Color+Depth 640x480@30fps failed, retrying 15fps: " + e30.getMessage());
        }

        // Fallback 1: 640x480 @ 15fps (USB 2.0 / low-power phone port friendly)
        try (Config config15 = new Config()) {
            config15.enableStream(StreamType.DEPTH, -1, STREAM_WIDTH, STREAM_HEIGHT, StreamFormat.Z16, STREAM_FPS_SAFE);
            config15.enableStream(StreamType.COLOR, -1, STREAM_WIDTH, STREAM_HEIGHT, StreamFormat.RGB8, STREAM_FPS_SAFE);
            try (PipelineProfile pp = pipeline.start(config15)) {
                applyDepthSensorSettingsFromProfile(pp);
                return;
            }
        } catch (Exception e15) {
            Log.w(TAG, "Color+Depth 640x480@15fps failed, retrying auto-fps: " + e15.getMessage());
        }

        // Fallback 2: auto-fps 640x480
        try (Config fallback = new Config()) {
            fallback.enableStream(StreamType.DEPTH, STREAM_WIDTH, STREAM_HEIGHT, StreamFormat.Z16);
            fallback.enableStream(StreamType.COLOR, STREAM_WIDTH, STREAM_HEIGHT, StreamFormat.RGB8);
            try (PipelineProfile pp = pipeline.start(fallback)) {
                applyDepthSensorSettingsFromProfile(pp);
            }
        }
    }

    private void startSingleIrPipeline(Pipeline pipeline, int irIndex) throws Exception {
        // Preferred: IR (Y8) + Depth (Z16) so rangefinder & 3D object detection still work in night vision!
        int[] fpsAttempts = new int[]{STREAM_FPS_HIGH, STREAM_FPS_SAFE};
        for (int fps : fpsAttempts) {
            try (Config config = new Config()) {
                config.enableStream(StreamType.INFRARED, irIndex, STREAM_WIDTH, STREAM_HEIGHT, StreamFormat.Y8, fps);
                config.enableStream(StreamType.DEPTH, -1, STREAM_WIDTH, STREAM_HEIGHT, StreamFormat.Z16, fps);
                try (PipelineProfile pp = pipeline.start(config)) {
                    applyDepthSensorSettingsFromProfile(pp);
                    return;
                }
            } catch (Exception err) {
                Log.w(TAG, "IR(" + irIndex + ")+Depth 640x480@" + fps + "fps failed: " + err.getMessage());
            }
        }

        // USB bandwidth fallback: IR-only (Y8)
        for (int fps : new int[]{STREAM_FPS_HIGH, STREAM_FPS_SAFE, 0}) {
            try (Config config = new Config()) {
                config.enableStream(StreamType.INFRARED, irIndex, STREAM_WIDTH, STREAM_HEIGHT, StreamFormat.Y8, fps);
                try (PipelineProfile pp = pipeline.start(config)) {
                    applyDepthSensorSettingsFromProfile(pp);
                    postBriefToast("IR-only stream active (USB bandwidth limit)");
                    return;
                }
            } catch (Exception err) {
                Log.w(TAG, "IR(" + irIndex + ") only 640x480@" + fps + "fps failed: " + err.getMessage());
            }
        }

        // Final fallback: default resolution IR stream
        try (Config config = new Config()) {
            config.enableStream(StreamType.INFRARED, irIndex, IR_STEREO_FALLBACK_W, IR_STEREO_FALLBACK_H, StreamFormat.Y8, STREAM_FPS_SAFE);
            try (PipelineProfile pp = pipeline.start(config)) {
                applyDepthSensorSettingsFromProfile(pp);
                postBriefToast("IR-only 424x240 active (USB bandwidth limit)");
            }
        }
    }

    private void startIrStereoPipeline(Pipeline pipeline) throws Exception {
        int[][] attempts = new int[][]{
                {STREAM_WIDTH, STREAM_HEIGHT, STREAM_FPS_HIGH},
                {STREAM_WIDTH, STREAM_HEIGHT, STREAM_FPS_SAFE},
                {IR_STEREO_FALLBACK_W, IR_STEREO_FALLBACK_H, STREAM_FPS_HIGH},
                {IR_STEREO_FALLBACK_W, IR_STEREO_FALLBACK_H, STREAM_FPS_SAFE},
                {IR_STEREO_FALLBACK_W, IR_STEREO_FALLBACK_H, 0}
        };
        Exception lastErr = null;
        for (int[] a : attempts) {
            try (Config config = new Config()) {
                config.enableStream(StreamType.INFRARED, 1, a[0], a[1], StreamFormat.Y8, a[2]);
                config.enableStream(StreamType.INFRARED, 2, a[0], a[1], StreamFormat.Y8, a[2]);
                try (PipelineProfile pp = pipeline.start(config)) {
                    applyDepthSensorSettingsFromProfile(pp);
                    return;
                }
            } catch (Exception err) {
                lastErr = err;
                Log.w(TAG, "IR Stereo " + a[0] + "x" + a[1] + "@" + a[2] + "fps failed: " + err.getMessage());
            }
        }
        if (lastErr != null) {
            throw lastErr;
        }
    }

    private void applyDepthSensorSettingsFromProfile(PipelineProfile pp) {
        if (pp == null) {
            return;
        }
        try (Device dev = pp.getDevice()) {
            applyDepthSensorSettingsFromDevice(dev);
        } catch (Exception e) {
            Log.w(TAG, "Could not query DepthSensor settings, keeping fallback " + mDepthScale, e);
        }
    }

    private void applyDepthSensorSettingsFromDevice(Device dev) {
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
                try {
                    float scale = ds.getDepthScale();
                    if (!Float.isNaN(scale) && scale > 0.0f) {
                        mDepthScale = scale;
                    }
                } catch (Exception ignored) {
                }
                try {
                    if (s.supports(Option.EMITTER_ENABLED)) {
                        s.setValue(Option.EMITTER_ENABLED, mDesiredEmitterEnabled ? 1.0f : 0.0f);
                    }
                } catch (Exception e) {
                    Log.w(TAG, "Could not set EMITTER_ENABLED: " + e.getMessage());
                }
                break;
            }
        }
    }

    private void applyEmitterOptionOnCaptureThread(boolean enabled) {
        RsContext ctx = mRsContext;
        if (ctx == null) {
            return;
        }
        try (DeviceList dl = ctx.queryDevices()) {
            if (dl == null || dl.getDeviceCount() <= 0) {
                return;
            }
            try (Device dev = dl.createDevice(0)) {
                if (dev == null) {
                    return;
                }
                List<com.intel.realsense.librealsense.Sensor> sensors = dev.querySensors();
                if (sensors == null) {
                    return;
                }
                for (com.intel.realsense.librealsense.Sensor s : sensors) {
                    if (s != null && s.is(Extension.DEPTH_SENSOR) && s.supports(Option.EMITTER_ENABLED)) {
                        s.setValue(Option.EMITTER_ENABLED, enabled ? 1.0f : 0.0f);
                        Log.i(TAG, "Set D435i EMITTER_ENABLED=" + (enabled ? "1" : "0"));
                        break;
                    }
                }
            }
        } catch (Exception e) {
            Log.w(TAG, "Emitter toggle failed: " + e.getMessage());
        }
    }

    private void startStreamingInternal() {
        final Pipeline pipeline;
        final Align align;
        synchronized (mNativeHandlesLock) {
            if (!mActivityResumed || mIsStreaming || mStreamLoopActive || mPipeline == null || mAlign == null) {
                return;
            }
            pipeline = mPipeline;
            align = mAlign;
        }
        try {
            final String initialProfile = profileKeyForMode(mCurrentMode.get());
            mDesiredProfileKey.set(initialProfile);
            configAndStartPipelineForProfile(pipeline, initialProfile);
            mActiveProfileKey = initialProfile;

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
                    streamLoop(pipeline, align, initialProfile);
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
        synchronized (mLatestDepthLock) {
            mLatestDepthZ16 = null;
            mLatestDepthW = 0;
            mLatestDepthH = 0;
        }
        mLiveFps = 0;
        if (mLiveOverlayView != null) {
            mLiveOverlayView.setCenterDistanceMeters(0.0f);
            mLiveOverlayView.clearTapMeasure();
        }
    }

    // Mutable frame container reused exclusively on RealSenseStreamThread
    private static final class ExtractedFrameData {
        byte[] colorBytes;
        int colorW, colorH;
        boolean hasColor;

        byte[] depthBytes;
        int depthW, depthH;
        float depthScale;
        boolean hasDepth;

        byte[] irLeftBytes;
        int irLeftW, irLeftH;
        boolean hasIrLeft;

        byte[] irRightBytes;
        int irRightW, irRightH;
        boolean hasIrRight;

        byte[] scratchStrideBuf;

        float fx = FALLBACK_FX;
        float fy = FALLBACK_FY;

        void resetFlags() {
            hasColor = false;
            hasDepth = false;
            hasIrLeft = false;
            hasIrRight = false;
        }
    }

    private static byte[] copyPackedFrameBytes(VideoFrame vf, int bpp, byte[] target, ExtractedFrameData holder) {
        int w = vf.getWidth();
        int h = vf.getHeight();
        int rowBytes = w * bpp;
        int packedSize = rowBytes * h;
        int dataSize = vf.getDataSize();
        if (w <= 0 || h <= 0 || dataSize < packedSize) {
            return null;
        }
        if (target == null || target.length < packedSize) {
            target = new byte[packedSize];
        }
        int stride = vf.getStride();
        if (stride <= rowBytes || dataSize == packedSize) {
            vf.getData(target);
            return target;
        }
        // Stride-padded frame: unpack into contiguous row buffer
        if (holder.scratchStrideBuf == null || holder.scratchStrideBuf.length < dataSize) {
            holder.scratchStrideBuf = new byte[dataSize];
        }
        vf.getData(holder.scratchStrideBuf);
        for (int y = 0; y < h; y++) {
            System.arraycopy(holder.scratchStrideBuf, y * stride, target, y * rowBytes, rowBytes);
        }
        return target;
    }

    private void streamLoop(Pipeline pipeline, Align align, String initialProfileKey) {
        String activeProfileKey = initialProfileKey;
        final ExtractedFrameData extracted = new ExtractedFrameData();
        final short[][] depthRing = new short[2][];
        int depthRingSlot = 0;
        long fpsWindowStartMs = System.currentTimeMillis();
        int fpsFrameCount = 0;
        long lastHudRefreshMs = 0L;

        try {
            while (mIsStreaming && !Thread.currentThread().isInterrupted()) {
                // 1) Apply any pending IR Laser Emitter toggle safely on the capture thread
                if (mEmitterDirty.compareAndSet(true, false)) {
                    applyEmitterOptionOnCaptureThread(mDesiredEmitterEnabled);
                }

                // 2) Check for stream profile switch (only restarts pipeline when crossing Color+Depth <-> IR modes)
                String wantedProfile = mDesiredProfileKey.get();
                if (!wantedProfile.equals(activeProfileKey)) {
                    try {
                        pipeline.stop();
                    } catch (Exception stopErr) {
                        Log.w(TAG, "Pipeline stop during profile switch: " + stopErr.getMessage());
                    }
                    synchronized (mLatestDepthLock) {
                        mLatestDepthZ16 = null;
                        mLatestDepthW = 0;
                        mLatestDepthH = 0;
                    }
                    mLiveOverlayView.clearTapMeasure();
                    mLiveOverlayView.setCenterDistanceMeters(0.0f);

                    try {
                        configAndStartPipelineForProfile(pipeline, wantedProfile);
                        activeProfileKey = wantedProfile;
                        mActiveProfileKey = wantedProfile;
                        fpsWindowStartMs = System.currentTimeMillis();
                        fpsFrameCount = 0;
                    } catch (Exception switchErr) {
                        Log.e(TAG, "Profile switch to " + wantedProfile + " failed; reverting to RGB", switchErr);
                        postBriefToast("Mode unavailable on this USB port · Returning to RGB");
                        try {
                            configAndStartPipelineForProfile(pipeline, CameraFeedMode.PROFILE_COLOR_DEPTH);
                            activeProfileKey = CameraFeedMode.PROFILE_COLOR_DEPTH;
                            mActiveProfileKey = CameraFeedMode.PROFILE_COLOR_DEPTH;
                            mCurrentMode.set(CameraFeedMode.RGB);
                            mDesiredProfileKey.set(CameraFeedMode.PROFILE_COLOR_DEPTH);
                            runOnUiThread(new Runnable() {
                                @Override
                                public void run() {
                                    refreshModeUi();
                                    refreshEmitterUi();
                                    updateTopStatusPill();
                                }
                            });
                        } catch (Exception recoverErr) {
                            Log.e(TAG, "Recovery to Color+Depth failed", recoverErr);
                            break;
                        }
                    }
                }

                // 3) Wait for next FrameSet and deterministically copy & close all native frames
                extracted.resetFlags();
                final String currentProfileForExtract = activeProfileKey;

                try (FrameSet frames = pipeline.waitForFrames(1500)) {
                    if (!mIsStreaming || Thread.currentThread().isInterrupted()) {
                        break;
                    }
                    FrameSet workSet = frames;
                    if (CameraFeedMode.PROFILE_COLOR_DEPTH.equals(currentProfileForExtract)) {
                        try {
                            workSet = frames.applyFilter(align);
                        } catch (Exception alignErr) {
                            Log.w(TAG, "Align filter warning: " + alignErr.getMessage());
                            workSet = frames;
                        }
                    }

                    try {
                        if (!mIsStreaming || Thread.currentThread().isInterrupted()) {
                            break;
                        }

                        // RoomTwin 3D Room Scanner keyframe dispatch (uses aligned Color + Depth)
                        if (mIsMapping && CameraFeedMode.PROFILE_COLOR_DEPTH.equals(currentProfileForExtract)) {
                            maybeDispatchKeyframe(workSet);
                        }

                        // Copy raw bytes out of every frame BEFORE FrameSet/Frame.close()
                        workSet.foreach(new FrameCallback() {
                            @Override
                            public void onFrame(Frame f) {
                                if (f == null) {
                                    return;
                                }
                                try (StreamProfile sp = f.getProfile()) {
                                    if (sp == null) {
                                        return;
                                    }
                                    StreamType type = sp.getType();
                                    StreamFormat fmt = sp.getFormat();
                                    int idx = sp.getIndex();

                                    if (type == StreamType.COLOR && fmt == StreamFormat.RGB8 && f.is(Extension.VIDEO_FRAME)) {
                                        VideoFrame vf = f.as(Extension.VIDEO_FRAME);
                                        byte[] buf = copyPackedFrameBytes(vf, 3, extracted.colorBytes, extracted);
                                        if (buf != null) {
                                            extracted.colorBytes = buf;
                                            extracted.colorW = vf.getWidth();
                                            extracted.colorH = vf.getHeight();
                                            extracted.hasColor = true;
                                            float[] intr = extractIntrinsicsOrFallback(vf, extracted.colorW, extracted.colorH);
                                            extracted.fx = intr[0];
                                            extracted.fy = intr[1];
                                        }
                                    } else if (type == StreamType.DEPTH && fmt == StreamFormat.Z16 && f.is(Extension.DEPTH_FRAME)) {
                                        DepthFrame df = f.as(Extension.DEPTH_FRAME);
                                        byte[] buf = copyPackedFrameBytes(df, 2, extracted.depthBytes, extracted);
                                        if (buf != null) {
                                            extracted.depthBytes = buf;
                                            extracted.depthW = df.getWidth();
                                            extracted.depthH = df.getHeight();
                                            float units = df.getUnits();
                                            extracted.depthScale = (!Float.isNaN(units) && units > 0.0f) ? units : mDepthScale;
                                            extracted.hasDepth = true;
                                            if (!extracted.hasColor) {
                                                float[] intr = extractIntrinsicsOrFallback(df, extracted.depthW, extracted.depthH);
                                                extracted.fx = intr[0];
                                                extracted.fy = intr[1];
                                            }
                                        }
                                    } else if (type == StreamType.INFRARED && fmt == StreamFormat.Y8 && f.is(Extension.VIDEO_FRAME)) {
                                        VideoFrame vf = f.as(Extension.VIDEO_FRAME);
                                        if (idx == 2 || (CameraFeedMode.PROFILE_IR_RIGHT.equals(currentProfileForExtract) && idx != 1)) {
                                            byte[] buf = copyPackedFrameBytes(vf, 1, extracted.irRightBytes, extracted);
                                            if (buf != null) {
                                                extracted.irRightBytes = buf;
                                                extracted.irRightW = vf.getWidth();
                                                extracted.irRightH = vf.getHeight();
                                                extracted.hasIrRight = true;
                                            }
                                        } else {
                                            byte[] buf = copyPackedFrameBytes(vf, 1, extracted.irLeftBytes, extracted);
                                            if (buf != null) {
                                                extracted.irLeftBytes = buf;
                                                extracted.irLeftW = vf.getWidth();
                                                extracted.irLeftH = vf.getHeight();
                                                extracted.hasIrLeft = true;
                                            }
                                        }
                                    }
                                } catch (Exception frameErr) {
                                    Log.w(TAG, "Frame extract warning: " + frameErr.getMessage());
                                }
                            }
                        });
                    } finally {
                        if (workSet != null && workSet != frames) {
                            workSet.close();
                        }
                    }
                } catch (Exception waitErr) {
                    if (mIsStreaming) {
                        Log.w(TAG, "Frame wait/process error: " + waitErr.getMessage());
                    }
                    continue;
                }

                if (!mIsStreaming || Thread.currentThread().isInterrupted()) {
                    break;
                }

                // 4) Pure Java rendering & ML dispatch (all native frames already safely closed!)
                short[] depthZ16 = null;
                if (extracted.hasDepth) {
                    depthRingSlot ^= 1;
                    depthZ16 = FrameRenderer.bytesToUnsignedShorts(
                            extracted.depthBytes,
                            extracted.depthW * extracted.depthH,
                            depthRing[depthRingSlot]
                    );
                    depthRing[depthRingSlot] = depthZ16;
                    synchronized (mLatestDepthLock) {
                        mLatestDepthZ16 = depthZ16;
                        mLatestDepthW = extracted.depthW;
                        mLatestDepthH = extracted.depthH;
                        mLatestDepthScale = extracted.depthScale;
                    }
                    float centerMeters = DepthObjectDetector.sampleMedianDepthMeters(
                            depthZ16,
                            extracted.depthW,
                            extracted.depthH,
                            extracted.depthScale,
                            0.5f,
                            0.5f,
                            5
                    );
                    mLiveOverlayView.setCenterDistanceMeters(centerMeters);
                } else {
                    synchronized (mLatestDepthLock) {
                        mLatestDepthZ16 = null;
                        mLatestDepthW = 0;
                        mLatestDepthH = 0;
                    }
                    mLiveOverlayView.setCenterDistanceMeters(0.0f);
                }

                CameraFeedMode mode = mCurrentMode.get();
                Bitmap rendered = renderForMode(mode, extracted, depthZ16);
                if (rendered != null) {
                    final Bitmap displayBitmap = copyToDisplayPingPong(rendered);
                    if (displayBitmap != null) {
                        final int bw = displayBitmap.getWidth();
                        final int bh = displayBitmap.getHeight();
                        runOnUiThread(new Runnable() {
                            @Override
                            public void run() {
                                if (mLiveFeedView != null) {
                                    mLiveFeedView.setImageBitmap(displayBitmap);
                                }
                                if (mLiveOverlayView != null) {
                                    mLiveOverlayView.setVideoAspect(bw, bh);
                                }
                            }
                        });
                    }

                    // Update FPS rolling counter
                    fpsFrameCount++;
                    long now = System.currentTimeMillis();
                    long elapsed = now - fpsWindowStartMs;
                    if (elapsed >= 1000L) {
                        mLiveFps = Math.round((fpsFrameCount * 1000.0f) / (float) elapsed);
                        fpsWindowStartMs = now;
                        fpsFrameCount = 0;
                    }
                    if (now - lastHudRefreshMs >= 500L) {
                        lastHudRefreshMs = now;
                        updateTopStatusPill();
                    }
                }

                // 5) Drop-frame guarded async ML + 3D Depth object detection
                if (mDetectEnabled && mObjectDetector != null) {
                    maybeScheduleDetection(extracted, depthZ16);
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
                closeNativeHandles(align, pipeline);
            }
        }
    }

    private Bitmap renderForMode(CameraFeedMode mode, ExtractedFrameData ex, short[] depthZ16) {
        try {
            switch (mode) {
                case RGB:
                    if (ex.hasColor) {
                        return mFrameRenderer.renderRgb(ex.colorBytes, ex.colorW, ex.colorH);
                    }
                    break;
                case DEPTH_JET:
                    if (depthZ16 != null) {
                        return mFrameRenderer.renderDepthJet(depthZ16, ex.depthW, ex.depthH, ex.depthScale);
                    }
                    break;
                case DEPTH_THERMAL:
                    if (depthZ16 != null) {
                        return mFrameRenderer.renderDepthThermal(depthZ16, ex.depthW, ex.depthH, ex.depthScale);
                    }
                    break;
                case RGB_DEPTH_BLEND:
                    if (ex.hasColor && depthZ16 != null && ex.colorW == ex.depthW && ex.colorH == ex.depthH) {
                        return mFrameRenderer.renderRgbDepthBlend(
                                ex.colorBytes, depthZ16, ex.colorW, ex.colorH, ex.depthScale, BLEND_ALPHA);
                    } else if (ex.hasColor) {
                        return mFrameRenderer.renderRgb(ex.colorBytes, ex.colorW, ex.colorH);
                    }
                    break;
                case RGB_DEPTH_SPLIT:
                    if (ex.hasColor && depthZ16 != null && ex.colorW == ex.depthW && ex.colorH == ex.depthH) {
                        return mFrameRenderer.renderRgbDepthSplit(
                                ex.colorBytes, depthZ16, ex.colorW, ex.colorH, ex.depthScale);
                    } else if (ex.hasColor) {
                        return mFrameRenderer.renderRgb(ex.colorBytes, ex.colorW, ex.colorH);
                    }
                    break;
                case IR_LEFT:
                    if (ex.hasIrLeft) {
                        return mFrameRenderer.renderIrGray(ex.irLeftBytes, ex.irLeftW, ex.irLeftH, true);
                    }
                    break;
                case IR_RIGHT:
                    if (ex.hasIrRight) {
                        return mFrameRenderer.renderIrGray(ex.irRightBytes, ex.irRightW, ex.irRightH, false);
                    } else if (ex.hasIrLeft) {
                        return mFrameRenderer.renderIrGray(ex.irLeftBytes, ex.irLeftW, ex.irLeftH, false);
                    }
                    break;
                case IR_STEREO:
                    if (ex.hasIrLeft && ex.hasIrRight && ex.irLeftW == ex.irRightW && ex.irLeftH == ex.irRightH) {
                        return mFrameRenderer.renderIrStereo(ex.irLeftBytes, ex.irRightBytes, ex.irLeftW, ex.irLeftH);
                    } else if (ex.hasIrLeft) {
                        return mFrameRenderer.renderIrGray(ex.irLeftBytes, ex.irLeftW, ex.irLeftH, false);
                    }
                    break;
                case LIDAR_EDGES:
                    if (depthZ16 != null) {
                        return mFrameRenderer.renderLidarEdges(depthZ16, ex.depthW, ex.depthH, ex.depthScale);
                    }
                    break;
                default:
                    break;
            }
        } catch (Exception e) {
            Log.w(TAG, "Frame render error in mode " + mode + ": " + e.getMessage());
        }
        return null;
    }

    /**
     * Copies FrameRenderer's reused bitmap into a double-buffered ping-pong Bitmap so the UI RenderThread
     * never reads a Bitmap while RealSenseStreamThread is mutating it.
     */
    private Bitmap copyToDisplayPingPong(Bitmap src) {
        if (src == null || src.isRecycled()) {
            return null;
        }
        int w = src.getWidth();
        int h = src.getHeight();
        if (w <= 0 || h <= 0) {
            return null;
        }
        int slot = mDisplaySlot;
        mDisplaySlot = (slot + 1) & 1;

        Bitmap dst = mDisplayBitmaps[slot];
        if (dst == null || dst.isRecycled() || dst.getWidth() != w || dst.getHeight() != h) {
            dst = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
            mDisplayBitmaps[slot] = dst;
            mDisplayCanvases[slot] = new Canvas(dst);
        }
        mDisplayCanvases[slot].drawBitmap(src, 0.0f, 0.0f, null);
        return dst;
    }

    private void maybeScheduleDetection(ExtractedFrameData ex, short[] depthZ16) {
        if (!ex.hasColor && depthZ16 == null) {
            return;
        }
        if (mDetectExecutor.isShutdown()) {
            return;
        }
        if (!mDetectInFlight.compareAndSet(false, true)) {
            return;
        }

        // Snapshot RGB bitmap & depth short[] before dispatching so capture thread can reuse its buffers safely
        final Bitmap rgbSnap;
        if (ex.hasColor) {
            Bitmap renderedRgb = mDetectRgbRenderer.renderRgb(ex.colorBytes, ex.colorW, ex.colorH);
            if (renderedRgb != null) {
                if (mDetectRgbCopy == null
                        || mDetectRgbCopy.isRecycled()
                        || mDetectRgbCopy.getWidth() != renderedRgb.getWidth()
                        || mDetectRgbCopy.getHeight() != renderedRgb.getHeight()) {
                    mDetectRgbCopy = Bitmap.createBitmap(
                            renderedRgb.getWidth(), renderedRgb.getHeight(), Bitmap.Config.ARGB_8888);
                    mDetectRgbCanvas = new Canvas(mDetectRgbCopy);
                }
                mDetectRgbCanvas.drawBitmap(renderedRgb, 0.0f, 0.0f, null);
                rgbSnap = mDetectRgbCopy;
            } else {
                rgbSnap = null;
            }
        } else {
            rgbSnap = null;
        }

        final short[] depthSnap;
        final int dw;
        final int dh;
        final float dScale;
        if (depthZ16 != null && ex.depthW > 0 && ex.depthH > 0) {
            int len = ex.depthW * ex.depthH;
            if (mDetectDepthCopy == null || mDetectDepthCopy.length != len) {
                mDetectDepthCopy = new short[len];
            }
            System.arraycopy(depthZ16, 0, mDetectDepthCopy, 0, Math.min(len, depthZ16.length));
            depthSnap = mDetectDepthCopy;
            dw = ex.depthW;
            dh = ex.depthH;
            dScale = ex.depthScale;
        } else {
            depthSnap = null;
            dw = 0;
            dh = 0;
            dScale = mDepthScale;
        }

        final float fx = ex.fx;
        final float fy = ex.fy;

        try {
            mDetectExecutor.execute(new Runnable() {
                @Override
                public void run() {
                    try {
                        DepthObjectDetector detector = mObjectDetector;
                        if (detector == null || !mDetectEnabled) {
                            return;
                        }
                        List<DepthObjectDetector.Detection> detections =
                                detector.detect(rgbSnap, depthSnap, dw, dh, dScale, fx, fy);
                        if (mCurrentMode.get() == CameraFeedMode.RGB_DEPTH_SPLIT && detections != null && !detections.isEmpty()) {
                            List<DepthObjectDetector.Detection> mapped = new ArrayList<>(detections.size());
                            for (DepthObjectDetector.Detection d : detections) {
                                mapped.add(new DepthObjectDetector.Detection(
                                        d.left * 0.5f,
                                        d.top,
                                        d.right * 0.5f,
                                        d.bottom,
                                        d.label,
                                        d.confidence,
                                        d.distanceMeters,
                                        d.widthMeters,
                                        d.heightMeters,
                                        d.fromMlModel
                                ));
                            }
                            detections = mapped;
                        }
                        if (mLiveOverlayView != null) {
                            mLiveOverlayView.setDetections(detections, mDetectEnabled);
                        }
                    } catch (Throwable t) {
                        Log.w(TAG, "Object detection frame error: " + t.getMessage());
                    } finally {
                        mDetectInFlight.set(false);
                    }
                }
            });
        } catch (RejectedExecutionException e) {
            mDetectInFlight.set(false);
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
                                                String.format(Locale.US, "SCANNING · %dx%d RGB-D · %d FRAMES", outW, outH, res.frameCount),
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

        // Automatically ensure Color + Depth pipeline profile is active for 3D RoomTwin scanning
        CameraFeedMode cur = mCurrentMode.get();
        if (cur.isInfraredMode()) {
            mCurrentMode.set(CameraFeedMode.RGB_DEPTH_BLEND);
            refreshModeUi();
            refreshEmitterUi();
        }
        mDesiredProfileKey.set(CameraFeedMode.PROFILE_COLOR_DEPTH);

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
                                mDesiredProfileKey.set(CameraFeedMode.PROFILE_COLOR_DEPTH);
                                mTxtKeyframeCount.setText(getString(R.string.initial_counter));
                                mBtnToggleMapping.setText(R.string.btn_finish_mapping);
                                mBtnToggleMapping.setBackgroundResource(R.drawable.bg_btn_amber);
                                refreshScanDrawerUi();
                                updateTopStatusPill();
                                showBannerAndToast("3D Scan started · Slowly pan across the room!", false);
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
        refreshScanDrawerUi();
        updateTopStatusPill();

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
        refreshScanDrawerUi();
        updateTopStatusPill();
    }

    // ---- HUD Helpers ----

    private void updateCameraUi(final boolean connected) {
        mCameraConnected = connected;
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                mDisconnectedOverlay.setVisibility(connected ? View.GONE : View.VISIBLE);
                if (!connected && !mIsMapping) {
                    setStatusText(getString(R.string.status_idle), false);
                }
                updateTopStatusPill();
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

    private void postBriefToast(final String message) {
        runOnUiThread(new Runnable() {
            @Override
            public void run() {
                Toast.makeText(MainActivity.this, message, Toast.LENGTH_SHORT).show();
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
