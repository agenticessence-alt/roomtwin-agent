package com.agenticessence.roomtwin.scanner;

import android.util.Base64;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.ConnectException;
import java.net.HttpURLConnection;
import java.net.SocketTimeoutException;
import java.net.URL;
import java.net.UnknownHostException;
import java.nio.charset.StandardCharsets;

/**
 * Pure-stdlib HTTP/JSON client for RoomTwin Agent's /api/scanner/ingest/* endpoints.
 */
public final class IngestClient {

    public static final String DEFAULT_BACKEND_URL = "http://127.0.0.1:8090";

    private static final int CONNECT_TIMEOUT_MS = 5000;
    private static final int FRAME_READ_TIMEOUT_MS = 10000;
    private static final int FINISH_READ_TIMEOUT_MS = 60000;

    public static final class StartResult {
        public final boolean ok;
        public final String ingestId;
        public final String scanName;
        public final String error;

        StartResult(boolean ok, String ingestId, String scanName, String error) {
            this.ok = ok;
            this.ingestId = ingestId;
            this.scanName = scanName;
            this.error = error;
        }
    }

    public static final class FrameResult {
        public final boolean ok;
        public final String ingestId;
        public final int frameCount;
        public final int pointsAccumulated;
        public final String error;

        FrameResult(boolean ok, String ingestId, int frameCount, int pointsAccumulated, String error) {
            this.ok = ok;
            this.ingestId = ingestId;
            this.frameCount = frameCount;
            this.pointsAccumulated = pointsAccumulated;
            this.error = error;
        }
    }

    public static final class FinishResult {
        public final boolean ok;
        public final String scanId;
        public final int pointCount;
        public final int objectCount;
        public final int frameCount;
        public final String error;

        FinishResult(boolean ok, String scanId, int pointCount, int objectCount, int frameCount, String error) {
            this.ok = ok;
            this.scanId = scanId;
            this.pointCount = pointCount;
            this.objectCount = objectCount;
            this.frameCount = frameCount;
            this.error = error;
        }
    }

    private static final class HttpResult {
        final int statusCode;
        final String body;
        final String transportError;

        HttpResult(int statusCode, String body, String transportError) {
            this.statusCode = statusCode;
            this.body = body;
            this.transportError = transportError;
        }
    }

    public static String normalizeBaseUrl(String rawUrl) {
        if (rawUrl == null) {
            return DEFAULT_BACKEND_URL;
        }
        String trimmed = rawUrl.trim();
        if (trimmed.isEmpty()) {
            return DEFAULT_BACKEND_URL;
        }
        if (!trimmed.startsWith("http://") && !trimmed.startsWith("https://")) {
            trimmed = "http://" + trimmed;
        }
        while (trimmed.endsWith("/") && trimmed.length() > "http://".length()) {
            trimmed = trimmed.substring(0, trimmed.length() - 1);
        }
        return trimmed;
    }

    public StartResult startSession(String rawBaseUrl, String scanName) {
        String baseUrl = normalizeBaseUrl(rawBaseUrl);
        try {
            JSONObject payload = new JSONObject();
            payload.put("scan_name", (scanName == null || scanName.trim().isEmpty()) ? "android_d435i" : scanName.trim());

            HttpResult res = postJson(baseUrl + "/api/scanner/ingest/start", payload, CONNECT_TIMEOUT_MS, FRAME_READ_TIMEOUT_MS);
            if (res.transportError != null) {
                return new StartResult(false, null, null, res.transportError);
            }
            JSONObject json = parseJsonObject(res.body);
            boolean ok = res.statusCode >= 200 && res.statusCode < 300 && json != null && json.optBoolean("ok", false);
            if (!ok) {
                String msg = extractError(json, res.statusCode, res.body);
                return new StartResult(false, null, null, msg);
            }
            String ingestId = json.optString("ingest_id", "");
            if (ingestId.isEmpty()) {
                return new StartResult(false, null, null, "Backend returned empty ingest_id");
            }
            return new StartResult(true, ingestId, json.optString("scan_name", "android_d435i"), null);
        } catch (Exception e) {
            return new StartResult(false, null, null, "Failed to start ingest: " + e.getMessage());
        }
    }

    public FrameResult sendFrame(
            String rawBaseUrl,
            String ingestId,
            int width,
            int height,
            float fx,
            float fy,
            float cx,
            float cy,
            float depthScale,
            float poseYawDeg,
            float posePitchDeg,
            float poseRollDeg,
            float[] poseXyz,
            byte[] depthU16Bytes,
            byte[] rgbBytes
    ) {
        String baseUrl = normalizeBaseUrl(rawBaseUrl);
        try {
            JSONObject payload = new JSONObject();
            payload.put("ingest_id", ingestId);
            payload.put("width", width);
            payload.put("height", height);
            payload.put("fx", (double) fx);
            payload.put("fy", (double) fy);
            payload.put("cx", (double) cx);
            payload.put("cy", (double) cy);
            payload.put("depth_scale", (double) depthScale);
            payload.put("pose_yaw_deg", (double) poseYawDeg);
            payload.put("pose_pitch_deg", (double) posePitchDeg);
            payload.put("pose_roll_deg", (double) poseRollDeg);

            JSONArray xyzArr = new JSONArray();
            if (poseXyz != null && poseXyz.length >= 3) {
                xyzArr.put((double) poseXyz[0]);
                xyzArr.put((double) poseXyz[1]);
                xyzArr.put((double) poseXyz[2]);
            } else {
                xyzArr.put(0.0);
                xyzArr.put(1.15);
                xyzArr.put(0.0);
            }
            payload.put("pose_xyz", xyzArr);
            payload.put("depth_u16_b64", Base64.encodeToString(depthU16Bytes, Base64.NO_WRAP));
            payload.put("rgb_b64", Base64.encodeToString(rgbBytes, Base64.NO_WRAP));

            HttpResult res = postJson(baseUrl + "/api/scanner/ingest/frame", payload, CONNECT_TIMEOUT_MS, FRAME_READ_TIMEOUT_MS);
            if (res.transportError != null) {
                return new FrameResult(false, ingestId, 0, 0, res.transportError);
            }
            JSONObject json = parseJsonObject(res.body);
            boolean ok = res.statusCode >= 200 && res.statusCode < 300 && json != null && json.optBoolean("ok", false);
            if (!ok) {
                return new FrameResult(false, ingestId, 0, 0, extractError(json, res.statusCode, res.body));
            }
            return new FrameResult(
                    true,
                    json.optString("ingest_id", ingestId),
                    json.optInt("frame_count", 0),
                    json.optInt("points_accumulated", 0),
                    null
            );
        } catch (Exception e) {
            return new FrameResult(false, ingestId, 0, 0, "Frame upload error: " + e.getMessage());
        }
    }

    public FinishResult finishSession(String rawBaseUrl, String ingestId) {
        String baseUrl = normalizeBaseUrl(rawBaseUrl);
        try {
            JSONObject payload = new JSONObject();
            payload.put("ingest_id", ingestId);

            HttpResult res = postJson(baseUrl + "/api/scanner/ingest/finish", payload, CONNECT_TIMEOUT_MS, FINISH_READ_TIMEOUT_MS);
            if (res.transportError != null) {
                return new FinishResult(false, null, 0, 0, 0, res.transportError);
            }
            JSONObject json = parseJsonObject(res.body);
            boolean ok = res.statusCode >= 200 && res.statusCode < 300 && json != null && json.optBoolean("ok", false);
            if (!ok) {
                return new FinishResult(false, null, 0, 0, 0, extractError(json, res.statusCode, res.body));
            }
            return new FinishResult(
                    true,
                    json.optString("scan_id", ""),
                    json.optInt("point_count", 0),
                    json.optInt("object_count", 0),
                    json.optInt("frame_count", 0),
                    null
            );
        } catch (Exception e) {
            return new FinishResult(false, null, 0, 0, 0, "Finish error: " + e.getMessage());
        }
    }

    private HttpResult postJson(String urlString, JSONObject payload, int connectTimeoutMs, int readTimeoutMs) {
        HttpURLConnection conn = null;
        try {
            URL url = new URL(urlString);
            conn = (HttpURLConnection) url.openConnection();
            conn.setRequestMethod("POST");
            conn.setConnectTimeout(connectTimeoutMs);
            conn.setReadTimeout(readTimeoutMs);
            conn.setDoOutput(true);
            conn.setRequestProperty("Content-Type", "application/json; charset=utf-8");
            conn.setRequestProperty("Accept", "application/json");

            byte[] bodyBytes = payload.toString().getBytes(StandardCharsets.UTF_8);
            conn.setFixedLengthStreamingMode(bodyBytes.length);
            try (OutputStream os = conn.getOutputStream()) {
                os.write(bodyBytes);
                os.flush();
            }

            int statusCode = conn.getResponseCode();
            InputStream stream = (statusCode >= 200 && statusCode < 400)
                    ? conn.getInputStream()
                    : conn.getErrorStream();
            String body = readStream(stream);
            return new HttpResult(statusCode, body, null);
        } catch (ConnectException e) {
            return new HttpResult(0, "", "Backend not reachable at " + urlString + " — start RoomTwin (./start.sh) first");
        } catch (SocketTimeoutException e) {
            return new HttpResult(0, "", "Backend timed out at " + urlString);
        } catch (UnknownHostException e) {
            return new HttpResult(0, "", "Unknown host in URL: " + urlString);
        } catch (IOException e) {
            return new HttpResult(0, "", "Network error (" + urlString + "): " + e.getMessage());
        } finally {
            if (conn != null) {
                conn.disconnect();
            }
        }
    }

    private static String readStream(InputStream stream) throws IOException {
        if (stream == null) {
            return "";
        }
        StringBuilder sb = new StringBuilder();
        try (BufferedReader reader = new BufferedReader(new InputStreamReader(stream, StandardCharsets.UTF_8))) {
            String line;
            while ((line = reader.readLine()) != null) {
                sb.append(line);
            }
        }
        return sb.toString();
    }

    private static JSONObject parseJsonObject(String raw) {
        if (raw == null || raw.trim().isEmpty()) {
            return null;
        }
        try {
            return new JSONObject(raw);
        } catch (Exception ignored) {
            return null;
        }
    }

    private static String extractError(JSONObject json, int statusCode, String rawBody) {
        if (json != null) {
            String err = json.optString("error", "");
            if (!err.isEmpty()) {
                return err;
            }
            String msg = json.optString("message", "");
            if (!msg.isEmpty()) {
                return msg;
            }
            String detail = json.optString("detail", "");
            if (!detail.isEmpty()) {
                return detail;
            }
        }
        if (rawBody != null && !rawBody.trim().isEmpty()) {
            return "HTTP " + statusCode + ": " + rawBody.trim();
        }
        return "HTTP " + statusCode;
    }
}
