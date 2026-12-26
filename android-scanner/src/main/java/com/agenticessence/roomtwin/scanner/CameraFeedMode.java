package com.agenticessence.roomtwin.scanner;

/**
 * Native Intel RealSense D435i live camera feed modes cycled via single tap.
 */
public enum CameraFeedMode {
    RGB("RGB", "Color Camera", true, false, false, false),
    DEPTH_JET("DEPTH JET", "Colorized Depth", false, true, false, false),
    DEPTH_THERMAL("THERMAL", "Depth Inferno LUT", false, true, false, false),
    RGB_DEPTH_BLEND("RGB + DEPTH", "Aligned Depth Overlay", true, true, false, false),
    RGB_DEPTH_SPLIT("SPLIT VIEW", "RGB | Depth Side-by-Side", true, true, false, false),
    IR_LEFT("IR NIGHT", "Left Infrared (Night Vision)", false, false, true, false),
    IR_RIGHT("IR RIGHT", "Right Infrared", false, false, false, true),
    IR_STEREO("IR STEREO", "Dual Stereo Infrared", false, false, true, true),
    LIDAR_EDGES("LIDAR EDGE", "Depth Contours & Edges", false, true, false, false);

    public static final String PROFILE_COLOR_DEPTH = "COLOR_DEPTH";
    public static final String PROFILE_IR_LEFT = "IR_LEFT";
    public static final String PROFILE_IR_RIGHT = "IR_RIGHT";
    public static final String PROFILE_IR_STEREO = "IR_STEREO";

    private static final CameraFeedMode[] VALUES = values();

    private final String shortLabel;
    private final String subtitle;
    private final boolean needsColor;
    private final boolean needsDepth;
    private final boolean needsIrLeft;
    private final boolean needsIrRight;

    CameraFeedMode(
            String shortLabel,
            String subtitle,
            boolean needsColor,
            boolean needsDepth,
            boolean needsIrLeft,
            boolean needsIrRight
    ) {
        this.shortLabel = shortLabel;
        this.subtitle = subtitle;
        this.needsColor = needsColor;
        this.needsDepth = needsDepth;
        this.needsIrLeft = needsIrLeft;
        this.needsIrRight = needsIrRight;
    }

    public String getShortLabel() {
        return shortLabel;
    }

    public String getSubtitle() {
        return subtitle;
    }

    public boolean needsColor() {
        return needsColor;
    }

    public boolean needsDepth() {
        return needsDepth;
    }

    public boolean needsIrLeft() {
        return needsIrLeft;
    }

    public boolean needsIrRight() {
        return needsIrRight;
    }

    public boolean isInfraredMode() {
        return needsIrLeft || needsIrRight;
    }

    /**
     * Returns the RealSense pipeline stream profile key required by this mode.
     * All Color/Depth/LiDAR modes share {@link #PROFILE_COLOR_DEPTH} so switching among
     * them is instant with zero pipeline restart. Infrared modes return distinct keys so
     * the capture thread cleanly enables the required IR sensor(s) + optional Depth.
     */
    public String getStreamProfileKey() {
        if (needsIrLeft && needsIrRight) {
            return PROFILE_IR_STEREO;
        }
        if (needsIrLeft) {
            return PROFILE_IR_LEFT;
        }
        if (needsIrRight) {
            return PROFILE_IR_RIGHT;
        }
        return PROFILE_COLOR_DEPTH;
    }

    public CameraFeedMode next() {
        return VALUES[(ordinal() + 1) % VALUES.length];
    }
}
