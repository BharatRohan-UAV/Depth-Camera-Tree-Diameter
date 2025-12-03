#!/usr/bin/env python3
import os
import sys
import csv
import numpy as np
import pyzed.sl as sl
import cv2


# ---------- CONFIG ----------
DEFAULT_SVO_PATH = "input.svo2"

SLOWDOWN_MS   = 100   # playback delay (ms)
MIN_AREA      = 50    # ignore very small blobs
LINE_STEP     = 20    # vertical step between horizontal measurement lines
OUTPUT_DIR    = "output_png"  # where png_id_i images will be saved
BORDER        = 50    # black border thickness on all sides
X_PRUNE_FRAC  = 0.3  # blacken 20% from left and right
CSV_PATH      = os.path.join(OUTPUT_DIR, "diameters.csv")
# ----------------------------


def correct_diameter(d):
    """Apply learned linear correction to a raw diameter (in meters)."""
    if d is None or not np.isfinite(d):
        return None
    return 1.1990795068713689 * d + 0.07023453852926485


def segment_red_hsv(frame_bgr,
                    lower1=(0, 150, 100),
                    upper1=(10, 255, 255),
                    lower2=(170, 150, 100),
                    upper2=(179, 255, 255)):
    """
    Segment red/orange pixels in a BGR frame using HSV ranges.
    All tuples are (H, S, V) with values in [0, 255].
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    lower1 = np.array(lower1, dtype=np.uint8)
    upper1 = np.array(upper1, dtype=np.uint8)
    lower2 = np.array(lower2, dtype=np.uint8)
    upper2 = np.array(upper2, dtype=np.uint8)

    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    mask = cv2.bitwise_or(mask1, mask2)

    segmented = cv2.bitwise_and(frame_bgr, frame_bgr, mask=mask)
    return segmented, mask


def main():
    # ----- Args -----
    if len(sys.argv) >= 2:
        svo_path = sys.argv[1]
    else:
        svo_path = DEFAULT_SVO_PATH

    if not os.path.isfile(svo_path):
        print(f"[ERROR] SVO file not found: {svo_path}")
        sys.exit(1)

    print(f"[INFO] Input SVO: {svo_path}")

    # ----- Open ZED in SVO playback mode -----
    init_params = sl.InitParameters()
    init_params.set_from_svo_file(svo_path)
    init_params.svo_real_time_mode = False
    init_params.depth_mode = sl.DEPTH_MODE.NEURAL
    init_params.coordinate_units = sl.UNIT.METER

    zed = sl.Camera()
    status = zed.open(init_params)
    if status != sl.ERROR_CODE.SUCCESS:
        print(f"[ERROR] Cannot open SVO: {status}")
        sys.exit(1)

    cam_info = zed.get_camera_information()
    cam_conf = cam_info.camera_configuration
    width = cam_conf.resolution.width
    height = cam_conf.resolution.height
    fps = float(cam_conf.fps)

    print(f"[INFO] SVO resolution: {width}x{height} @ {fps} FPS")

    # Camera intrinsics (left camera)
    calib = cam_info.camera_configuration.calibration_parameters
    left_cam = calib.left_cam
    fx = left_cam.fx
    fy = left_cam.fy
    cx = left_cam.cx
    cy = left_cam.cy
    print(f"[INFO] Intrinsics: fx={fx}, fy={fy}, cx={cx}, cy={cy}")

    res = sl.Resolution(width, height)

    # Colorized depth view buffer (BGRA 8-bit)
    depth_view = sl.Mat(width, height, sl.MAT_TYPE.U8_C4)
    # True depth buffer (F32, meters)
    depth_mat = sl.Mat(width, height, sl.MAT_TYPE.F32_C1)

    runtime = sl.RuntimeParameters()
    frame_idx = 0

    print("[INFO] Starting SVO playback with segmentation + metric lengths...")

    # ---------- Zones / bands (based on FULL frame width) ----------
    # X zones (percentages):
    # C_left(19.5%) | B_left(14.5%) | A_left(14.5%) | MID(5%) |
    # A_right(14.5%) | B_right(14.5%) | C_right(19.5%)
    x_175 = int(width * 0.195)                                # C_left end
    x_30  = int(width * (0.195 + 0.145))                      # B_left end
    x_425 = int(width * (0.195 + 0.145 + 0.145))              # A_left end = MID start
    x_575 = int(width * (0.195 + 0.145 + 0.145 + 0.05))       # MID end = A_right start
    x_70  = int(width * (0.195 + 0.145 + 0.145 + 0.05 + 0.145))
    x_825 = int(width * (0.195 + 0.145 + 0.145 + 0.05 + 0.145 + 0.145))

    # Y bands:
    # - Prune band: keep central 30% (35%–65%)
    # - Trigger band: use only central 10% (45–55%) for avg_y start/end logic
    y_prune_top    = int(height * 0.40)
    y_prune_bottom = int(height * 0.60)

    y_trigger_top    = int(height * 0.45)
    y_trigger_bottom = int(height * 0.55)

    collecting = False
    collect_start_frame = None
    episode_frames = []         # list of dicts with per-frame data
    # 'A'/'B'/'C' -> (candidate_img, raw_diam, corrected_diam)
    zone_candidates = {}
    png_counter = 0

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Ensure CSV exists with header
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["tree_id", "diameter_raw_m", "diameter_corrected_m"])

    # ----- helper: build candidate PNG (not saved) up to a given end_idx -----
    def build_candidate(end_idx, png_id_label):
        if not episode_frames:
            return None, None, None

        subset = [f for f in episode_frames if collect_start_frame <= f["idx"] <= end_idx]
        if not subset:
            return None, None, None

        # Aggregate lengths per row
        per_row_px = {}        # row -> [px...]
        per_row_m_raw = {}     # row -> [m_raw...]
        per_row_m_corr = {}    # row -> [m_corr...]

        for f in subset:
            for row, pix in f["lengths_px"].items():
                per_row_px.setdefault(row, []).append(pix)
            for row, m_raw in f["lengths_m_raw"].items():
                per_row_m_raw.setdefault(row, []).append(m_raw)
            for row, m_corr in f["lengths_m_corr"].items():
                per_row_m_corr.setdefault(row, []).append(m_corr)

        if not per_row_px:
            return None, None, None

        median_px = {row: float(np.median(vals)) for row, vals in per_row_px.items()}
        median_m_raw = {}
        median_m_corr = {}

        for row, vals in per_row_m_raw.items():
            vals_clean = [v for v in vals if v is not None and np.isfinite(v) and v > 0]
            if vals_clean:
                median_m_raw[row] = float(np.median(vals_clean))

        for row, vals in per_row_m_corr.items():
            vals_clean = [v for v in vals if v is not None and np.isfinite(v) and v > 0]
            if vals_clean:
                median_m_corr[row] = float(np.median(vals_clean))

        # Choose frame closest to mid index
        mid_frame_idx = (collect_start_frame + end_idx) // 2
        chosen = min(subset, key=lambda f: abs(f["idx"] - mid_frame_idx))

        chosen_img = chosen["frame"].copy()
        chosen_bbox = chosen["bbox"]
        chosen_lines = chosen["lines"]

        # Draw bbox
        if chosen_bbox is not None:
            x_b, y_b, w_b, h_b = chosen_bbox
            cv2.rectangle(
                chosen_img,
                (x_b, y_b),
                (x_b + w_b, y_b + h_b),
                (0, 255, 0),
                2,
            )

        # Draw lines with median px/m (corrected) + collect midpoints
        mid_pts_png = []
        for row, x_left, x_right in chosen_lines:
            if row not in median_px:
                continue

            mpx = median_px[row]
            mm_corr = median_m_corr.get(row, None)

            cv2.line(
                chosen_img,
                (x_left, row),
                (x_right, row),
                (255, 0, 0),
                1,
                cv2.LINE_AA,
            )
            tick_half = 3
            cv2.line(
                chosen_img,
                (x_left, row - tick_half),
                (x_left, row + tick_half),
                (255, 0, 0),
                1,
                cv2.LINE_AA,
            )
            cv2.line(
                chosen_img,
                (x_right, row - tick_half),
                (x_right, row + tick_half),
                (255, 0, 0),
                1,
                cv2.LINE_AA,
            )

            mid_x_line = (x_left + x_right) // 2
            mid_pts_png.append((mid_x_line, row))

            if mm_corr is not None:
                label = f"{mpx:.1f}px / {mm_corr:.3f}m"
            else:
                label = f"{mpx:.1f}px"
            cv2.putText(
                chosen_img,
                label,
                (mid_x_line - 80, row - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # Polyline through midpoints
        if len(mid_pts_png) >= 2:
            pts_png = np.array(
                [[int(mx), int(ry)] for (mx, ry) in mid_pts_png],
                dtype=np.int32,
            )
            cv2.polylines(
                chosen_img,
                [pts_png],
                isClosed=False,
                color=(0, 255, 255),
                thickness=2,
                lineType=cv2.LINE_AA,
            )

        # Big white ID text
        id_text = f"ID: {png_id_label}"
        cv2.putText(
            chosen_img,
            id_text,
            (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )

        # ---- DIAMETER TEXT (average of all lengths in this PNG) ----
        diameter_raw_value = None
        diameter_corr_value = None
        diameter_px = None

        # Raw metric diameter (for CSV only)
        if median_m_raw:
            all_raw = [v for v in median_m_raw.values() if np.isfinite(v) and v > 0]
            if all_raw:
                diameter_raw_value = float(np.mean(all_raw))

        # Corrected metric diameter (what we show on PNG)
        if median_m_corr:
            all_corr = [v for v in median_m_corr.values() if np.isfinite(v) and v > 0]
            if all_corr:
                diameter_corr_value = float(np.mean(all_corr))

        # Fallback to pixel medians if no metric at all
        if not median_m_corr and median_px:
            all_px = [v for v in median_px.values() if np.isfinite(v) and v > 0]
            if all_px:
                diameter_px = float(np.mean(all_px))

        if diameter_corr_value is not None:
            diameter_text = f"DIAMETER = {diameter_corr_value:.3f}m"
        elif diameter_px is not None:
            diameter_text = f"DIAMETER = {diameter_px:.1f}px"
        else:
            diameter_text = None

        if diameter_text is not None:
            cv2.putText(
                chosen_img,
                diameter_text,
                (30, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return chosen_img, diameter_raw_value, diameter_corr_value

    # ----- helper: select which candidate to actually save -----
    def select_final_candidate(candidates_dict):
        zones_present = sorted(candidates_dict.keys())  # subset of ['A','B','C']
        n = len(zones_present)
        if n == 0:
            return None

        # 3 pngs → publish A end
        if n == 3:
            if 'A' in candidates_dict:
                return candidates_dict['A']
            if 'B' in candidates_dict:
                return candidates_dict['B']
            return candidates_dict[zones_present[0]]

        # 2 pngs → publish B end (if exists), else A
        if n == 2:
            if 'B' in candidates_dict:
                return candidates_dict['B']
            if 'A' in candidates_dict:
                return candidates_dict['A']
            return candidates_dict[zones_present[0]]

        # 1 png → publish A if present, else the only one
        only_zone = zones_present[0]
        if 'A' in candidates_dict:
            return candidates_dict['A']
        return candidates_dict[only_zone]

    # ----- Main loop -----
    while True:
        err = zed.grab(runtime)
        if err == sl.ERROR_CODE.SUCCESS:
            # 1) Get colorized depth image and true depth
            zed.retrieve_image(depth_view, sl.VIEW.DEPTH, sl.MEM.CPU, res)
            zed.retrieve_measure(depth_mat, sl.MEASURE.DEPTH)

            bgra = depth_view.get_data()         # (H, W, 4), uint8

            # Flip SVO feed horizontally (mirror image)
            frame = cv2.flip(bgra[..., :3], 1)   # BGR for OpenCV, left↔right flipped

            # Flip depth the same way so geometry stays consistent
            depth = depth_mat.get_data().copy()  # (H, W), float32 meters
            depth = cv2.flip(depth, 1)


            # ---- PRUNING ----

            # VERTICAL: keep ONLY central 60% band (20–80%), black everything else
            frame[:y_prune_top, :, :] = 0
            frame[y_prune_bottom:, :, :] = 0
            depth[:y_prune_top, :] = 0.0
            depth[y_prune_bottom:, :] = 0.0

            # HORIZONTAL: blacken 20% from left and right
            x_prune_left = int(width * X_PRUNE_FRAC)
            x_prune_right = int(width * (1.0 - X_PRUNE_FRAC))
            frame[:, :x_prune_left, :] = 0
            frame[:, x_prune_right:, :] = 0
            depth[:, :x_prune_left] = 0.0
            depth[:, x_prune_right:] = 0.0

            # BORDER: add 50px black border on all sides
            frame[:BORDER, :, :] = 0
            frame[height - BORDER:, :, :] = 0
            frame[:, :BORDER, :] = 0
            frame[:, width - BORDER:, :] = 0

            depth[:BORDER, :] = 0.0
            depth[height - BORDER:, :] = 0.0
            depth[:, :BORDER] = 0.0
            depth[:, width - BORDER:] = 0.0

            # 2) Segment red/orange pixels
            segmented, mask = segment_red_hsv(
                frame,
                lower1=(0, 150, 80),
                upper1=(15, 255, 255),
                lower2=(170, 150, 80),
                upper2=(179, 255, 255),
            )

            # 3) Clean mask
            kernel = np.ones((3, 3), np.uint8)
            mask_clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            mask_clean = cv2.dilate(mask_clean, kernel, iterations=1)

            # 4) Tight bounding box from warm pixels (no contours)
            display_frame = frame.copy()

            midpoints_frame = []               # (mid_x, row)
            frame_lines = []                   # (row, x_left, x_right)
            frame_line_lengths_px = []         # (row, pixel_length)
            frame_line_lengths_m_raw = []      # (row, length_m_raw)
            frame_line_lengths_m_corr = []     # (row, length_m_corr)
            bbox = None

            ys, xs = np.where(mask_clean > 0)
            if xs.size > 0:
                area = xs.size
                if area > MIN_AREA:
                    x_min = int(xs.min())
                    x_max = int(xs.max())
                    y_min = int(ys.min())
                    y_max = int(ys.max())
                    w = x_max - x_min + 1
                    h = y_max - y_min + 1

                    x = x_min
                    y = y_min
                    bbox = (x, y, w, h)

                    # Draw tight bounding box
                    cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                    # ----- Approximate bbox size in meters (raw, for info only) -----
                    width_m = None
                    height_m = None

                    # Width: use middle row of bbox (endpoints approach)
                    mid_row = y + h // 2
                    if 0 <= mid_row < height:
                        row_vals_mid = mask_clean[mid_row, x:x + w]
                        idx_mid = np.where(row_vals_mid > 0)[0]
                        if idx_mid.size > 1:
                            lx_mid = x + idx_mid[0]
                            rx_mid = x + idx_mid[-1]
                            Z1_mid = float(depth[mid_row, lx_mid])
                            Z2_mid = float(depth[mid_row, rx_mid])
                            if np.isfinite(Z1_mid) and np.isfinite(Z2_mid) and Z1_mid > 0 and Z2_mid > 0:
                                X1_mid = (lx_mid - cx) * Z1_mid / fx
                                Y1_mid = (mid_row - cy) * Z1_mid / fy
                                X2_mid = (rx_mid - cx) * Z2_mid / fx
                                Y2_mid = (mid_row - cy) * Z2_mid / fy
                                dx_mid = X2_mid - X1_mid
                                dy_mid = Y2_mid - Y1_mid
                                dz_mid = Z2_mid - Z1_mid
                                width_m = np.sqrt(dx_mid*dx_mid + dy_mid*dy_mid + dz_mid*dz_mid)

                    # Height: use middle column of bbox
                    mid_col = x + w // 2
                    if 0 <= mid_col < width:
                        col_vals = mask_clean[y:y + h, mid_col]
                        idx_col = np.where(col_vals > 0)[0]
                        if idx_col.size > 1:
                            ty = y + idx_col[0]
                            by = y + idx_col[-1]
                            Z1_h = float(depth[ty, mid_col])
                            Z2_h = float(depth[by, mid_col])
                            if np.isfinite(Z1_h) and np.isfinite(Z2_h) and Z1_h > 0 and Z2_h > 0:
                                X1_h = (mid_col - cx) * Z1_h / fx
                                Y1_h = (ty - cy) * Z1_h / fy
                                X2_h = (mid_col - cx) * Z2_h / fx
                                Y2_h = (by - cy) * Z2_h / fy
                                dx_h = X2_h - X1_h
                                dy_h = Y2_h - Y1_h
                                dz_h = Z2_h - Z1_h
                                height_m = np.sqrt(dx_h*dx_h + dy_h*dy_h + dz_h*dz_h)

                    # Text for bbox size (pixels + meters if available)
                    parts = [f"L: {w}px", f"H: {h}px"]
                    if width_m is not None:
                        parts[0] += f" / {width_m:.3f}m"
                    if height_m is not None:
                        parts[1] += f" / {height_m:.3f}m"
                    text_box1 = parts[0]
                    text_box2 = parts[1]

                    text_x = x
                    text_y1 = y - 20 if y - 20 > 20 else y + h + 20
                    text_y2 = text_y1 + 15

                    cv2.putText(
                        display_frame,
                        text_box1,
                        (text_x, text_y1),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        display_frame,
                        text_box2,
                        (text_x, text_y2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )

                    # ----- Horizontal measurement lines (CONFINED TO BBOX) -----
                    height_mask, width_mask = mask_clean.shape
                    y_start = max(y, 0)
                    y_end = min(y + h, height_mask)

                    for row in range(y_start, y_end, LINE_STEP):
                        row_vals = mask_clean[row, x:x + w]
                        warm_offsets = np.where(row_vals > 0)[0]
                        if warm_offsets.size == 0:
                            continue

                        # All warm pixel x-positions in this row (abs coordinates)
                        us = x + warm_offsets

                        # Pixel length from min/max warm pixel
                        x_left = int(us.min())
                        x_right = int(us.max())
                        pixel_length = x_right - x_left + 1

                        # --------- STABILIZED METRIC DIAMETER (raw + corrected) ---------
                        pts_3d = []
                        for u in us:
                            Z = float(depth[row, u])
                            if not np.isfinite(Z):
                                continue
                            if Z < 0.1 or Z > 5.0:
                                continue

                            Xw = (u - cx) * Z / fx
                            Yw = (row - cy) * Z / fy
                            pts_3d.append((u, Xw, Yw, Z))

                        length_m_raw = None
                        length_m_corr = None

                        # require enough valid depth samples
                        if len(pts_3d) >= 6:
                            # sort by pixel index, keep central 60% (remove edge noise)
                            pts_3d.sort(key=lambda p: p[0])
                            n = len(pts_3d)
                            cut_l = int(n * 0.2)
                            cut_r = int(n * 0.8)
                            core = pts_3d[cut_l:cut_r]

                            if len(core) >= 4:
                                # compute farthest 3D pair in the core region
                                max_dist = 0.0
                                for i in range(len(core)):
                                    _, X1, Y1, Z1 = core[i]
                                    for j in range(i + 1, len(core)):
                                        _, X2, Y2, Z2 = core[j]
                                        dx = X2 - X1
                                        dy = Y2 - Y1
                                        dz = Z2 - Z1
                                        dist = dx*dx + dy*dy + dz*dz
                                        if dist > max_dist:
                                            max_dist = dist

                                length_m_raw = float(np.sqrt(max_dist))
                                length_m_corr = correct_diameter(length_m_raw)

                        # Draw thin horizontal line (blue) inside bbox
                        cv2.line(
                            display_frame,
                            (x_left, row),
                            (x_right, row),
                            (255, 0, 0),
                            1,
                            cv2.LINE_AA,
                        )

                        # Small ticks
                        tick_half = 3
                        cv2.line(
                            display_frame,
                            (x_left, row - tick_half),
                            (x_left, row + tick_half),
                            (255, 0, 0),
                            1,
                            cv2.LINE_AA,
                        )
                        cv2.line(
                            display_frame,
                            (x_right, row - tick_half),
                            (x_right, row + tick_half),
                            (255, 0, 0),
                            1,
                            cv2.LINE_AA,
                        )

                        # Label at mid-point (per-frame, use corrected if available)
                        mid_x = (x_left + x_right) // 2
                        if length_m_corr is not None:
                            label = f"{pixel_length}px / {length_m_corr:.3f}m"
                        else:
                            label = f"{pixel_length}px"
                        cv2.putText(
                            display_frame,
                            label,
                            (mid_x - 60, row - 5),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.4,
                            (255, 0, 0),
                            1,
                            cv2.LINE_AA,
                        )

                        # Store data for this frame (for temporal medians)
                        midpoints_frame.append((mid_x, row))
                        frame_lines.append((row, x_left, x_right))
                        frame_line_lengths_px.append((row, pixel_length))
                        frame_line_lengths_m_raw.append((row, length_m_raw))
                        frame_line_lengths_m_corr.append((row, length_m_corr))

            # ----- Join midpoints with a polyline (live view) -----
            avg_x = None
            avg_y = None
            if len(midpoints_frame) >= 2:
                pts = np.array(
                    [[int(mx), int(ry)] for (mx, ry) in midpoints_frame],
                    dtype=np.int32,
                )
                cv2.polylines(
                    display_frame,
                    [pts],
                    isClosed=False,
                    color=(0, 255, 255),
                    thickness=1,
                    lineType=cv2.LINE_AA,
                )

                xs_mid = [p[0] for p in midpoints_frame]
                ys_mid = [p[1] for p in midpoints_frame]
                avg_x = float(np.mean(xs_mid))
                avg_y = float(np.mean(ys_mid))

            # ----- Zone logic + episode accumulation -----
                in_mid_y_band = False
                in_start_A = in_start_B = in_start_C = False
                in_end_A = in_end_B = in_end_C = False

                if avg_x is not None and avg_y is not None:
                    # Trigger band is 45–55% of height
                    in_mid_y_band = (y_trigger_top < avg_y < y_trigger_bottom)

                    # Use a mirrored X for logical left/right so that
                    # start is on "logical left" and end is on "logical right"
                    logic_x = width - 1 - avg_x

                    # START zones on logical LEFT (C | B | A)
                    in_start_C = (logic_x < x_175)
                    in_start_B = (x_175 <= logic_x < x_30)
                    in_start_A = (x_30 <= logic_x < x_425)

                    # END zones on logical RIGHT (A | B | C)
                    in_end_A = (x_575 <= logic_x < x_70)
                    in_end_B = (x_70 <= logic_x < x_825)
                    in_end_C = (logic_x >= x_825)



            # START priority: C > B > A
            if avg_x is not None and avg_y is not None:
                if not collecting and in_mid_y_band:
                    start_zone_name = None
                    if in_start_C:
                        start_zone_name = "C"
                    elif in_start_B:
                        start_zone_name = "B"
                    elif in_start_A:
                        start_zone_name = "A"

                    if start_zone_name is not None:
                        collecting = True
                        collect_start_frame = frame_idx
                        episode_frames = []
                        zone_candidates = {}
                        print(
                            f"[INFO] Median collection START at frame {frame_idx} "
                            f"(zone {start_zone_name}), avg_x={avg_x:.2f}, avg_y={avg_y:.2f}"
                        )

                # While collecting, accumulate this frame
                if collecting:
                    lengths_px_dict = {row: pix for row, pix in frame_line_lengths_px}

                    lengths_m_raw_dict = {
                        row: m for row, m in frame_line_lengths_m_raw
                        if (m is not None and np.isfinite(m) and m > 0)
                    }
                    lengths_m_corr_dict = {
                        row: m for row, m in frame_line_lengths_m_corr
                        if (m is not None and np.isfinite(m) and m > 0)
                    }

                    episode_frames.append({
                        "idx": frame_idx,
                        "frame": frame.copy(),   # raw frame, no overlays
                        "bbox": bbox,
                        "lines": frame_lines.copy(),
                        "lengths_px": lengths_px_dict,
                        "lengths_m_raw": lengths_m_raw_dict,
                        "lengths_m_corr": lengths_m_corr_dict,
                    })

                    # END detection priority: C > B > A
                    if in_mid_y_band:
                        end_zone_name = None
                        if in_end_C:
                            end_zone_name = "C"
                        elif in_end_B:
                            end_zone_name = "B"
                        elif in_end_A:
                            end_zone_name = "A"

                        if end_zone_name is not None and end_zone_name not in zone_candidates:
                            print(
                                f"[INFO] End-zone hit {end_zone_name} at frame {frame_idx}, "
                                f"avg_x={avg_x:.2f}, avg_y={avg_y:.2f}"
                            )
                            candidate_img, d_raw, d_corr = build_candidate(frame_idx, png_counter)
                            if candidate_img is not None:
                                zone_candidates[end_zone_name] = (candidate_img, d_raw, d_corr)

                            # If we hit C, finalize episode now (C has highest end priority)
                            if end_zone_name == "C":
                                final = select_final_candidate(zone_candidates)
                                if final is not None:
                                    final_img, final_diam_raw, final_diam_corr = final
                                    out_path = os.path.join(
                                        OUTPUT_DIR, f"png_id_{png_counter}.png"
                                    )
                                    cv2.imwrite(out_path, final_img)

                                    with open(CSV_PATH, "a", newline="") as f:
                                        writer = csv.writer(f)
                                        writer.writerow([
                                            png_counter,
                                            final_diam_raw if final_diam_raw is not None else "NA",
                                            final_diam_corr if final_diam_corr is not None else "NA"
                                        ])

                                    print(
                                        f"[INFO] Saved {out_path} "
                                        f"(frames {collect_start_frame}-{frame_idx}), "
                                        f"raw_diam={final_diam_raw}, "
                                        f"corr_diam={final_diam_corr}"
                                    )
                                    png_counter += 1

                                collecting = False
                                episode_frames = []
                                zone_candidates = {}

            # If tracking is lost but we were collecting, finalize with what we have
            if collecting and avg_x is None:
                if zone_candidates:
                    final = select_final_candidate(zone_candidates)
                    if final is not None:
                        final_img, final_diam_raw, final_diam_corr = final
                        out_path = os.path.join(
                            OUTPUT_DIR, f"png_id_{png_counter}.png"
                        )
                        cv2.imwrite(out_path, final_img)

                        with open(CSV_PATH, "a", newline="") as f:
                            writer = csv.writer(f)
                            writer.writerow([
                                png_counter,
                                final_diam_raw if final_diam_raw is not None else "NA",
                                final_diam_corr if final_diam_corr is not None else "NA"
                            ])

                        print(
                            f"[INFO] Saved {out_path} (lost tracking, "
                            f"frames from {collect_start_frame}), "
                            f"raw_diam={final_diam_raw}, "
                            f"corr_diam={final_diam_corr}"
                        )
                        png_counter += 1
                collecting = False
                episode_frames = []
                zone_candidates = {}

            # ----- ZONE VISUALIZATION (X + Y) INSIDE VISIBLE FRAME ONLY -----

            # Visible X-range: after border + X-pruning
            vis_left = max(BORDER, x_prune_left)
            vis_right = min(width - BORDER, x_prune_right)
            if vis_right <= vis_left:
                vis_left = BORDER
                vis_right = width - BORDER
            vis_width = vis_right - vis_left

            # Compute zone boundaries in the visible X-range (for drawing only)
            vx_175 = int(vis_left + 0.195 * vis_width)
            vx_30  = int(vis_left + (0.195 + 0.145) * vis_width)
            vx_425 = int(vis_left + (0.195 + 0.145 + 0.145) * vis_width)
            vx_575 = int(vis_left + (0.195 + 0.145 + 0.145 + 0.05) * vis_width)
            vx_70  = int(vis_left + (0.195 + 0.145 + 0.145 + 0.05 + 0.145) * vis_width)
            vx_825 = int(vis_left + (0.195 + 0.145 + 0.145 + 0.05 + 0.145 + 0.145) * vis_width)

            # Vertical boundaries only inside the prune Y band (visible vertical region)
            for x_line in (vx_175, vx_30, vx_425, vx_575, vx_70, vx_825):
                cv2.line(
                    display_frame,
                    (x_line, y_prune_top),
                    (x_line, y_prune_bottom),
                    (0, 255, 255),
                    1,
                )

            # Labels on top: C, B, A, MID 15%, A, B, C (inside visible X only)
            cv2.putText(
                display_frame,
                "C",
                (max(vis_left + 5, (vis_left + vx_175) // 2 - 5), BORDER + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                display_frame,
                "B",
                (vx_175 + (vx_30 - vx_175) // 2 - 5, BORDER + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                display_frame,
                "A",
                (vx_30 + (vx_425 - vx_30) // 2 - 5, BORDER + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                display_frame,
                "MID 15%",
                (vx_425 + (vx_575 - vx_425) // 2 - 40, BORDER + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 200, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                display_frame,
                "A",
                (vx_575 + (vx_70 - vx_575) // 2 - 5, BORDER + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                display_frame,
                "B",
                (vx_70 + (vx_825 - vx_70) // 2 - 5, BORDER + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                display_frame,
                "C",
                (vx_825 + (vis_right - vx_825) // 2 - 5, BORDER + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

            # Horizontal lines for prune Y band only across visible X-range
            cv2.line(
                display_frame,
                (vis_left, y_prune_top),
                (vis_right, y_prune_top),
                (255, 255, 0),
                1,
            )
            cv2.line(
                display_frame,
                (vis_left, y_prune_bottom),
                (vis_right, y_prune_bottom),
                (255, 255, 0),
                1,
            )
            cv2.putText(
                display_frame,
                "Y PRUNE 60%",
                (vis_left + 5, (y_prune_top + y_prune_bottom) // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )

            # Visualize current average point (if available)
            if avg_x is not None and avg_y is not None:
                cv2.circle(
                    display_frame,
                    (int(avg_x), int(avg_y)),
                    4,
                    (0, 0, 255),
                    -1,
                )

            # 8) Show frame
            cv2.imshow("Depth SVO -> segmentation + metric lengths", display_frame)

            key = cv2.waitKey(SLOWDOWN_MS) & 0xFF
            if key == ord('q') or key == 27:
                print("\n[INFO] Stopped by user.")
                break

            frame_idx += 1

        elif err == sl.ERROR_CODE.END_OF_SVOFILE_REACHED:
            print(f"\n[INFO] End of SVO reached after {frame_idx} frames.")
            if collecting and zone_candidates:
                final = select_final_candidate(zone_candidates)
                if final is not None:
                    final_img, final_diam_raw, final_diam_corr = final
                    out_path = os.path.join(
                        OUTPUT_DIR, f"png_id_{png_counter}.png"
                    )
                    cv2.imwrite(out_path, final_img)

                    with open(CSV_PATH, "a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            png_counter,
                            final_diam_raw if final_diam_raw is not None else "NA",
                            final_diam_corr if final_diam_corr is not None else "NA"
                        ])

                    print(
                        f"[INFO] Saved {out_path} (SVO end, "
                        f"frames from {collect_start_frame}), "
                        f"raw_diam={final_diam_raw}, "
                        f"corr_diam={final_diam_corr}"
                    )
                    png_counter += 1
            break
        else:
            print(f"[ERROR] grab() failed at frame {frame_idx}: {err}")
            if collecting and zone_candidates:
                final = select_final_candidate(zone_candidates)
                if final is not None:
                    final_img, final_diam_raw, final_diam_corr = final
                    out_path = os.path.join(
                        OUTPUT_DIR, f"png_id_{png_counter}.png"
                    )
                    cv2.imwrite(out_path, final_img)

                    with open(CSV_PATH, "a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            png_counter,
                            final_diam_raw if final_diam_raw is not None else "NA",
                            final_diam_corr if final_diam_corr is not None else "NA"
                        ])

                    print(
                        f"[INFO] Saved {out_path} (error, "
                        f"frames from {collect_start_frame}), "
                        f"raw_diam={final_diam_raw}, "
                        f"corr_diam={final_diam_corr}"
                    )
                    png_counter += 1
            break

    # ----- Cleanup -----
    zed.close()
    cv2.destroyAllWindows()
    print("[INFO] Done.")


if __name__ == "__main__":
    main()

