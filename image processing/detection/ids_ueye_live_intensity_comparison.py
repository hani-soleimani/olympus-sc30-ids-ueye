r"""Live IDS diagnostic comparing local contrast with integrated intensity.

Run from the project root after closing DP2 and any other camera client:
    .\.venv\Scripts\python.exe "image processing\detection\ids_ueye_live_intensity_comparison.py"

This separate experiment keeps the existing BGR8 acquisition, detector, ROI,
controls, and nearest-neighbor tracking path. It logs both measurements for
every raw detected candidate in every processed frame; neither measurement
filters candidates or changes assignments. Camera settings are restored on exit.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
from datetime import datetime
import math
from pathlib import Path
import statistics
import sys
import time
from ctypes import c_char, c_int, c_int32, c_uint, c_uint32, c_void_p

import cv2
import numpy as np

DLL_PATH = r"C:\Windows\System32\uc480_64.dll"
TARGET_SERIAL = "0057004412"
IS_SUCCESS = 0
IS_DONT_WAIT = 0
IS_WAIT = 1
IS_AOI_IMAGE_GET_AOI = 2
IS_AOI_IMAGE_SET_AOI = 1
IS_BINNING_2X_VERTICAL = 0x0001
IS_BINNING_2X_HORIZONTAL = 0x0002
IS_GET_BINNING = 0x8000
IS_GET_SUPPORTED_BINNING = 0x8001
IS_EXPOSURE_GET = 7
IS_EXPOSURE_SET = 12
IS_EXPOSURE_RANGE_MIN = 0x8000
IS_EXPOSURE_RANGE_MAX = 0x8001
IS_EXPOSURE_RANGE_INC = 0x8002
IS_GET_COLOR_MODE = 0x8000
IS_GET_BITS_PER_PIXEL = 0x8001
IS_SET_CM_RGB24 = 1
IS_PIXELCLOCK_CMD_GET_NUMBER = 1
IS_PIXELCLOCK_CMD_GET_LIST = 2
IS_PIXELCLOCK_CMD_GET = 5
IS_PIXELCLOCK_CMD_SET = 6
IS_GET_FRAMERATE = 0x8000
BUFFER_COUNT = 8
MAX_MISSED_FRAMES = 5


class CameraInfo(ctypes.Structure):
    _fields_ = [
        ("dwCameraID", c_uint32), ("dwDeviceID", c_uint32),
        ("dwSensorID", c_uint32), ("dwInUse", c_uint32),
        ("SerNo", c_char * 16), ("Model", c_char * 16),
        ("dwStatus", c_uint32), ("dwReserved", c_uint32 * 2),
        ("FullModelName", c_char * 32), ("dwReserved2", c_uint32 * 5),
    ]


class CameraListHead(ctypes.Structure):
    _fields_ = [("dwCount", c_uint32)]


class Rect(ctypes.Structure):
    _fields_ = [("s32X", c_int32), ("s32Y", c_int32),
                ("s32Width", c_int32), ("s32Height", c_int32)]


def bind(dll, name, argtypes, restype=c_int):
    fn = getattr(dll, name)
    fn.argtypes = argtypes
    fn.restype = restype
    return fn


def check(name, code):
    if code != IS_SUCCESS:
        raise RuntimeError(f"{name} returned IDS error {code}")


def decode(value):
    return value.split(b"\0", 1)[0].decode("ascii", "replace")


def create_detector():
    params = cv2.SimpleBlobDetector_Params()
    params.minThreshold = 0
    params.maxThreshold = 256
    params.thresholdStep = 10
    params.minRepeatability = 2
    params.minDistBetweenBlobs = 5
    params.filterByColor = True
    params.blobColor = 255
    params.filterByArea = False
    params.filterByCircularity = False
    params.filterByConvexity = False
    params.filterByInertia = False
    return cv2.SimpleBlobDetector_create(params)


def detect_candidates(frame, roi, detector, min_size, max_size):
    x, y, w, h = roi
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    points = detector.detect(gray[y:y + h, x:x + w])
    return [
        cv2.KeyPoint(point.pt[0] + x, point.pt[1] + y, point.size)
        for point in points if min_size <= point.size <= max_size
    ]


def detect_candidate_sets(frame, roi, detector, min_size, max_size):
    """Return every raw detector keypoint and the unchanged track-eligible subset."""
    x, y, w, h = roi
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    points = detector.detect(gray[y:y + h, x:x + w])
    all_points = [cv2.KeyPoint(point.pt[0] + x, point.pt[1] + y, point.size)
                  for point in points]
    eligible = [point for point in all_points
                if min_size <= point.size <= max_size]
    return all_points, eligible


def measure_candidate(gray, point):
    """Measure local intensity and thresholded shape; does not alter detection."""
    cx, cy = point.pt
    diameter = max(float(point.size), 1.0)
    outer_r = max(5.0, diameter * 1.8)
    x0 = max(0, int(math.floor(cx - outer_r)))
    x1 = min(gray.shape[1], int(math.ceil(cx + outer_r + 1)))
    y0 = max(0, int(math.floor(cy - outer_r)))
    y1 = min(gray.shape[0], int(math.ceil(cy + outer_r + 1)))
    patch = gray[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    distance = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    core = patch[distance <= max(1.0, diameter / 2.0)]
    bg_inner = max(2.0, diameter / 2.0 + 1.0)
    bg = patch[(distance >= bg_inner) & (distance <= outer_r)]
    if core.size == 0:
        center_mean = float(gray[min(max(round(cy), 0), gray.shape[0] - 1),
                                 min(max(round(cx), 0), gray.shape[1] - 1)])
    else:
        center_mean = float(np.mean(core))
    bg_median = float(np.median(bg)) if bg.size else float(np.median(patch))
    contrast = center_mean - bg_median

    # Integrate background-subtracted grayscale signal in a slightly enlarged
    # bead aperture so a small centroid error does not clip the bead. Estimate
    # this metric's background from a separate ring outside that aperture.
    integrated_radius = max(2.5, diameter / 2.0 + 1.0)
    integrated_bg_inner = min(outer_r, integrated_radius + max(1.0, diameter * 0.25))
    integrated_bg = patch[(distance >= integrated_bg_inner) & (distance <= outer_r)]
    integrated_bg_median = (float(np.median(integrated_bg)) if integrated_bg.size
                            else bg_median)
    integrated_mask = distance <= integrated_radius
    integrated_pixel_count = int(np.count_nonzero(integrated_mask))
    integrated_intensity = float(np.sum(
        patch[integrated_mask] - integrated_bg_median, dtype=np.float64))

    # Shape estimate: connected bright region above the halfway local contrast.
    threshold = bg_median + max(1.0, contrast * 0.5)
    mask = ((patch >= threshold) & (distance <= outer_r)).astype(np.uint8)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    chosen = None
    best_distance = float("inf")
    for label in range(1, count):
        px, py = centroids[label]
        d = math.hypot((px + x0) - cx, (py + y0) - cy)
        if d < best_distance:
            chosen, best_distance = label, d
    if chosen is None or best_distance > max(2.0, diameter):
        area, aspect, circularity = 0, 0.0, 0.0
    else:
        area = int(stats[chosen, cv2.CC_STAT_AREA])
        bw = int(stats[chosen, cv2.CC_STAT_WIDTH])
        bh = int(stats[chosen, cv2.CC_STAT_HEIGHT])
        aspect = max(bw, bh) / max(1, min(bw, bh))
        component = (labels == chosen).astype(np.uint8) * 255
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perimeter = cv2.arcLength(contours[0], True) if contours else 0.0
        circularity = (4.0 * math.pi * area / (perimeter * perimeter)
                       if perimeter > 0 else 0.0)
    return {
        "center_mean": center_mean,
        "background_median": bg_median,
        "contrast": contrast,
        "integrated_background_median": integrated_bg_median,
        "integrated_radius_px": integrated_radius,
        "integrated_pixel_count": integrated_pixel_count,
        "integrated_intensity": integrated_intensity,
        "threshold_area_px": area,
        "aspect_ratio": float(aspect),
        "circularity_est": float(circularity),
    }


def show_candidate_diagnostics(frame, roi, all_points, min_size, max_size, title):
    """Show candidate marks and a separate table of local intensity/shape metrics."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    view = frame.copy()
    x, y, w, h = roi
    cv2.rectangle(view, (x, y), (x + w - 1, y + h - 1), (255, 255, 0), 1)
    measurements = []
    eligible_count = 0
    for index, point in enumerate(all_points, 1):
        cx, cy = round(point.pt[0]), round(point.pt[1])
        accepted = min_size <= point.size <= max_size
        eligible_count += int(accepted)
        color = (0, 255, 0) if accepted else (0, 165, 255)
        radius = max(3, round(point.size / 2))
        cv2.circle(view, (cx, cy), radius, color, 1, cv2.LINE_AA)
        cv2.drawMarker(view, (cx, cy), color, cv2.MARKER_CROSS, 7, 1, cv2.LINE_AA)
        cv2.putText(view, f"{index}", (cx + 4, cy - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
        measurements.append(measure_candidate(gray, point))
    cv2.putText(view,
                f"Raw candidates: {len(all_points)} | size-eligible: {eligible_count} "
                f"| size-rejected: {len(all_points) - eligible_count}",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imshow(title, view)

    table_title = "Local Contrast and Integrated Intensity (diagnostic only)"
    row_h = 26
    table = np.zeros((max(150, 72 + row_h * max(1, len(all_points))), 1250, 3), np.uint8)
    cv2.putText(table, "ID | center (x,y) | diameter px | local contrast (gray) | integrated bg-subtracted gray*px | aperture px",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (255, 255, 255), 1, cv2.LINE_AA)
    for index, (point, stats) in enumerate(zip(all_points, measurements), 1):
        accepted = min_size <= point.size <= max_size
        color = (0, 255, 0) if accepted else (0, 165, 255)
        line = (f"{index} | ({point.pt[0]:.1f},{point.pt[1]:.1f}) | {point.size:.2f} | "
                f"{stats['contrast']:.2f} | {stats['integrated_intensity']:.1f} | "
                f"{stats['integrated_pixel_count']}")
        cv2.putText(table, line, (10, 52 + row_h * (index - 1)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.47, color, 1, cv2.LINE_AA)
    cv2.imshow(table_title, table)
    return measurements


def write_candidate_log(writer, frame_no, elapsed, all_points, measurements, min_size, max_size):
    """Log every raw candidate and its diagnostic measurements."""
    raw_count = len(all_points)
    if not all_points:
        writer.writerow([frame_no, f"{elapsed:.6f}", "", "", "", "", 0, 0,
                         "", "", "", "", "", "", "", "", "", ""])
        return
    for index, (point, stats) in enumerate(zip(all_points, measurements), 1):
        eligible = min_size <= point.size <= max_size
        writer.writerow([frame_no, f"{elapsed:.6f}", index,
                         f"{point.pt[0]:.3f}", f"{point.pt[1]:.3f}",
                         f"{point.size:.3f}", int(eligible), raw_count,
                         f"{stats['center_mean']:.3f}", f"{stats['background_median']:.3f}",
                         f"{stats['contrast']:.3f}",
                         f"{stats['integrated_background_median']:.3f}",
                         f"{stats['integrated_radius_px']:.3f}",
                         stats['integrated_pixel_count'],
                         f"{stats['integrated_intensity']:.3f}",
                         stats['threshold_area_px'], f"{stats['aspect_ratio']:.3f}",
                         f"{stats['circularity_est']:.3f}"])


def choose_seeds(frame, roi, candidates):
    selected = []
    title = "Select beads: left click add, right click undo, Enter accept, Esc cancel"

    def draw():
        view = frame.copy()
        x, y, w, h = roi
        cv2.rectangle(view, (x, y), (x + w - 1, y + h - 1), (255, 255, 0), 2)
        for n, point in enumerate(candidates, 1):
            center = (round(point.pt[0]), round(point.pt[1]))
            cv2.circle(view, center, max(3, round(point.size / 2)), (0, 165, 255), 1)
            cv2.putText(view, str(n), (center[0] + 4, center[1] - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 165, 255), 1, cv2.LINE_AA)
        for n, (x0, y0) in enumerate(selected, 1):
            cv2.drawMarker(view, (x0, y0), (0, 255, 0), cv2.MARKER_CROSS, 12, 2)
            cv2.putText(view, f"T{n}", (x0 + 5, y0 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(view, f"Candidates: {len(candidates)} | Seeds: {len(selected)}",
                    (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        return view

    def on_mouse(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            selected.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and selected:
            selected.pop()

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(title, on_mouse)
    print("Click the bead centers you want to track. Enter accepts; right-click undoes; Esc cancels.")
    try:
        while True:
            cv2.imshow(title, draw())
            key = cv2.waitKey(20) & 0xFF
            if key in (10, 13):
                return selected
            if key == 27:
                return None
    finally:
        cv2.destroyWindow(title)


def associate(previous, candidates, max_distance):
    """Original manual-video greedy nearest-neighbor matcher and miss handling."""
    pairs = []
    for bead_id, state in previous.items():
        px, py = state["position"]
        for index, point in enumerate(candidates):
            distance = math.hypot(point.pt[0] - px, point.pt[1] - py)
            if distance < max_distance:
                pairs.append((distance, bead_id, index))
    pairs.sort()
    assigned_ids, assigned_candidates = set(), set()
    matches = {}
    for _, bead_id, index in pairs:
        if bead_id not in assigned_ids and index not in assigned_candidates:
            matches[bead_id] = candidates[index]
            assigned_ids.add(bead_id)
            assigned_candidates.add(index)

    current = {}
    visible = {}
    for bead_id, point in matches.items():
        state = {"position": point.pt, "missed": 0, "size": point.size}
        current[bead_id] = state
        visible[bead_id] = point
    for bead_id, old in previous.items():
        if bead_id not in current and old["missed"] < MAX_MISSED_FRAMES:
            current[bead_id] = {
                "position": old["position"], "missed": old["missed"] + 1,
                "size": old.get("size", 0),
            }
    return visible, current


def annotate(frame, roi, visible, tracks, frame_no, fps, missed_count):
    view = frame.copy()
    x, y, w, h = roi
    cv2.rectangle(view, (x, y), (x + w - 1, y + h - 1), (255, 255, 0), 2)
    for bead_id, state in tracks.items():
        if bead_id in visible:
            point = visible[bead_id]
            center = (round(point.pt[0]), round(point.pt[1]))
            radius = max(4, round(point.size / 2))
            color = (0, 255, 0)
            label = f"T{bead_id}"
        else:
            center = (round(state["position"][0]), round(state["position"][1]))
            radius = 6
            color = (0, 0, 255)
            label = f"T{bead_id} LOST {state['missed']}"
        cv2.circle(view, center, radius, color, 2, cv2.LINE_AA)
        cv2.drawMarker(view, center, color, cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)
        cv2.putText(view, label, (center[0] + radius + 3, center[1] - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    cv2.putText(view, f"Frame {frame_no} | tracked {len(visible)}/{len(tracks)} | {fps:.1f} displayed FPS",
                (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    if missed_count:
        cv2.putText(view, f"Missing: {missed_count}", (12, 51),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    return view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", default=TARGET_SERIAL)
    parser.add_argument("--exposure-ms", type=float, default=10.0)
    parser.add_argument("--min-size", type=float, default=2.0,
                        help="minimum detected bead diameter in output pixels")
    parser.add_argument("--max-size", type=float, default=21.0,
                        help="maximum detected bead diameter in output pixels")
    parser.add_argument("--match-distance", type=float, default=50.0,
                        help="maximum frame-to-frame association distance in pixels (default: 50)")
    parser.add_argument("--seconds", type=float, default=0.0,
                        help="optional duration after bead selection; 0 runs until Q/Esc")
    args = parser.parse_args()
    if args.exposure_ms <= 0 or args.min_size < 0 or args.max_size <= args.min_size:
        parser.error("exposure must be positive and max-size must exceed min-size")
    if args.match_distance <= 0 or args.seconds < 0:
        parser.error("match-distance must be positive and seconds nonnegative")

    output_dir = Path(__file__).resolve().parents[2] / "captures"
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    video_path = output_dir / f"live_bead_intensity_comparison_{stamp}.mp4"
    csv_path = output_dir / f"live_bead_intensity_comparison_tracks_{stamp}.csv"
    candidates_csv_path = output_dir / f"live_bead_intensity_measurements_{stamp}.csv"
    seed_frame_path = output_dir / f"live_bead_intensity_seed_bgr8_{stamp}.png"

    try:
        dll = ctypes.WinDLL(DLL_PATH)
    except OSError as exc:
        print(f"ERROR loading IDS uEye DLL {DLL_PATH}: {exc}", file=sys.stderr)
        return 2

    get_count = bind(dll, "is_GetNumberOfCameras", [ctypes.POINTER(c_int)])
    get_list = bind(dll, "is_GetCameraList", [c_void_p])
    count = c_int()
    check("is_GetNumberOfCameras", get_count(ctypes.byref(count)))
    if count.value <= 0:
        raise RuntimeError("IDS reports no connected cameras")
    listing = ctypes.create_string_buffer(4 + count.value * ctypes.sizeof(CameraInfo))
    ctypes.cast(listing, ctypes.POINTER(CameraListHead)).contents.dwCount = count.value
    check("is_GetCameraList", get_list(ctypes.byref(listing)))
    infos = ctypes.cast(ctypes.addressof(listing) + 4, ctypes.POINTER(CameraInfo))
    camera = next((infos[i] for i in range(count.value)
                   if decode(infos[i].SerNo) == args.serial), None)
    if camera is None:
        raise RuntimeError(f"camera serial {args.serial} not found")
    if camera.dwInUse:
        raise RuntimeError(f"camera {args.serial} is already in use; close DP2/other clients")

    init = bind(dll, "is_InitCamera", [ctypes.POINTER(c_int), c_void_p])
    exit_camera = bind(dll, "is_ExitCamera", [c_int])
    set_binning = bind(dll, "is_SetBinning", [c_int, c_int])
    pixel_clock = bind(dll, "is_PixelClock", [c_int, c_uint, c_void_p, c_uint])
    set_exposure = bind(dll, "is_Exposure", [c_int, c_uint, c_void_p, c_uint])
    set_fps = bind(dll, "is_SetFrameRate", [c_int, ctypes.c_double, ctypes.POINTER(ctypes.c_double)])
    get_fps = bind(dll, "is_GetFramesPerSecond", [c_int, ctypes.POINTER(ctypes.c_double)])
    get_time_range = bind(dll, "is_GetFrameTimeRange", [c_int, ctypes.POINTER(ctypes.c_double),
                                                         ctypes.POINTER(ctypes.c_double),
                                                         ctypes.POINTER(ctypes.c_double)])
    set_color_mode = bind(dll, "is_SetColorMode", [c_int, c_int])
    get_aoi = bind(dll, "is_AOI", [c_int, c_uint, c_void_p, c_uint])
    alloc = bind(dll, "is_AllocImageMem", [c_int, c_int, c_int, c_int,
                                            ctypes.POINTER(c_void_p), ctypes.POINTER(c_int)])
    add_sequence = bind(dll, "is_AddToSequence", [c_int, c_void_p, c_int])
    clear_sequence = bind(dll, "is_ClearSequence", [c_int])
    free_mem = bind(dll, "is_FreeImageMem", [c_int, c_void_p, c_int])
    capture_video = bind(dll, "is_CaptureVideo", [c_int, c_int])
    stop_video = bind(dll, "is_StopLiveVideo", [c_int, c_int])
    get_active = bind(dll, "is_GetActSeqBuf", [c_int, ctypes.POINTER(c_int),
                                               ctypes.POINTER(c_void_p), ctypes.POINTER(c_void_p)])
    lock_buffer = bind(dll, "is_LockSeqBuf", [c_int, c_int, c_void_p])
    unlock_buffer = bind(dll, "is_UnlockSeqBuf", [c_int, c_int, c_void_p])
    inquire = bind(dll, "is_InquireImageMem", [c_int, c_void_p, c_int,
                                                ctypes.POINTER(c_int), ctypes.POINTER(c_int),
                                                ctypes.POINTER(c_int), ctypes.POINTER(c_int)])

    handle = c_int(int(camera.dwCameraID))
    check("is_InitCamera", init(ctypes.byref(handle), None))
    buffers = []
    live_started = sequence_ready = settings_saved = False
    old_binning = old_aoi = old_clock = old_exposure = old_fps = old_color_mode = None

    def read_exposure():
        value = ctypes.c_double()
        check("get exposure", set_exposure(handle, IS_EXPOSURE_GET, ctypes.byref(value), ctypes.sizeof(value)))
        return value.value

    def read_clock():
        value = c_uint()
        check("get pixel clock", pixel_clock(handle, IS_PIXELCLOCK_CMD_GET, ctypes.byref(value), ctypes.sizeof(value)))
        return value.value

    def stop_and_free():
        nonlocal live_started, sequence_ready
        if live_started:
            print(f"is_StopLiveVideo: {stop_video(handle, IS_WAIT)}")
            live_started = False
        if sequence_ready:
            print(f"is_ClearSequence: {clear_sequence(handle)}")
            sequence_ready = False
        for mem, mem_id in buffers:
            rc = free_mem(handle, mem, mem_id.value)
            if rc != IS_SUCCESS:
                print(f"WARNING is_FreeImageMem={rc}")
        buffers.clear()

    result = 0
    try:
        old_binning = set_binning(handle, IS_GET_BINNING)
        supported_binning = set_binning(handle, IS_GET_SUPPORTED_BINNING)
        requested_binning = IS_BINNING_2X_VERTICAL | IS_BINNING_2X_HORIZONTAL
        if old_binning < 0 or supported_binning & requested_binning != requested_binning:
            raise RuntimeError(f"2x2 binning unsupported/query failed: current={old_binning}, mask={supported_binning}")
        old_aoi = Rect()
        check("get original AOI", get_aoi(handle, IS_AOI_IMAGE_GET_AOI,
                                          ctypes.byref(old_aoi), ctypes.sizeof(old_aoi)))
        old_clock = read_clock()
        old_exposure = read_exposure()
        old_color_mode = int(set_color_mode(handle, IS_GET_COLOR_MODE))
        old_rate = ctypes.c_double()
        check("get original FPS", set_fps(handle, ctypes.c_double(IS_GET_FRAMERATE), ctypes.byref(old_rate)))
        old_fps = old_rate.value
        if old_fps <= 0:
            raise RuntimeError("Could not read valid original frame rate; no camera settings changed")
        settings_saved = True
        print(f"Saved settings: mode={old_color_mode}, binning=0x{old_binning:04X}, "
              f"AOI={old_aoi.s32Width}x{old_aoi.s32Height}, clock={old_clock} MHz, "
              f"exposure={old_exposure:.3f} ms, FPS={old_fps:.3f}")

        check("set 2x2 binning", set_binning(handle, requested_binning))
        if set_binning(handle, IS_GET_BINNING) != requested_binning:
            raise RuntimeError("2x2 binning readback mismatch")
        nclocks = c_uint()
        check("pixel clock count", pixel_clock(handle, IS_PIXELCLOCK_CMD_GET_NUMBER,
                                               ctypes.byref(nclocks), ctypes.sizeof(nclocks)))
        if not 0 < nclocks.value <= 150:
            raise RuntimeError(f"invalid pixel-clock count {nclocks.value}")
        clocks = (c_uint * nclocks.value)()
        check("pixel clock list", pixel_clock(handle, IS_PIXELCLOCK_CMD_GET_LIST,
                                              clocks, ctypes.sizeof(clocks)))
        if 50 not in list(clocks):
            raise RuntimeError(f"50 MHz not supported in 2x2 mode; available={list(clocks)}")
        clock_value = c_uint(50)
        check("set 50 MHz pixel clock", pixel_clock(handle, IS_PIXELCLOCK_CMD_SET,
                                                    ctypes.byref(clock_value), ctypes.sizeof(clock_value)))
        if read_clock() != 50:
            raise RuntimeError("50 MHz pixel-clock readback mismatch")
        exposure = ctypes.c_double(args.exposure_ms)
        check("set exposure", set_exposure(handle, IS_EXPOSURE_SET, ctypes.byref(exposure), ctypes.sizeof(exposure)))
        actual_exposure = read_exposure()
        check("set BGR8/RGB24 camera mode", set_color_mode(handle, IS_SET_CM_RGB24))
        color_mode = int(set_color_mode(handle, IS_GET_COLOR_MODE))
        bits_query = int(set_color_mode(handle, IS_GET_BITS_PER_PIXEL))
        if color_mode != IS_SET_CM_RGB24 or bits_query not in (24, 174):
            raise RuntimeError(f"BGR8 format verification failed: mode={color_mode}, bits query={bits_query}")
        exposure_limits = {"min": 1.0, "max": 100.0, "step": 0.1}
        for label, command in (("min", IS_EXPOSURE_RANGE_MIN),
                               ("max", IS_EXPOSURE_RANGE_MAX),
                               ("step", IS_EXPOSURE_RANGE_INC)):
            value = ctypes.c_double()
            if set_exposure(handle, command, ctypes.byref(value), ctypes.sizeof(value)) == IS_SUCCESS:
                exposure_limits[label] = value.value
        if exposure_limits["min"] <= 0 or exposure_limits["max"] <= exposure_limits["min"] or exposure_limits["step"] <= 0:
            exposure_limits = {"min": 1.0, "max": 100.0, "step": 0.1}
        min_t, max_t, step_t = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        check("get frame-time range", get_time_range(handle, ctypes.byref(min_t),
                                                      ctypes.byref(max_t), ctypes.byref(step_t)))
        target_rate = 1.0 / min_t.value
        applied_rate = ctypes.c_double()
        check("set max frame rate", set_fps(handle, target_rate, ctypes.byref(applied_rate)))
        aoi = Rect()
        check("get 2x2 AOI", get_aoi(handle, IS_AOI_IMAGE_GET_AOI, ctypes.byref(aoi), ctypes.sizeof(aoi)))
        bits = 24
        print(f"Live format {aoi.s32Width}x{aoi.s32Height}, 2x2, 50 MHz, exposure {actual_exposure:.3f} ms, "
              f"driver rate {applied_rate.value:.2f} FPS; mode={color_mode} BGR8, {bits} bpp; "
              f"fixed gains B={1.15:.2f}, G={0.75:.2f}, R={1.16:.2f}")

        for _ in range(BUFFER_COUNT):
            mem, mem_id = c_void_p(), c_int()
            check("allocate image buffer", alloc(handle, aoi.s32Width, aoi.s32Height,
                                                  bits, ctypes.byref(mem), ctypes.byref(mem_id)))
            buffers.append((mem, mem_id))
            check("add sequence buffer", add_sequence(handle, mem, mem_id.value))
            sequence_ready = True
        width, height, depth, pitch = c_int(), c_int(), c_int(), c_int()
        check("inquire image memory", inquire(handle, buffers[0][0], buffers[0][1].value,
                                              ctypes.byref(width), ctypes.byref(height),
                                              ctypes.byref(depth), ctypes.byref(pitch)))
        if (width.value, height.value, depth.value) != (aoi.s32Width, aoi.s32Height, 24) or pitch.value < width.value * 3:
            raise RuntimeError(f"buffer dimensions/pitch mismatch: {width.value}x{height.value}, pitch={pitch.value}")

        mapping = {mem.value: mem_id.value for mem, mem_id in buffers}
        check("start continuous capture", capture_video(handle, IS_DONT_WAIT))
        live_started = True
        preview_title = "SC30 live intensity comparison - Q/Esc to stop"
        cv2.namedWindow(preview_title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(preview_title, width.value, height.value)
        # Match the BGR8 color-control preview. These controls are available
        # before ROI selection, so a dim first frame can be brightened live.
        exposure_ui_step = 0.1
        exposure_steps = max(1, min(5000, int(round(
            (exposure_limits["max"] - exposure_limits["min"]) / exposure_ui_step))))
        exposure_initial = int(round((actual_exposure - exposure_limits["min"]) /
                                     exposure_ui_step))
        exposure_initial = max(0, min(exposure_steps, exposure_initial))
        cv2.createTrackbar("Exposure (ms, x0.1)", preview_title,
                           exposure_initial, exposure_steps, lambda _value: None)
        for name, initial in (("Blue gain x100", 115),
                              ("Green gain x100", 75),
                              ("Red gain x100", 116)):
            cv2.createTrackbar(name, preview_title, initial, 250, lambda _value: None)
        exposure_applied = actual_exposure

        def update_controls():
            nonlocal exposure_applied
            exposure_position = cv2.getTrackbarPos("Exposure (ms, x0.1)", preview_title)
            requested_ms = exposure_limits["min"] + exposure_position * exposure_ui_step
            requested_ms = exposure_limits["min"] + round(
                (requested_ms - exposure_limits["min"]) / exposure_limits["step"]
            ) * exposure_limits["step"]
            if abs(requested_ms - exposure_applied) >= exposure_limits["step"] * 0.5:
                requested = ctypes.c_double(requested_ms)
                check("set live exposure", set_exposure(handle, IS_EXPOSURE_SET,
                    ctypes.byref(requested), ctypes.sizeof(requested)))
                exposure_applied = read_exposure()
                print(f"Live exposure readback: {exposure_applied:.3f} ms", flush=True)
            gains = np.array([
                cv2.getTrackbarPos("Blue gain x100", preview_title),
                cv2.getTrackbarPos("Green gain x100", preview_title),
                cv2.getTrackbarPos("Red gain x100", preview_title),
            ], dtype=np.float32) / 100.0
            return np.diag(gains)

        roi_state = {"start": None, "end": None, "dragging": False}

        def roi_mouse(event, x, y, _flags, _userdata):
            x = max(0, min(width.value - 1, x))
            y = max(0, min(height.value - 1, y))
            if event == cv2.EVENT_LBUTTONDOWN:
                roi_state["start"] = (x, y)
                roi_state["end"] = (x, y)
                roi_state["dragging"] = True
            elif event == cv2.EVENT_MOUSEMOVE and roi_state["dragging"]:
                roi_state["end"] = (x, y)
            elif event == cv2.EVENT_LBUTTONUP and roi_state["dragging"]:
                roi_state["end"] = (x, y)
                roi_state["dragging"] = False

        cv2.setMouseCallback(preview_title, roi_mouse)
        print("Adjust exposure/color sliders until the beads are visible. "
              "Drag a box around the bead area and press Enter; Esc cancels.", flush=True)
        first_frame = None
        previous_ptr = None
        wait_deadline = time.perf_counter() + 10
        while True:
            transform = update_controls()
            active_id, active_ptr, last_ptr = c_int(), c_void_p(), c_void_p()
            rc = get_active(handle, ctypes.byref(active_id), ctypes.byref(active_ptr), ctypes.byref(last_ptr))
            ptr = last_ptr.value
            if (rc == IS_SUCCESS and ptr and ptr != previous_ptr and ptr in mapping and
                    lock_buffer(handle, mapping[ptr], c_void_p(ptr)) == IS_SUCCESS):
                payload = ctypes.string_at(ptr, pitch.value * height.value)
                check("unlock first buffer", unlock_buffer(handle, mapping[ptr], c_void_p(ptr)))
                raw = np.frombuffer(payload, np.uint8).reshape(height.value, pitch.value)
                first_frame = raw[:, :width.value * 3].reshape(height.value, width.value, 3).copy()
                first_frame = cv2.transform(first_frame, transform)
                previous_ptr = ptr
            if first_frame is not None:
                selection_view = first_frame.copy()
                cv2.putText(selection_view, "Adjust sliders; drag ROI; press Enter to accept, Esc to cancel",
                            (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
                if roi_state["start"] is not None and roi_state["end"] is not None:
                    cv2.rectangle(selection_view, roi_state["start"], roi_state["end"],
                                  (255, 255, 0), 2)
                cv2.imshow(preview_title, selection_view)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                print("ROI selection cancelled; no movie recorded.")
                return 0
            if key in (10, 13, 32) and roi_state["start"] and roi_state["end"]:
                x0, y0 = roi_state["start"]
                x1, y1 = roi_state["end"]
                roi = (min(x0, x1), min(y0, y1), abs(x1 - x0) + 1, abs(y1 - y0) + 1)
                break
            if first_frame is None and time.perf_counter() >= wait_deadline:
                raise RuntimeError("No IDS sequence frame arrived within 10 seconds")
            time.sleep(0.001)
        detector = create_detector()
        diagnostic_title = "All blob candidates before tracking assignment"
        cv2.namedWindow(diagnostic_title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(diagnostic_title, min(900, width.value), min(700, height.value))
        cv2.moveWindow(diagnostic_title, max(0, width.value + 20), 40)
        seeds_frame = first_frame.copy()
        raw_candidates, candidates = detect_candidate_sets(
            seeds_frame, roi, detector, args.min_size, args.max_size)
        seed_measurements = show_candidate_diagnostics(
            seeds_frame, roi, raw_candidates, args.min_size, args.max_size, diagnostic_title)
        print(f"Seed frame raw candidates: {len(raw_candidates)}; "
              f"size-eligible for tracking: {len(candidates)}")
        if not cv2.imwrite(str(seed_frame_path), seeds_frame):
            raise RuntimeError(f"Could not save unannotated BGR8 detector-input frame: {seed_frame_path}")
        with open(candidates_csv_path, "x", newline="", encoding="utf-8") as seed_log:
            seed_writer = csv.writer(seed_log)
            seed_writer.writerow(["frame", "elapsed_s", "candidate_index", "x_px", "y_px",
                                  "size_px", "passes_tracker_size_filter", "raw_candidate_count",
                                  "center_mean_gray", "local_background_median_gray",
                                  "local_contrast_gray", "integrated_background_median_gray",
                                  "integrated_aperture_radius_px", "integrated_aperture_pixel_count",
                                  "integrated_intensity_gray_pixel",
                                  "threshold_component_area_px", "threshold_component_aspect_ratio",
                                  "threshold_component_circularity_est"])
            write_candidate_log(seed_writer, 0, 0.0, raw_candidates, seed_measurements,
                                args.min_size, args.max_size)
        print(f"Saved unannotated BGR8 detector-input frame: {seed_frame_path}")
        print(f"Saved seed candidate measurements: {candidates_csv_path}")
        seeds = choose_seeds(seeds_frame, roi, candidates)
        if not seeds:
            print("No beads selected; no movie recorded.")
            return 0

        tracks = {i: {"position": pos, "missed": 0, "size": 0.0}
                  for i, pos in enumerate(seeds, 1)}
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 max(1.0, applied_rate.value), (width.value, height.value))
        if not writer.isOpened():
            raise RuntimeError(f"Could not create video file: {video_path}")
        csv_handle = open(csv_path, "x", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_handle)
        csv_writer.writerow(["frame", "elapsed_s", "track_id", "status", "x_px", "y_px", "size_px"])
        candidates_csv_handle = open(candidates_csv_path, "a", newline="", encoding="utf-8")
        candidates_csv_writer = csv.writer(candidates_csv_handle)
        print(f"Original nearest-neighbor tracking (strictly under {args.match_distance:g} px). "
              "Use the exposure/color sliders in the live window; "
              "press Q/Esc to stop.")
        frame_no = shown = 0
        start_time = time.perf_counter()
        previous_display = None
        intervals = []
        last_report = start_time
        try:
            while args.seconds == 0 or time.perf_counter() - start_time < args.seconds:
                active_id, active_ptr, last_ptr = c_int(), c_void_p(), c_void_p()
                rc = get_active(handle, ctypes.byref(active_id), ctypes.byref(active_ptr), ctypes.byref(last_ptr))
                ptr = last_ptr.value
                if rc == IS_SUCCESS and ptr and ptr != previous_ptr and ptr in mapping:
                    transform = update_controls()
                    mem_id = mapping[ptr]
                    if lock_buffer(handle, mem_id, c_void_p(ptr)) == IS_SUCCESS:
                        payload = ctypes.string_at(ptr, pitch.value * height.value)
                        unlock_rc = unlock_buffer(handle, mem_id, c_void_p(ptr))
                        check("unlock sequence buffer", unlock_rc)
                        raw = np.frombuffer(payload, np.uint8).reshape(height.value, pitch.value)
                        frame = raw[:, :width.value * 3].reshape(height.value, width.value, 3).copy()
                        frame = cv2.transform(frame, transform)
                        previous_ptr = ptr
                        frame_no += 1
                        elapsed = time.perf_counter() - start_time
                        raw_candidates, candidates = detect_candidate_sets(
                            frame, roi, detector, args.min_size, args.max_size)
                        measurements = show_candidate_diagnostics(
                            frame, roi, raw_candidates, args.min_size, args.max_size, diagnostic_title)
                        write_candidate_log(candidates_csv_writer, frame_no, elapsed,
                                            raw_candidates, measurements, args.min_size, args.max_size)
                        if frame_no % 35 == 0:
                            candidates_csv_handle.flush()
                        visible, tracks = associate(tracks, candidates, args.match_distance)
                        now = time.perf_counter()
                        if previous_display is not None:
                            intervals.append(now - previous_display)
                        previous_display = now
                        shown += 1
                        displayed_fps = (shown - 1) / (now - start_time) if shown > 1 else 0.0
                        lost_count = len(tracks) - len(visible)
                        annotated = annotate(frame, roi, visible, tracks, frame_no, displayed_fps, lost_count)
                        writer.write(annotated)
                        for bead_id, state in tracks.items():
                            point = visible.get(bead_id)
                            status = "visible" if point is not None else "missing"
                            position = point.pt if point is not None else state["position"]
                            size = point.size if point is not None else state.get("size", 0.0)
                            csv_writer.writerow([frame_no, f"{elapsed:.6f}", bead_id, status,
                                                 f"{position[0]:.3f}", f"{position[1]:.3f}", f"{size:.3f}"])
                        cv2.imshow(preview_title, annotated)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (27, ord("q"), ord("Q")):
                            break
                    else:
                        key = cv2.waitKey(1) & 0xFF
                        if key in (27, ord("q"), ord("Q")):
                            break
                else:
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q"), ord("Q")):
                        break
                    time.sleep(0.0005)
                try:
                    if cv2.getWindowProperty(preview_title, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
                now = time.perf_counter()
                if now - last_report >= 2.0:
                    recent = intervals[-120:]
                    rate = 1.0 / statistics.mean(recent) if recent else 0.0
                    print(f"processed={shown}, displayed_fps={rate:.2f}, tracked={len(visible)}/{len(tracks)}, "
                          f"missed={lost_count}", flush=True)
                    last_report = now
        finally:
            writer.release()
            csv_handle.close()
            candidates_csv_handle.close()
        elapsed = time.perf_counter() - start_time
        final_fps = shown / elapsed if elapsed else 0
        print(f"Finished: frames={shown}, elapsed={elapsed:.2f}s, loop/display FPS={final_fps:.2f}")
        print(f"Saved annotated movie: {video_path}")
        print(f"Saved track data: {csv_path}")
        print(f"Saved per-frame local-contrast/integrated-intensity measurements: {candidates_csv_path}")
        print(f"Saved unannotated BGR8 detector-input frame: {seed_frame_path}")
    except KeyboardInterrupt:
        print("\nStopped by Ctrl+C; cleaning up and restoring settings.")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        result = 5
    finally:
        cv2.destroyAllWindows()
        stop_and_free()
        if settings_saved:
            try:
                if old_color_mode is not None:
                    check("restore color mode", set_color_mode(handle, int(old_color_mode)))
                check("restore binning", set_binning(handle, int(old_binning)))
                current_aoi = Rect()
                check("read AOI for restoration", get_aoi(handle, IS_AOI_IMAGE_GET_AOI,
                                                           ctypes.byref(current_aoi), ctypes.sizeof(current_aoi)))
                original = (old_aoi.s32X, old_aoi.s32Y, old_aoi.s32Width, old_aoi.s32Height)
                current = (current_aoi.s32X, current_aoi.s32Y, current_aoi.s32Width, current_aoi.s32Height)
                if current != original:
                    check("restore AOI", get_aoi(handle, IS_AOI_IMAGE_SET_AOI,
                                                 ctypes.byref(old_aoi), ctypes.sizeof(old_aoi)))
                clock_value = c_uint(int(old_clock))
                check("restore pixel clock", pixel_clock(handle, IS_PIXELCLOCK_CMD_SET,
                                                         ctypes.byref(clock_value), ctypes.sizeof(clock_value)))
                restored = ctypes.c_double()
                check("restore FPS", set_fps(handle, float(old_fps), ctypes.byref(restored)))
                exposure = ctypes.c_double(float(old_exposure))
                check("restore exposure", set_exposure(handle, IS_EXPOSURE_SET,
                                                       ctypes.byref(exposure), ctypes.sizeof(exposure)))
                print(f"Settings restored: binning=0x{set_binning(handle, IS_GET_BINNING):04X}, "
                      f"pixel_clock={read_clock()} MHz, exposure={read_exposure():.3f} ms, "
                      f"FPS={restored.value:.3f}")
            except Exception as exc:
                print(f"WARNING restoring camera settings: {exc}", file=sys.stderr)
                result = 6
        print(f"is_ExitCamera: {exit_camera(handle)}")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
