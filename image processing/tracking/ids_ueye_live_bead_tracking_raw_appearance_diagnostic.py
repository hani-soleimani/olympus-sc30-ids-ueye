r"""Raw-frame appearance diagnostic using the existing separate-size IDS tracker.

Run from the project root after closing DP2 and other camera clients:
    .\.venv\Scripts\python.exe "image processing\tracking\ids_ueye_live_bead_tracking_raw_appearance_diagnostic.py"

The existing detector, 2.2-5.0 px seed gate, 2.0-5.0 px tracking gate,
50 px greedy matcher, and five-missed-frame behavior are unchanged. Each
processed IDS buffer is saved losslessly before software gains or overlays.
Press Q/Esc to stop; camera settings are restored on exit.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
from datetime import datetime
import math
import json
from pathlib import Path
import queue
import statistics
import sys
import threading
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
SEED_MIN_LOCAL_CONTRAST = 10.0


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


def measure_candidate_local_contrast(gray, point):
    """Center-disk mean minus local-annulus median, matching the diagnostics."""
    cx, cy = point.pt
    diameter = max(float(point.size), 1.0)
    outer_r = max(5.0, diameter * 1.8)
    x0, x1 = max(0, int(math.floor(cx-outer_r))), min(gray.shape[1], int(math.ceil(cx+outer_r+1)))
    y0, y1 = max(0, int(math.floor(cy-outer_r))), min(gray.shape[0], int(math.ceil(cy+outer_r+1)))
    patch = gray[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    distance = np.sqrt((xx-cx)**2 + (yy-cy)**2)
    core = patch[distance <= max(1.0, diameter/2.0)]
    bg_inner = max(2.0, diameter/2.0 + 1.0)
    background = patch[(distance >= bg_inner) & (distance <= outer_r)]
    center_mean = float(np.mean(core)) if core.size else float(gray[round(cy), round(cx)])
    background_median = float(np.median(background)) if background.size else float(np.median(patch))
    return center_mean - background_median


def measure_raw_integrated_intensity(gray, point):
    """Sum raw grayscale pixels in the blob disk above its local annulus median."""
    cx, cy = point.pt
    diameter = max(float(point.size), 1.0)
    radius = max(1.0, diameter / 2.0)
    outer = max(5.0, diameter * 1.8)
    x0, x1 = max(0, int(math.floor(cx - outer))), min(gray.shape[1], int(math.ceil(cx + outer + 1)))
    y0, y1 = max(0, int(math.floor(cy - outer))), min(gray.shape[0], int(math.ceil(cy + outer + 1)))
    patch = gray[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    distance = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    core = patch[distance <= radius].astype(np.float64)
    bg_inner = max(2.0, radius + 1.0)
    annulus = patch[(distance >= bg_inner) & (distance <= outer)]
    background = float(np.median(annulus)) if annulus.size else float(np.median(patch))
    if core.size == 0:
        return background, 0.0, 0.0
    return background, float(np.sum(core - background)), float(np.max(core) - background)


def raw_writer_worker(path, frame_queue, errors):
    """Write queued raw camera buffers in frame order; drain the queue on errors."""
    try:
        raw_file = path.open("xb", buffering=8 * 1024 * 1024)
    except Exception as exc:
        errors.append(exc)
        raw_file = None
    expected_frame = 1
    while True:
        item = frame_queue.get()
        try:
            if item is None:
                break
            frame_number, payload = item
            if raw_file is None:
                continue
            try:
                if frame_number != expected_frame:
                    raise RuntimeError(f"raw writer expected frame {expected_frame}, got {frame_number}")
                raw_file.write(payload)
                expected_frame += 1
            except Exception as exc:
                errors.append(exc)
                raw_file.close()
                raw_file = None
        finally:
            frame_queue.task_done()
    if raw_file is not None:
        try:
            raw_file.close()
        except Exception as exc:
            errors.append(exc)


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
    parser.add_argument("--selection-min-size", type=float, default=2.2,
                        help="minimum seed-selection diameter in output pixels")
    parser.add_argument("--selection-max-size", type=float, default=5.0,
                        help="maximum seed-selection diameter in output pixels")
    parser.add_argument("--tracking-min-size", type=float, default=2.0,
                        help="minimum tracking diameter in output pixels (default: 2.0)")
    parser.add_argument("--tracking-max-size", type=float, default=5.0,
                        help="maximum tracking diameter in output pixels; large blobs remain rejected")
    parser.add_argument("--seed-min-local-contrast", type=float, default=10.0,
                        help="minimum local contrast for manual seed candidates only")
    parser.add_argument("--match-distance", type=float, default=50.0,
                        help="maximum frame-to-frame association distance in pixels (default: 50)")
    parser.add_argument("--seconds", type=float, default=0.0,
                        help="optional duration after bead selection; 0 runs until Q/Esc")
    args = parser.parse_args()
    if (args.exposure_ms <= 0 or args.selection_min_size < 0 or
            args.selection_max_size <= args.selection_min_size or
            args.tracking_min_size < 0 or args.tracking_max_size <= args.tracking_min_size):
        parser.error("exposure must be positive and each maximum size must exceed its minimum")
    if args.match_distance <= 0 or args.seconds < 0 or args.seed_min_local_contrast < 0:
        parser.error("match-distance must be positive and seconds nonnegative")

    output_dir = Path(__file__).resolve().parents[2] / "captures"
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    prefix = output_dir / f"live_bead_tracking_raw_appearance_diagnostic_{stamp}"
    video_path = Path(f"{prefix}.mp4")
    csv_path = Path(f"{prefix}_tracks.csv")
    candidate_log_path = Path(f"{prefix}_candidates.csv")
    event_log_path = Path(f"{prefix}_track_events.csv")
    frames_log_path = Path(f"{prefix}_frames.csv")
    raw_path = Path(f"{prefix}_bgr8.raw")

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
        preview_title = "SC30 live bead tracking - Q/Esc to stop"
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
        seeds_frame = first_frame.copy()
        candidates = detect_candidates(seeds_frame, roi, detector,
                                       args.selection_min_size, args.selection_max_size)
        gray_seed = cv2.cvtColor(seeds_frame, cv2.COLOR_BGR2GRAY)
        contrast_candidates = [p for p in candidates if
                               measure_candidate_local_contrast(gray_seed, p) >= args.seed_min_local_contrast]
        print(f"Seed candidates: size {args.selection_min_size:g}-{args.selection_max_size:g} px; "
              f"{len(candidates)} pass size; {len(contrast_candidates)} pass size+contrast "
              f"(>= {args.seed_min_local_contrast:g}).")
        print(f"Tracking candidates: size {args.tracking_min_size:g}-{args.tracking_max_size:g} px; "
              "the original nearest-neighbor assignment and miss handling are unchanged.")
        print("Contrast is used only to filter the initial selection. Tracking uses size and nearest-neighbor position.")
        seeds = choose_seeds(seeds_frame, roi, contrast_candidates)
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
        csv_writer.writerow(["frame", "elapsed_s", "host_timestamp_local", "host_monotonic_ns",
            "exposure_ms", "software_gain_blue", "software_gain_green", "software_gain_red",
            "track_id", "status", "observed_x_px", "observed_y_px", "last_position_x_px",
            "last_position_y_px", "size_px", "missed_frames", "assigned_candidate_index"])
        candidate_handle = open(candidate_log_path, "x", newline="", encoding="utf-8")
        candidate_writer = csv.writer(candidate_handle)
        candidate_writer.writerow([
            "frame", "elapsed_s", "host_timestamp_local", "host_monotonic_ns",
            "exposure_ms", "software_gain_blue", "software_gain_green", "software_gain_red",
            "candidate_index", "x_px", "y_px", "size_px",
            "local_contrast_processed_gray", "local_contrast_raw_gray",
            "raw_gray_background_median", "raw_gray_integrated_intensity",
            "raw_gray_peak_minus_background", "selection_size_pass", "seed_contrast_pass",
            "tracking_size_pass", "distances_to_previous_tracks_px",
            "nearest_track_id", "nearest_distance_px", "tracks_within_match_limit",
            "assigned_track_id", "decision", "possible_id_switch",
            "switch_competing_track_ids",
        ])
        event_handle = open(event_log_path, "x", newline="", encoding="utf-8")
        event_writer = csv.writer(event_handle)
        event_writer.writerow([
            "frame", "elapsed_s", "host_timestamp_local", "host_monotonic_ns",
            "exposure_ms", "software_gain_blue", "software_gain_green", "software_gain_red",
            "track_id", "status", "missed_frames",
            "last_or_current_x_px", "last_or_current_y_px", "assigned_candidate_index",
            "nearest_raw_candidate_index", "nearest_raw_distance_px",
            "nearest_tracking_eligible_candidate_index", "nearest_tracking_eligible_distance_px",
            "possible_id_switch",
        ])
        frames_handle = open(frames_log_path, "x", newline="", encoding="utf-8")
        frames_writer = csv.writer(frames_handle)
        frames_writer.writerow(["frame", "elapsed_s", "host_timestamp_local", "host_monotonic_ns",
            "raw_file", "byte_offset", "payload_bytes", "width", "height", "pitch_bytes_per_row",
            "pixel_format", "exposure_ms", "software_gain_blue", "software_gain_green",
            "software_gain_red"])
        raw_queue = queue.Queue(maxsize=64)
        raw_writer_errors = []
        raw_thread = threading.Thread(target=raw_writer_worker,
            args=(raw_path, raw_queue, raw_writer_errors), daemon=True)
        raw_thread.start()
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
                        host_monotonic_ns = time.perf_counter_ns()
                        host_timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
                        raw = np.frombuffer(payload, np.uint8).reshape(height.value, pitch.value)
                        raw_frame = raw[:, :width.value * 3].reshape(height.value, width.value, 3).copy()
                        frame = cv2.transform(raw_frame, transform)
                        previous_ptr = ptr
                        frame_no += 1
                        elapsed = time.perf_counter() - start_time
                        raw_queue.put((frame_no, payload))
                        gain_blue, gain_green, gain_red = (float(v) for v in np.diag(transform))
                        payload_bytes = len(payload)
                        frames_writer.writerow([frame_no, f"{elapsed:.6f}", host_timestamp,
                            host_monotonic_ns, raw_path.name, (frame_no - 1) * payload_bytes,
                            payload_bytes, width.value, height.value, pitch.value, "BGR8",
                            f"{exposure_applied:.6f}", f"{gain_blue:.4f}",
                            f"{gain_green:.4f}", f"{gain_red:.4f}"])
                        # Keep every raw detector output for diagnostics; apply the
                        # independent tracking-size gate only to the unchanged matcher.
                        raw_candidates = detect_candidates(frame, roi, detector, 0.0, float("inf"))
                        candidates = [p for p in raw_candidates
                                      if args.tracking_min_size <= p.size <= args.tracking_max_size]
                        previous_tracks = tracks
                        processed_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        raw_gray = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2GRAY)
                        local_contrasts = [measure_candidate_local_contrast(processed_gray, p)
                                           for p in raw_candidates]
                        raw_local_contrasts = [measure_candidate_local_contrast(raw_gray, p)
                                               for p in raw_candidates]
                        raw_intensities = [measure_raw_integrated_intensity(raw_gray, p)
                                           for p in raw_candidates]
                        tracking_raw_indices = {
                            id(point): index for index, point in enumerate(raw_candidates)
                            if args.tracking_min_size <= point.size <= args.tracking_max_size
                        }
                        distances = {}
                        for bead_id, state in previous_tracks.items():
                            px, py = state["position"]
                            distances[bead_id] = [
                                math.hypot(point.pt[0] - px, point.pt[1] - py)
                                for point in raw_candidates
                            ]
                        visible, tracks = associate(previous_tracks, candidates, args.match_distance)
                        assigned_raw = {}
                        for bead_id, point in visible.items():
                            raw_index = tracking_raw_indices.get(id(point))
                            if raw_index is not None:
                                assigned_raw[raw_index] = bead_id
                        nearest_by_candidate = []
                        within_by_candidate = []
                        for raw_index in range(len(raw_candidates)):
                            ordered = sorted((values[raw_index], bead_id)
                                             for bead_id, values in distances.items())
                            nearest_by_candidate.append(ordered[0] if ordered else (None, None))
                            within_by_candidate.append([bead_id for distance, bead_id in ordered
                                                        if distance < args.match_distance])
                        for raw_index, point in enumerate(raw_candidates):
                            size_ok_selection = (args.selection_min_size <= point.size <= args.selection_max_size)
                            contrast_ok = local_contrasts[raw_index] >= args.seed_min_local_contrast
                            size_ok_tracking = (args.tracking_min_size <= point.size <= args.tracking_max_size)
                            nearest_distance, nearest_track = nearest_by_candidate[raw_index]
                            competitors = within_by_candidate[raw_index]
                            assigned_id = assigned_raw.get(raw_index)
                            possible_switch = bool(assigned_id is not None and
                                (len(competitors) > 1 or
                                 (nearest_track is not None and nearest_track != assigned_id)))
                            if assigned_id is not None:
                                decision = "assigned_possible_switch" if possible_switch else "assigned"
                            elif point.size < args.tracking_min_size:
                                decision = "rejected_below_tracking_min"
                            elif point.size > args.tracking_max_size:
                                decision = "rejected_above_tracking_max"
                            elif nearest_distance is None:
                                decision = "eligible_unassigned_no_active_track"
                            elif nearest_distance >= args.match_distance:
                                decision = "eligible_unassigned_outside_match_distance"
                            else:
                                decision = "eligible_unassigned_competing_assignment"
                            background, integrated, peak = raw_intensities[raw_index]
                            candidate_writer.writerow([
                                frame_no, f"{elapsed:.6f}", host_timestamp, host_monotonic_ns,
                                f"{exposure_applied:.6f}", f"{gain_blue:.4f}",
                                f"{gain_green:.4f}", f"{gain_red:.4f}",
                                raw_index + 1,
                                f"{point.pt[0]:.3f}", f"{point.pt[1]:.3f}", f"{point.size:.3f}",
                                f"{local_contrasts[raw_index]:.3f}",
                                f"{raw_local_contrasts[raw_index]:.3f}",
                                f"{background:.3f}", f"{integrated:.3f}", f"{peak:.3f}",
                                int(size_ok_selection),
                                int(contrast_ok), int(size_ok_tracking),
                                json.dumps({str(k): round(v[raw_index], 3)
                                            for k, v in distances.items()}, separators=(",", ":")),
                                nearest_track if nearest_track is not None else "",
                                f"{nearest_distance:.3f}" if nearest_distance is not None else "",
                                json.dumps(competitors, separators=(",", ":")),
                                assigned_id if assigned_id is not None else "", decision,
                                int(possible_switch),
                                json.dumps(competitors if possible_switch else [], separators=(",", ":")),
                            ])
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
                            observed_index = next((idx + 1 for idx, tid in assigned_raw.items()
                                                   if tid == bead_id), "")
                            csv_writer.writerow([frame_no, f"{elapsed:.6f}", host_timestamp,
                                host_monotonic_ns, f"{exposure_applied:.6f}", f"{gain_blue:.4f}",
                                f"{gain_green:.4f}", f"{gain_red:.4f}", bead_id, status,
                                f"{point.pt[0]:.3f}" if point is not None else "",
                                f"{point.pt[1]:.3f}" if point is not None else "",
                                f"{position[0]:.3f}", f"{position[1]:.3f}", f"{size:.3f}",
                                state.get("missed", 0), observed_index])
                            all_raw_distances = distances.get(bead_id, [])
                            raw_order = sorted(enumerate(all_raw_distances, 1), key=lambda pair: pair[1])
                            eligible_order = [(index + 1, distance)
                                              for index, (candidate, distance) in
                                              enumerate(zip(raw_candidates, all_raw_distances))
                                              if args.tracking_min_size <= candidate.size <= args.tracking_max_size]
                            eligible_order.sort(key=lambda pair: pair[1])
                            event_candidate_index, event_distance = raw_order[0] if raw_order else ("", "")
                            eligible_index, eligible_distance = eligible_order[0] if eligible_order else ("", "")
                            assigned_index = next((idx + 1 for idx, tid in assigned_raw.items()
                                                   if tid == bead_id), "")
                            # Candidate rows carry the switch flag; this track-level
                            # field is computed directly from the assigned candidate.
                            if assigned_index:
                                ai = int(assigned_index) - 1
                                nearest_track = nearest_by_candidate[ai][1]
                                event_switch = int(len(within_by_candidate[ai]) > 1 or
                                                   (nearest_track is not None and nearest_track != bead_id))
                            else:
                                event_switch = 0
                            event_writer.writerow([
                                frame_no, f"{elapsed:.6f}", host_timestamp, host_monotonic_ns,
                                f"{exposure_applied:.6f}", f"{gain_blue:.4f}", f"{gain_green:.4f}",
                                f"{gain_red:.4f}", bead_id, status, state.get("missed", 0),
                                f"{position[0]:.3f}", f"{position[1]:.3f}", assigned_index,
                                event_candidate_index,
                                f"{event_distance:.3f}" if event_distance != "" else "",
                                eligible_index,
                                f"{eligible_distance:.3f}" if eligible_distance != "" else "",
                                event_switch,
                            ])
                        if frame_no % 35 == 0:
                            csv_handle.flush()
                            candidate_handle.flush()
                            event_handle.flush()
                            frames_handle.flush()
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
                          f"missed={lost_count}, raw_write_queue={raw_queue.qsize()}/64", flush=True)
                    last_report = now
        finally:
            writer.release()
            raw_queue.put(None)
            raw_queue.join()
            raw_thread.join()
            csv_handle.close()
            candidate_handle.close()
            event_handle.close()
            frames_handle.close()
            if raw_writer_errors:
                raise RuntimeError(f"raw frame writer failed: {raw_writer_errors[0]}")
        elapsed = time.perf_counter() - start_time
        final_fps = shown / elapsed if elapsed else 0
        print(f"Finished: frames={shown}, elapsed={elapsed:.2f}s, loop/display FPS={final_fps:.2f}")
        print(f"Saved annotated movie: {video_path}")
        print(f"Saved track data: {csv_path}")
        print(f"Saved candidate measurements/assignments: {candidate_log_path}")
        print(f"Saved track events: {event_log_path}")
        print(f"Saved frame timestamp/byte-offset manifest: {frames_log_path}")
        raw_bytes = raw_path.stat().st_size if raw_path.exists() else 0
        print(f"Saved unmodified lossless BGR8 stream: {raw_path} ({raw_bytes} bytes)")
        print(f"Raw frames saved: {frame_no}; payload per frame: {pitch.value * height.value} bytes (pitch included)")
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
