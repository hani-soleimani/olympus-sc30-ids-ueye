r"""Live IDS frame source for the original manual video bead tracker.

Run from the project root after closing DP2 and any other camera client:
    .\.venv\Scripts\python.exe "image processing\tracking\ids_ueye_live_manual_video_tracker_50px_experiment.py"

Uses validated BGR8, 2x2 binning, 50 MHz pixel clock, approximately 10 ms
exposure, and driver-maximum frame rate. Tracking reuses the original
bead_tracking_manual_help.py detection, manual seed selection, greedy
nearest-neighbor matching, five-miss retention, and visible-only output.
Press Q/Esc to finish. Camera settings are restored on exit.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
from datetime import datetime, timezone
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
MAX_MATCH_DISTANCE = 50.0
ORIGINAL_VIDEO_SIZE = (452, 560)
ORIGINAL_ROI = (74, 253, 279, 178)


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


def convert_to_grayscale(image):
    """Original video tracker grayscale conversion."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def create_detector():
    """Copied from bead_detection.py; unchanged detector parameters."""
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


def map_original_roi(frame_width, frame_height):
    """Scale the old fixed-pixel ROI proportionally to the live frame size."""
    sx = frame_width / ORIGINAL_VIDEO_SIZE[0]
    sy = frame_height / ORIGINAL_VIDEO_SIZE[1]
    x, y, width, height = ORIGINAL_ROI
    mapped = (round(x * sx), round(y * sy), round(width * sx), round(height * sy))
    return mapped


def detect_candidates(frame, roi):
    """Original manual tracker detection: grayscale crop, all blob sizes."""
    x, y, width, height = roi
    gray = convert_to_grayscale(frame)
    roi_gray = gray[y:y + height, x:x + width]
    points = create_detector().detect(roi_gray)
    return [cv2.KeyPoint(p.pt[0] + x, p.pt[1] + y, p.size) for p in points]


def choose_beads(frame, candidates, roi):
    """Original manual center picking; clicks need not coincide with a detection."""
    selected = []
    window = "Confirm beads - left click add, right click undo, Enter accept, Esc cancel"

    def redraw():
        view = frame.copy()
        x, y, width, height = roi
        cv2.rectangle(view, (x, y), (x + width - 1, y + height - 1), (255, 255, 0), 2)
        for number, point in enumerate(candidates, 1):
            radius = max(3, round(point.size / 2))
            cv2.circle(view, (round(point.pt[0]), round(point.pt[1])), radius, (0, 180, 255), 1)
            cv2.putText(view, str(number), (round(point.pt[0]) + 3, round(point.pt[1]) - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 180, 255), 1)
        for number, (cx, cy) in enumerate(selected, 1):
            cv2.drawMarker(view, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 12, 2)
            cv2.putText(view, f"T{number}", (cx + 5, cy - 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (0, 255, 0), 1)
        cv2.putText(view, f"Candidates: {len(candidates)} | Confirmed: {len(selected)}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        return view

    def mouse(event, mouse_x, mouse_y, _flags, _userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            selected.append((mouse_x, mouse_y))
        elif event == cv2.EVENT_RBUTTONDOWN and selected:
            selected.pop()

    print("Click true bead centers; right-click undoes; Enter accepts; Esc cancels.")
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, mouse)
    try:
        while True:
            cv2.imshow(window, redraw())
            key = cv2.waitKey(30) & 0xFF
            if key in (13, 10):
                return selected
            if key == 27:
                return None
    finally:
        cv2.destroyWindow(window)


def match_targets(previous, candidates):
    """Original greedy nearest-neighbor matcher, without prediction or ambiguity rules."""
    pairs = []
    for bead_id, track in previous.items():
        for index, point in enumerate(candidates):
            distance = math.hypot(point.pt[0] - track["position"][0],
                                  point.pt[1] - track["position"][1])
            if distance < MAX_MATCH_DISTANCE:
                pairs.append((distance, bead_id, index))
    assigned, used_ids = {}, set()
    for _, bead_id, index in sorted(pairs):
        if bead_id not in used_ids and index not in assigned:
            assigned[index] = bead_id
            used_ids.add(bead_id)
    visible = [(assigned[index], point) for index, point in enumerate(candidates)
               if index in assigned]
    current = {bead_id: {"position": point.pt, "missed": 0}
               for bead_id, point in visible}
    for bead_id, track in previous.items():
        if bead_id not in current and track["missed"] < MAX_MISSED_FRAMES:
            current[bead_id] = {"position": track["position"],
                                "missed": track["missed"] + 1}
    return visible, current


def annotate(frame, visible, frame_number, roi):
    """Original confirmed-detection annotation with live-scaled ROI coordinates."""
    result = frame.copy()
    x, y, width, height = roi
    cv2.rectangle(result, (x, y), (x + width - 1, y + height - 1), (255, 255, 0), 2)
    for bead_id, point in visible:
        cv2.drawKeypoints(result, [point], result, (0, 255, 0),
                          cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
        cv2.putText(result, str(bead_id), (round(point.pt[0] + point.size / 2),
                    round(point.pt[1] - point.size / 2)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(result, f"Frame {frame_number} | Confirmed targets: {len(visible)}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", default=TARGET_SERIAL)
    parser.add_argument("--exposure-ms", type=float, default=10.0)
    parser.add_argument("--roi", nargs=4, type=int, default=None, metavar=("X", "Y", "W", "H"),
                        help="explicit live-frame ROI; default scales the original video ROI proportionally")
    parser.add_argument("--seconds", type=float, default=0.0,
                        help="optional duration after bead selection; 0 runs until Q/Esc")
    args = parser.parse_args()
    if args.exposure_ms <= 0 or args.seconds < 0:
        parser.error("exposure must be positive and seconds nonnegative")

    output_dir = Path(__file__).resolve().parents[2] / "captures"
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = output_dir / f"live_manual_video_tracker_50px_{stamp}.csv"
    frame_log_path = output_dir / f"live_manual_video_tracker_50px_{stamp}_frames.csv"
    video_path = output_dir / f"live_manual_video_tracker_50px_{stamp}.mp4"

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
        slot_by_ptr = {mem.value: i for i, (mem, _mem_id) in enumerate(buffers)}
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

        roi = tuple(args.roi) if args.roi is not None else map_original_roi(width.value, height.value)
        x, y, roi_w, roi_h = roi
        if x < 0 or y < 0 or roi_w <= 0 or roi_h <= 0 or x + roi_w > width.value or y + roi_h > height.value:
            raise ValueError(f"ROI {roi} is outside live frame {width.value}x{height.value}")
        print(f"Original video ROI {ORIGINAL_ROI} on {ORIGINAL_VIDEO_SIZE[0]}x{ORIGINAL_VIDEO_SIZE[1]}; "
              f"live ROI={roi} on {width.value}x{height.value}. Override with --roi X Y W H.", flush=True)
        print("Adjust the existing exposure/color sliders if needed. The first live frame is used for bead selection.", flush=True)
        first_frame = None
        previous_ptr = None
        seed_slot = None
        seed_active_id = None
        seed_memory_id = None
        seed_utc = None
        seed_monotonic_ns = None
        wait_deadline = time.perf_counter() + 10
        while first_frame is None:
            transform = update_controls()
            active_id, active_ptr, last_ptr = c_int(), c_void_p(), c_void_p()
            rc = get_active(handle, ctypes.byref(active_id), ctypes.byref(active_ptr), ctypes.byref(last_ptr))
            ptr = last_ptr.value
            if rc == IS_SUCCESS and ptr and ptr in mapping and ptr != previous_ptr:
                mem_id = mapping[ptr]
                if lock_buffer(handle, mem_id, c_void_p(ptr)) == IS_SUCCESS:
                    payload = ctypes.string_at(ptr, pitch.value * height.value)
                    check("unlock seed buffer", unlock_buffer(handle, mem_id, c_void_p(ptr)))
                    raw = np.frombuffer(payload, np.uint8).reshape(height.value, pitch.value)
                    first_frame = raw[:, :width.value * 3].reshape(height.value, width.value, 3).copy()
                    first_frame = cv2.transform(first_frame, transform)
                    previous_ptr = ptr
                    seed_slot = slot_by_ptr[ptr]
                    seed_active_id = active_id.value
                    seed_memory_id = mapping[ptr]
                    seed_utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
                    seed_monotonic_ns = time.perf_counter_ns()
            if first_frame is not None:
                seed_view = first_frame.copy()
                cv2.rectangle(seed_view, (x, y), (x + roi_w - 1, y + roi_h - 1), (255, 255, 0), 2)
                cv2.putText(seed_view, "Select beads in the next window; Q/Esc cancels",
                            (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow(preview_title, seed_view)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                print("Cancelled before bead selection; no movie recorded.")
                return 0
            if first_frame is None and time.perf_counter() >= wait_deadline:
                raise RuntimeError("No IDS sequence frame arrived within 10 seconds")
            if first_frame is None:
                time.sleep(0.001)
        candidates = detect_candidates(first_frame, roi)
        print(f"Seed frame candidates in original-style ROI: {len(candidates)}")
        seeds = choose_beads(first_frame, candidates, roi)
        if seeds is None or not seeds:
            print("No beads confirmed; no movie recorded.")
            return 0

        tracks = {i: {"position": pos, "missed": 0}
                  for i, pos in enumerate(seeds, 1)}
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 max(1.0, applied_rate.value), (width.value, height.value))
        if not writer.isOpened():
            raise RuntimeError(f"Could not create video file: {video_path}")
        csv_handle = open(csv_path, "x", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_handle)
        csv_writer.writerow(["frame_number", "track_id", "x", "y", "size",
                             "host_timestamp_utc", "host_elapsed_s"])
        frame_log = open(frame_log_path, "x", newline="", encoding="utf-8")
        frame_writer = csv.writer(frame_log)
        frame_writer.writerow(["frame_number", "host_timestamp_utc", "host_monotonic_ns",
                               "host_elapsed_s", "host_interval_ms", "is_getactseqbuf_active_id",
                               "last_buffer_memory_id", "buffer_index", "buffer_gap_min_modulo",
                               "estimated_frames_elapsed", "estimated_skipped_frames"])
        print("Tracking started with the original greedy nearest-neighbor algorithm (<50 px). "
              "Press Q/Esc to stop.", flush=True)
        frame_no = shown = 1
        start_time = time.perf_counter()
        tracking_start_ns = time.perf_counter_ns()
        previous_display = None
        previous_buffer_slot = None
        intervals = []
        last_report = start_time
        # As in the original video script, clicked centers are the first-frame confirmed positions.
        seed_points = [(i, cv2.KeyPoint(float(x0), float(y0), 1.0))
                       for i, (x0, y0) in enumerate(seeds, 1)]
        seed_annotated = annotate(first_frame, seed_points, frame_no, roi)
        writer.write(seed_annotated)
        cv2.imshow(preview_title, seed_annotated)
        for bead_id, point in seed_points:
            csv_writer.writerow([frame_no, bead_id, point.pt[0], point.pt[1], point.size,
                                 seed_utc, "0.000000"])
        frame_writer.writerow([frame_no, seed_utc, seed_monotonic_ns, "0.000000", "",
                               seed_active_id, seed_memory_id, seed_slot, "", "", ""])
        cv2.waitKey(1)
        # Seed selection takes user time; start frame-gap timing afresh after it.
        previous_ptr = None
        visible_pairs = seed_points
        try:
            while args.seconds == 0 or time.perf_counter() - start_time < args.seconds:
                active_id, active_ptr, last_ptr = c_int(), c_void_p(), c_void_p()
                rc = get_active(handle, ctypes.byref(active_id), ctypes.byref(active_ptr), ctypes.byref(last_ptr))
                ptr = last_ptr.value
                if rc == IS_SUCCESS and ptr and ptr in mapping and ptr != previous_ptr:
                    transform = update_controls()
                    mem_id = mapping[ptr]
                    if lock_buffer(handle, mem_id, c_void_p(ptr)) == IS_SUCCESS:
                        host_ns = time.perf_counter_ns()
                        host_utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
                        payload = ctypes.string_at(ptr, pitch.value * height.value)
                        unlock_rc = unlock_buffer(handle, mem_id, c_void_p(ptr))
                        check("unlock sequence buffer", unlock_rc)
                        raw = np.frombuffer(payload, np.uint8).reshape(height.value, pitch.value)
                        frame = raw[:, :width.value * 3].reshape(height.value, width.value, 3).copy()
                        frame = cv2.transform(frame, transform)
                        previous_ptr = ptr
                        frame_no += 1
                        elapsed = (host_ns - tracking_start_ns) / 1e9
                        slot = slot_by_ptr[ptr]
                        interval_ms = ((host_ns - previous_display) / 1e6
                                       if previous_display is not None else None)
                        if interval_ms is not None:
                            intervals.append(interval_ms / 1000.0)
                            slot_gap_min = max(0, (slot - previous_buffer_slot) % BUFFER_COUNT - 1)
                            frames_elapsed = max(1, round((interval_ms / 1000.0) * applied_rate.value))
                            skipped_estimate = max(0, frames_elapsed - 1)
                        else:
                            slot_gap_min = frames_elapsed = skipped_estimate = None
                        previous_display = host_ns
                        previous_buffer_slot = slot
                        candidates = detect_candidates(frame, roi)
                        visible_pairs, tracks = match_targets(tracks, candidates)
                        now = time.perf_counter()
                        shown += 1
                        displayed_fps = ((shown - 1) / (now - start_time) if shown > 1 else 0.0)
                        annotated = annotate(frame, visible_pairs, frame_no, roi)
                        writer.write(annotated)
                        for bead_id, point in visible_pairs:
                            csv_writer.writerow([frame_no, bead_id, f"{point.pt[0]:.3f}",
                                                 f"{point.pt[1]:.3f}", f"{point.size:.3f}",
                                                 host_utc, f"{elapsed:.6f}"])
                        frame_writer.writerow([frame_no, host_utc, host_ns, f"{elapsed:.6f}",
                            f"{interval_ms:.3f}" if interval_ms is not None else "", active_id.value, mapping[ptr], slot,
                            slot_gap_min if slot_gap_min is not None else "",
                            frames_elapsed if frames_elapsed is not None else "",
                            skipped_estimate if skipped_estimate is not None else ""])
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
                    print(f"processed={shown}, displayed_fps={rate:.2f}, visible={len(visible_pairs)}, "
                          f"retained_ids={len(tracks)}", flush=True)
                    last_report = now
        finally:
            writer.release()
            csv_handle.close()
            frame_log.close()
        elapsed = time.perf_counter() - start_time
        final_fps = shown / elapsed if elapsed else 0
        print(f"Finished: frames={shown}, elapsed={elapsed:.2f}s, loop/display FPS={final_fps:.2f}")
        print(f"Saved annotated movie: {video_path}")
        print(f"Saved track data: {csv_path}")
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
