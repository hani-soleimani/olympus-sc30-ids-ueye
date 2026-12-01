# Bead detection diagnostics

These standalone camera diagnostics compare bead candidate appearance and size-filter behavior. They require the IDS camera to be available and should only be run after closing DP2 and other camera clients.

Run from the repository root:

    .\.venv\Scripts\python.exe "image processing\detection\ids_ueye_live_intensity_comparison.py"
    .\.venv\Scripts\python.exe "image processing\detection\ids_ueye_live_bead_tracking_separate_size_filter_diagnostic.py"

The active live tracker and remaining tracking diagnostics are in image processing/tracking/. Camera acquisition and preview experiments remain in experiments/.
