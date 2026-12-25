"""ROI inference: the same detector runs on the full frame and on fixed zoomed-in windows of it.
The windows come from analysis/detection/spatial_analysis.py (val only): they hold most of the small cars."""
import torch
from torchvision.ops import nms

# Per camera: windows (x, y, width, height) in 4K pixels, best first (work/spatial_analysis/roi_candidates.csv).
WINDOWS = {
    "cam01": [(1440, 0, 1280, 720), (0, 0, 1280, 720), (360, 0, 1280, 720)],
    "cam02": [(1440, 0, 1280, 720), (0, 0, 1280, 720)],
    "cam03": [(1440, 0, 1280, 720), (0, 0, 1280, 720), (2560, 0, 1280, 720)],
    "cam04": [(1320, 0, 1280, 720), (0, 0, 1280, 720)],
}
EDGE = 8          # window boxes this close (4K px) to a cut edge are dropped: that car may be cut in half
OVERLAP = 0.5     # boxes that overlap more than this are the same car: only the surer one is kept


def predict_window(detector, model, frame, window):
    """Boxes in one window of a 4K PIL frame, moved back to 4K pixels; boxes touching a cut edge are dropped
    (the full frame still sees those cars whole). A window side on the frame border is not a cut edge."""
    x, y, w, h = window
    boxes = []
    for x1, y1, x2, y2, score in detector.predict(model, frame.crop((x, y, x + w, y + h))):
        cut = ((x > 0 and x1 < EDGE) or (y > 0 and y1 < EDGE)
               or (x + w < frame.width and x2 > w - EDGE) or (y + h < frame.height and y2 > h - EDGE))
        if not cut:
            boxes.append((x1 + x, y1 + y, x2 + x, y2 + y, score))
    return boxes


def merge(boxes):
    """Boxes (x1, y1, x2, y2, score) from all passes over one frame; a car found twice is kept once."""
    if not boxes:
        return []
    t = torch.tensor(boxes, dtype=torch.float32)
    return [boxes[i] for i in nms(t[:, :4], t[:, 4], OVERLAP).tolist()]
