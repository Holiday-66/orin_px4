import os
code_dir = os.path.dirname(os.path.realpath(__file__))

import cv2
import numpy as np
import torch
import pyrealsense2 as rs
import time

from PIL import Image
from typing import Optional

from ultralytics import YOLO, SAM, FastSAM
import random

from Grounded_SAM2.grounded_sam2 import grounded_segmentation

def create_mask():
    points = []
    mask_path = f'{code_dir}/mask.png'

    def select_points(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            cv2.circle(image_display, (x, y), 3, (0, 255, 0), -1)
            cv2.imshow("Image", image_display)

    def generate_mask(image, points):
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        points_array = np.array(points, dtype=np.int32)
        cv2.fillPoly(mask, [points_array], 255)
        return mask

    # Configure depth and color streams
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

    # Start streaming
    pipeline.start(config)

    try:
        # Wait for 1 second to allow the camera to warm up
        time.sleep(1)
        # Wait for a coherent pair of frames: depth and color    
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()

        if not color_frame:
            raise Exception("Could not capture color frame")

        # Convert image to numpy array
        image = np.asanyarray(color_frame.get_data())
        image_display = image.copy()

        cv2.namedWindow("Image")
        cv2.setMouseCallback("Image", select_points)

        print("Click on the image to select points. Press Enter when done.")

        while True:
            cv2.imshow("Image", image_display)
            key = cv2.waitKey(1) & 0xFF
            if key == 13:  # Enter key
                break

        mask = generate_mask(image, points)

        # Save the mask image
        cv2.imwrite(mask_path, mask)
        cv2.destroyAllWindows()

        return mask_path

    finally:
        # Stop streaming
        pipeline.stop()


def seg_create_mask(
    conf_threshold: float = 0.1,
    mask_path: str = f'{code_dir}/mask.png',
    max_outline_masks: int = None
) -> str:
    """
    Capture a single RGB frame from a RealSense camera, run YOLO segmentation,
    allow the user to select one or more object masks by clicking,
    and save the combined binary mask to disk.
    Returns the path to the saved mask image.
    """
    # 1. Initialize RealSense pipeline (RGB only)
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    profile = pipeline.start(config)

    try:
        # Warm up
        rs.align(rs.stream.color)
        for _ in range(5):
            pipeline.wait_for_frames()

        # Capture one frame
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            raise RuntimeError("Failed to capture color frame")
        image = np.asanyarray(color_frame.get_data())
        H, W = image.shape[:2]

        # 2. Load YOLO segmentation model
        # model = YOLO(f'{code_dir}/weights/yolo11n-seg.pt')
        # model = SAM(f'{code_dir}/weights/sam2.1_t.pt')
        model = FastSAM(f'{code_dir}/weights/FastSAM-s.pt')
        results = model(image, conf=conf_threshold)
        masks = results[0].masks.data  # shape: [N, H, W], dtype: bool
        N = masks.shape[0]
        if N == 0:
            raise RuntimeError("No objects detected by YOLO.")

        # 3. Prepare visualization
        # Generate random color for each mask
        colors   = [tuple(random.randint(0,255) for _ in range(3)) for _ in range(N)]
        selected = set()
        display  = image.copy()

        # Pre-compute mask numpy arrays and areas
        mask_np  = [m.cpu().numpy().astype(np.uint8) for m in masks]
        areas    = [int(m.sum()) for m in mask_np]
        idxs     = list(range(N))

        # Optionally sort+cap outlines
        if max_outline_masks is not None and N > max_outline_masks:
            # keep only the largest max_outline_masks masks for outlining
            idxs = sorted(idxs, key=lambda i: areas[i], reverse=True)[:max_outline_masks]

        def draw_display():
            nonlocal display
            disp = image.copy()

            # 1) outline every kept mask in thin gray
            for i in idxs:
                cnts, _ = cv2.findContours(mask_np[i], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for c in cnts:
                    cv2.drawContours(disp, [c], -1, (200,200,200), 1)
                # label
                M = cv2.moments(mask_np[i])
                if M['m00'] > 0:
                    cx = int(M['m10']/M['m00'])
                    cy = int(M['m01']/M['m00'])
                    cv2.putText(disp, str(i), (cx, cy),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

            # 2) fill only the *selected* masks
            for i in selected:
                m = mask_np[i] * 255
                colored = np.zeros_like(image)
                colored[m==255] = colors[i]
                cv2.addWeighted(colored, 0.4, disp, 0.6, 0, disp)
                # draw a brighter contour
                cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for c in cnts:
                    cv2.drawContours(disp, [c], -1, (255,255,255), 2)

            display = disp

        # initial draw
        draw_display()

        # mouse callback remains the same, but uses the new draw_display()
        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                for i in idxs:
                    if masks[i, y, x]:
                        if i in selected:
                            selected.remove(i)
                        else:
                            selected.add(i)
                        draw_display()
                        cv2.imshow('Select Masks', display)
                        break

        cv2.namedWindow('Select Masks', cv2.WINDOW_NORMAL)
        cv2.setMouseCallback('Select Masks', on_mouse)

        print("Click on objects to select/deselect. Press Enter to confirm.")
        while True:
            cv2.imshow('Select Masks', display)
            key = cv2.waitKey(1) & 0xFF
            if key == 13:  # Enter
                break

        # 4. Combine selected masks
        final_mask = np.zeros((H, W), dtype=np.uint8)
        for i in selected:
            m = masks[i].cpu().numpy().astype(np.uint8)
            final_mask = cv2.bitwise_or(final_mask, m * 255)

        # 5. Save and cleanup
        # cv2.imwrite(mask_path, final_mask)
        cv2.destroyAllWindows()
        # print(f"Mask saved to {mask_path}")
        return final_mask

    finally:
        pipeline.stop()

def seg_create_mask_rgb(
    image: np.ndarray,
    conf_threshold: float = 0.1,
    max_outline_masks: int = None
) -> str:
    """
    Capture a single RGB frame from a RealSense camera, run YOLO segmentation,
    allow the user to select one or more object masks by clicking,
    and save the combined binary mask to disk.
    Returns the path to the saved mask image.
    """
    H, W = image.shape[:2]

    # 2. Load YOLO segmentation model
    # model = YOLO(f'{code_dir}/weights/yolo11n-seg.pt')
    # model = SAM(f'{code_dir}/weights/sam2.1_t.pt')
    model = FastSAM(f'{code_dir}/weights/FastSAM-s.pt')
    results = model(image, conf=conf_threshold)
    masks = results[0].masks.data  # shape: [N, H, W], dtype: bool
    N = masks.shape[0]
    if N == 0:
        raise RuntimeError("No objects detected by YOLO.")

    # 3. Prepare visualization
    # Generate random color for each mask
    colors   = [tuple(random.randint(0,255) for _ in range(3)) for _ in range(N)]
    selected = set()
    display  = image.copy()

    # Pre-compute mask numpy arrays and areas
    mask_np  = [m.cpu().numpy().astype(np.uint8) for m in masks]
    areas    = [int(m.sum()) for m in mask_np]
    idxs     = list(range(N))

    # Optionally sort+cap outlines
    if max_outline_masks is not None and N > max_outline_masks:
        # keep only the largest max_outline_masks masks for outlining
        idxs = sorted(idxs, key=lambda i: areas[i], reverse=True)[:max_outline_masks]

    def draw_display():
        nonlocal display
        disp = image.copy()

        # 1) outline every kept mask in thin gray
        for i in idxs:
            cnts, _ = cv2.findContours(mask_np[i], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                cv2.drawContours(disp, [c], -1, (200,200,200), 1)
            # label
            M = cv2.moments(mask_np[i])
            if M['m00'] > 0:
                cx = int(M['m10']/M['m00'])
                cy = int(M['m01']/M['m00'])
                cv2.putText(disp, str(i), (cx, cy),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

        # 2) fill only the *selected* masks
        for i in selected:
            m = mask_np[i] * 255
            colored = np.zeros_like(image)
            colored[m==255] = colors[i]
            cv2.addWeighted(colored, 0.4, disp, 0.6, 0, disp)
            # draw a brighter contour
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                cv2.drawContours(disp, [c], -1, (255,255,255), 2)

        display = disp

    # initial draw
    draw_display()

    # mouse callback remains the same, but uses the new draw_display()
    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            for i in idxs:
                if masks[i, y, x]:
                    if i in selected:
                        selected.remove(i)
                    else:
                        selected.add(i)
                    draw_display()
                    cv2.imshow('Select Masks', display)
                    break

    cv2.namedWindow('Select Masks', cv2.WINDOW_NORMAL)
    cv2.setMouseCallback('Select Masks', on_mouse)

    print("Click on objects to select/deselect. Press Enter to confirm.")
    while True:
        cv2.imshow('Select Masks', display)
        key = cv2.waitKey(1) & 0xFF
        if key == 13:  # Enter
            break

    # 4. Combine selected masks
    final_mask = np.zeros((H, W), dtype=np.uint8)
    for i in selected:
        m = masks[i].cpu().numpy().astype(np.uint8)
        final_mask = cv2.bitwise_or(final_mask, m * 255)

    # 5. Save and cleanup
    # cv2.imwrite(mask_path, final_mask)
    cv2.destroyAllWindows()
    # print(f"Mask saved to {mask_path}")
    return final_mask

def grounded_sam2_create_mask(
    image: np.ndarray,
    labels: str,
    bbox_threshold: float = 0.3,
    text_threshold: float = 0.2,
    detector_id: Optional[str] = "onnx-community/grounding-dino-tiny-ONNX",
    segmenter_id: Optional[str] = "facebook/sam2.1-hiera-large",
    polygon_refinement: bool = True,
    device = "cuda" if torch.cuda.is_available() else "cpu"
) -> np.ndarray:
    """
    Run Grounded-SAM2 and return only the mask from the highest-score detection.
    Returns a single (H, W) uint8 mask (0/255). If no mask is found, returns all zeros.
    """
    H, W = image.shape[:2]
    pil_img = Image.fromarray(image) if isinstance(image, np.ndarray) else image

    # detect -> segment (your existing pipeline)
    _, detections = grounded_segmentation(
        image=pil_img,
        labels=labels,
        threshold=bbox_threshold,
        text_threshold=text_threshold,
        polygon_refinement=polygon_refinement,
        detector_id=detector_id,
        segmenter_id=segmenter_id,
        device=device,
    )

    # pick the best-scoring detection that has a mask
    best = None
    best_score = -float("inf")
    for det in detections:
        if det.mask is not None and det.score > best_score:
            best = det
            best_score = det.score

    # no valid mask -> return empty
    if best is None:
        return np.zeros((H, W), dtype=np.uint8)

    m = np.asarray(best.mask)

    # binarize to {0,255}
    if m.dtype != np.uint8:
        # if it's bool/float/logits, threshold >0
        m = (m > 0).astype(np.uint8) * 255

    # collapse any stray channel dim
    if m.ndim == 3:
        # use max across channels in case it's (H,W,3) or similar
        m = m.max(axis=-1).astype(np.uint8)

    # defensive resize (should already match from post_process)
    if m.shape != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)

    return m


if __name__ == "__main__":
    mask_file_path = create_mask()
    print(f"Mask saved at: {mask_file_path}")
