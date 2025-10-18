import random
from dataclasses import dataclass
from typing import Any, List, Dict, Optional, Union, Tuple

import cv2
import torch
import requests
import numpy as np
from PIL import Image
import plotly.express as px
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from transformers import (
    AutoModelForMaskGeneration, AutoProcessor, AutoModelForZeroShotObjectDetection,
    Sam2Processor, Sam2Model
)

@dataclass
class BoundingBox:
    xmin: int
    ymin: int
    xmax: int
    ymax: int

    @property
    def xyxy(self) -> List[float]:
        return [self.xmin, self.ymin, self.xmax, self.ymax]

@dataclass
class DetectionResult:
    score: float
    label: str
    box: BoundingBox
    mask: Optional[np.array] = None

    @classmethod
    def from_hf_postprocess(cls, d: Dict[str, Any]) -> List["DetectionResult"]:
        """
        Convert the HF GroundingDINO post-process output for ONE image
        (a dict with 'boxes', 'scores', 'labels') into a list of DetectionResult.
        """
        boxes = d["boxes"]
        scores = d["scores"]
        labels = d["labels"]

        # to cpu / numpy / list for easy iteration
        if isinstance(boxes, torch.Tensor):
            boxes = boxes.detach().cpu().numpy()
        if isinstance(scores, torch.Tensor):
            scores = scores.detach().cpu().numpy()

        results: List[DetectionResult] = []
        for s, lbl, (xmin, ymin, xmax, ymax) in zip(scores, labels, boxes):
            results.append(
                cls(
                    score=float(s),
                    label=str(lbl),
                    box=BoundingBox(
                        xmin=int(round(float(xmin))),
                        ymin=int(round(float(ymin))),
                        xmax=int(round(float(xmax))),
                        ymax=int(round(float(ymax))),
                    ),
                )
            )
        return results

def annotate(image: Union[Image.Image, np.ndarray], detection_results: List[DetectionResult]) -> np.ndarray:
    # Convert PIL Image to OpenCV format
    image_cv2 = np.array(image) if isinstance(image, Image.Image) else image
    image_cv2 = cv2.cvtColor(image_cv2, cv2.COLOR_RGB2BGR)

    # Iterate over detections and add bounding boxes and masks
    for detection in detection_results:
        label = detection.label
        score = detection.score
        box = detection.box
        mask = detection.mask

        # Sample a random color for each detection
        color = np.random.randint(0, 256, size=3)

        # Draw bounding box
        cv2.rectangle(image_cv2, (box.xmin, box.ymin), (box.xmax, box.ymax), color.tolist(), 2)
        cv2.putText(image_cv2, f'{label}: {score:.2f}', (box.xmin, box.ymin - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color.tolist(), 2)

        # If mask is available, apply it
        if mask is not None:
            # Convert mask to uint8
            mask_uint8 = (mask * 255).astype(np.uint8)
            contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image_cv2, contours, -1, color.tolist(), 2)

    return cv2.cvtColor(image_cv2, cv2.COLOR_BGR2RGB)

def plot_detections(
    image: Union[Image.Image, np.ndarray],
    detections: List[DetectionResult],
    save_name: Optional[str] = None
) -> None:
    annotated_image = annotate(image, detections)
    if save_name:
        # saves exactly at annotated.shape (no DPI/figure scaling)
        from matplotlib.image import imsave
        imsave(save_name, annotated_image)
        return

def random_named_css_colors(num_colors: int) -> List[str]:
    """
    Returns a list of randomly selected named CSS colors.

    Args:
    - num_colors (int): Number of random colors to generate.

    Returns:
    - list: List of randomly selected named CSS colors.
    """
    # List of named CSS colors
    named_css_colors = [
        'aliceblue', 'antiquewhite', 'aqua', 'aquamarine', 'azure', 'beige', 'bisque', 'black', 'blanchedalmond',
        'blue', 'blueviolet', 'brown', 'burlywood', 'cadetblue', 'chartreuse', 'chocolate', 'coral', 'cornflowerblue',
        'cornsilk', 'crimson', 'cyan', 'darkblue', 'darkcyan', 'darkgoldenrod', 'darkgray', 'darkgreen', 'darkgrey',
        'darkkhaki', 'darkmagenta', 'darkolivegreen', 'darkorange', 'darkorchid', 'darkred', 'darksalmon', 'darkseagreen',
        'darkslateblue', 'darkslategray', 'darkslategrey', 'darkturquoise', 'darkviolet', 'deeppink', 'deepskyblue',
        'dimgray', 'dimgrey', 'dodgerblue', 'firebrick', 'floralwhite', 'forestgreen', 'fuchsia', 'gainsboro', 'ghostwhite',
        'gold', 'goldenrod', 'gray', 'green', 'greenyellow', 'grey', 'honeydew', 'hotpink', 'indianred', 'indigo', 'ivory',
        'khaki', 'lavender', 'lavenderblush', 'lawngreen', 'lemonchiffon', 'lightblue', 'lightcoral', 'lightcyan', 'lightgoldenrodyellow',
        'lightgray', 'lightgreen', 'lightgrey', 'lightpink', 'lightsalmon', 'lightseagreen', 'lightskyblue', 'lightslategray',
        'lightslategrey', 'lightsteelblue', 'lightyellow', 'lime', 'limegreen', 'linen', 'magenta', 'maroon', 'mediumaquamarine',
        'mediumblue', 'mediumorchid', 'mediumpurple', 'mediumseagreen', 'mediumslateblue', 'mediumspringgreen', 'mediumturquoise',
        'mediumvioletred', 'midnightblue', 'mintcream', 'mistyrose', 'moccasin', 'navajowhite', 'navy', 'oldlace', 'olive',
        'olivedrab', 'orange', 'orangered', 'orchid', 'palegoldenrod', 'palegreen', 'paleturquoise', 'palevioletred', 'papayawhip',
        'peachpuff', 'peru', 'pink', 'plum', 'powderblue', 'purple', 'rebeccapurple', 'red', 'rosybrown', 'royalblue', 'saddlebrown',
        'salmon', 'sandybrown', 'seagreen', 'seashell', 'sienna', 'silver', 'skyblue', 'slateblue', 'slategray', 'slategrey',
        'snow', 'springgreen', 'steelblue', 'tan', 'teal', 'thistle', 'tomato', 'turquoise', 'violet', 'wheat', 'white',
        'whitesmoke', 'yellow', 'yellowgreen'
    ]

    # Sample random named CSS colors
    return random.sample(named_css_colors, min(num_colors, len(named_css_colors)))

def mask_to_polygon(mask: np.ndarray) -> List[List[int]]:
    # Find contours in the binary mask
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Find the contour with the largest area
    largest_contour = max(contours, key=cv2.contourArea)

    # Extract the vertices of the contour
    polygon = largest_contour.reshape(-1, 2).tolist()

    return polygon

def polygon_to_mask(polygon: List[Tuple[int, int]], image_shape: Tuple[int, int]) -> np.ndarray:
    """
    Convert a polygon to a segmentation mask.

    Args:
    - polygon (list): List of (x, y) coordinates representing the vertices of the polygon.
    - image_shape (tuple): Shape of the image (height, width) for the mask.

    Returns:
    - np.ndarray: Segmentation mask with the polygon filled.
    """
    # Create an empty mask
    mask = np.zeros(image_shape, dtype=np.uint8)

    # Convert polygon to an array of points
    pts = np.array(polygon, dtype=np.int32)

    # Fill the polygon with white color (255)
    cv2.fillPoly(mask, [pts], color=(255,))

    return mask

def load_image(image_str: str) -> Image.Image:
    if image_str.startswith("http"):
        image = Image.open(requests.get(image_str, stream=True).raw).convert("RGB")
    else:
        image = Image.open(image_str).convert("RGB")

    return image

def get_boxes(results: DetectionResult) -> List[List[List[float]]]:
    boxes = []
    for result in results:
        xyxy = result.box.xyxy
        boxes.append(xyxy)

    return [boxes]

def refine_masks(masks: torch.Tensor, polygon_refinement: bool = False) -> List[np.ndarray]:
    """
    Accepts masks with shape:
      - (N, H, W)              -> one mask per box
      - (N, 3, H, W)           -> multimask; we reduce across the 3 proposals
    Returns a list of uint8 HxW masks (0/255).
    """
    if isinstance(masks, np.ndarray):
        t = torch.from_numpy(masks)
    else:
        t = masks

    t = t.detach().cpu().float()
    # If multimask (N,3,H,W), average proposals; else leave as (N,H,W)
    if t.ndim == 4:            # (N, 3, H, W)
        t = t.mean(dim=1)      # -> (N, H, W)
    elif t.ndim != 3:          # expect (N, H, W) now
        raise ValueError(f"Unexpected mask shape: {tuple(t.shape)}")

    t = (t > 0).to(torch.uint8) * 255   # binarize to 0/255
    masks_np = t.numpy()                # (N, H, W)

    out: List[np.ndarray] = []
    if polygon_refinement:
        for m in masks_np:
            if m.max() == 0:
                out.append(m)  # nothing to refine
                continue
            poly = mask_to_polygon(m)
            out.append(polygon_to_mask(poly, m.shape))
    else:
        out = [m for m in masks_np]

    return out

def detect(
    image: Image.Image,
    labels: str,
    threshold: float = 0.3,
    text_threshold: float = 0.2,
    detector_id: Optional[str] = None,
    device: Optional[str] = "cuda" if torch.cuda.is_available() else "cpu"
) -> List[Dict[str, Any]]:
    """
    Use Grounding DINO to detect a set of labels in an image in a zero-shot fashion.
    """
    detector_id = detector_id if detector_id is not None else "IDEA-Research/grounding-dino-tiny"
    processor = AutoProcessor.from_pretrained(detector_id)
    grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(detector_id).to(device)

    inputs = processor(images=image, text=labels, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = grounding_model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=threshold,
        text_threshold=text_threshold,
        target_sizes=[image.size[::-1]]
    )

    detections: List[DetectionResult] = DetectionResult.from_hf_postprocess(results[0])
    return detections

def segment(
    image: Image.Image,
    detection_results: List[DetectionResult],
    polygon_refinement: bool = False,
    segmenter_id: Optional[str] = None,
    device = "cuda" if torch.cuda.is_available() else "cpu"
) -> List[DetectionResult]:
    """
    Generate masks given an image + a set of bounding boxes.
    Supports SAM2 (e.g., 'facebook/sam2.1-hiera-large').
    """
    if len(detection_results) == 0:
        return detection_results

    segmenter_id = segmenter_id or "facebook/sam2.1-hiera-large"

    processor = Sam2Processor.from_pretrained(segmenter_id)
    model = Sam2Model.from_pretrained(segmenter_id).to(device).eval()

    # Build [[[xmin, ymin, xmax, ymax], ...]] for a single image
    boxes = [[
        [float(d.box.xmin), float(d.box.ymin), float(d.box.xmax), float(d.box.ymax)]
        for d in detection_results
    ]]

    inputs = processor(images=image, input_boxes=boxes, return_tensors="pt").to(device)

    with torch.no_grad():
        # one mask per box for 1:1 alignment
        outputs = model(**inputs, multimask_output=False)
        pred = outputs.pred_masks

    # Resize to original image size
    masks = processor.post_process_masks(
        masks=pred,
        original_sizes=inputs["original_sizes"],
        reshaped_input_sizes=inputs["reshaped_input_sizes"],
    )[0]  # batch 0

    masks = refine_masks(masks, polygon_refinement)

    for det, m in zip(detection_results, masks):
        det.mask = m

    return detection_results

def grounded_segmentation(
    image: Union[Image.Image, str],
    labels: List[str],
    threshold: float = 0.3,
    text_threshold: float = 0.2,
    polygon_refinement: bool = True,
    detector_id: Optional[str] = None,
    segmenter_id: Optional[str] = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
) -> Tuple[np.ndarray, List[DetectionResult]]:
    if isinstance(image, str):
        image = load_image(image)

    detections = detect(image, labels, threshold, text_threshold, detector_id, device)
    detections = segment(image, detections, polygon_refinement, segmenter_id, device)

    return np.array(image), detections

if __name__ == "__main__":
    import time
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    image_url = "test3.jpg"
    labels = "green pole."
    bbox_threshold = 0.3
    text_threshold = 0.2

    detector_id = "IDEA-Research/grounding-dino-tiny"
    segmenter_id = "facebook/sam2.1-hiera-large"
    # segmenter_id = "facebook/sam2.1-hiera-tiny"

    start = time.time()
    image_array, detections = grounded_segmentation(
        image=image_url,
        labels=labels,
        threshold=bbox_threshold,
        text_threshold=text_threshold,
        polygon_refinement=True,
        detector_id=detector_id,
        segmenter_id=segmenter_id,
        device=device
    )

    print(f"Total time: {time.time() - start:.2f} seconds")
    plot_detections(image_array, detections, "output.png")