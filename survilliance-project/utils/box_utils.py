
import numpy as np

def hard_nms(box_scores, iou_threshold, top_k=-1, candidate_size=200):
    """
    Perform Hard Non-Maximum Suppression (NMS)
    
    Args:
        box_scores (np.ndarray): Box coordinates and scores, shape (N, 5) where 5 is [x1, y1, x2, y2, score]
        iou_threshold (float): IoU threshold for suppression
        top_k (int): Keep top_k results. If -1, keep all.
        candidate_size (int): Only consider top N candidates for NMS to speed up
        
    Returns:
        picked (np.ndarray): Indices of kept boxes
    """
    scores = box_scores[:, -1]
    boxes = box_scores[:, :-1]
    picked = []
    indexes = np.argsort(scores)
    if top_k > 0:
        indexes = indexes[-top_k:]
    if candidate_size > 0:
        indexes = indexes[-candidate_size:]
        
    while len(indexes) > 0:
        current = indexes[-1]
        picked.append(current)
        if 0 < top_k == len(picked) or len(indexes) == 1:
            break
        current_box = boxes[current, :]
        indexes = indexes[:-1]
        rest_boxes = boxes[indexes, :]
        iou = iou_of(rest_boxes, np.expand_dims(current_box, axis=0))
        indexes = indexes[iou <= iou_threshold]

    return box_scores[picked, :]

def iou_of(boxes0, boxes1, eps=1e-5):
    """
    Return intersection-over-union (Jaccard index) of boxes.
    
    Args:
        boxes0 (np.ndarray): ground truth boxes, shape (N, 4)
        boxes1 (np.ndarray): predicted boxes, shape (M, 4)
        eps (float): epsilon to avoid divide by zero
        
    Returns:
        iou (np.ndarray): IoU, shape (N, M)
    """
    overlap_left_top = np.maximum(boxes0[..., :2], boxes1[..., :2])
    overlap_right_bottom = np.minimum(boxes0[..., 2:], boxes1[..., 2:])

    overlap_area = area_of(overlap_left_top, overlap_right_bottom)
    area0 = area_of(boxes0[..., :2], boxes0[..., 2:])
    area1 = area_of(boxes1[..., :2], boxes1[..., 2:])
    
    return overlap_area / (area0 + area1 - overlap_area + eps)

def area_of(left_top, right_bottom):
    """
    Compute the areas of rectangles given two corners.
    
    Args:
        left_top (np.ndarray): left top corner, shape (N, 2)
        right_bottom (np.ndarray): right bottom corner, shape (N, 2)
        
    Returns:
        area (np.ndarray): area, shape (N,)
    """
    hw = np.clip(right_bottom - left_top, 0.0, None)
    return hw[..., 0] * hw[..., 1]
