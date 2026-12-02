
import numpy as np


def yolo_to_xyxy(box):
    """
    Convert normalized YOLO coordinates:
    [x_center, y_center, width, height]
    into:
    [x1, y1, x2, y2]
    """

    x_center, y_center, width, height = box

    x1 = x_center - width / 2
    y1 = y_center - height / 2
    x2 = x_center + width / 2
    y2 = y_center + height / 2

    return np.array([x1, y1, x2, y2])


def calculate_iou(box1, box2):
    """
    Calculate Intersection over Union between
    two boxes in [x1, y1, x2, y2] format.
    """

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection_width = max(0, x2 - x1)
    intersection_height = max(0, y2 - y1)

    intersection = intersection_width * intersection_height

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


if __name__ == "__main__":
    box1 = np.array([0.1, 0.1, 0.5, 0.5])
    box2 = np.array([0.3, 0.3, 0.7, 0.7])

    iou = calculate_iou(box1, box2)

    print(f"IoU: {iou:.4f}")

    yolo_box = np.array([0.5, 0.5, 0.4, 0.4])
    converted_box = yolo_to_xyxy(yolo_box)

    print(f"Converted box: {converted_box}")


def match_predictions(predictions, ground_truth, iou_threshold=0.5):
    """
    predictions: Nx6 array
        [x1, y1, x2, y2, confidence, class_id]

    ground_truth: Mx5 array
        [class_id, x_center, y_center, width, height]
    """

    gt_boxes = [
        yolo_to_xyxy(annotation[1:])
        for annotation in ground_truth
    ]

    gt_classes = ground_truth[:, 0]

    matched_gt = set()

    true_positives = 0
    false_positives = 0

    predictions = predictions[np.argsort(-predictions[:, 4])]

    for prediction in predictions:
        pred_box = prediction[:4]
        pred_class = prediction[5]

        best_iou = 0
        best_gt_idx = -1

        for idx, gt_box in enumerate(gt_boxes):
            if idx in matched_gt:
                continue

            if gt_classes[idx] != pred_class:
                continue

            iou = calculate_iou(pred_box, gt_box)

            if iou > best_iou:
                best_iou = iou
                best_gt_idx = idx

        if best_iou >= iou_threshold:
            true_positives += 1
            matched_gt.add(best_gt_idx)
        else:
            false_positives += 1

    false_negatives = len(ground_truth) - len(matched_gt)

    return true_positives, false_positives, false_negatives


if __name__ == "__main__":
    gt = np.array([
        [0, 0.5, 0.5, 0.4, 0.4],
        [1, 0.2, 0.2, 0.2, 0.2],
    ])

    predictions = np.array([
        [0.3, 0.3, 0.7, 0.7, 0.95, 0],
        [0.1, 0.1, 0.3, 0.3, 0.90, 1],
        [0.6, 0.6, 0.8, 0.8, 0.80, 2],
    ])

    tp, fp, fn = match_predictions(predictions, gt)

    print(f"TP: {tp}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")


def match_predictions_detailed(predictions, ground_truth, iou_threshold=0.5):
    """
    Returns matching information, including the indices
    of matched predictions, false positives and false negatives.
    """

    gt_boxes = [
        yolo_to_xyxy(annotation[1:])
        for annotation in ground_truth
    ]

    gt_classes = ground_truth[:, 0]

    matched_gt = set()
    matches = []
    false_positive_indices = []

    order = np.argsort(-predictions[:, 4])

    for pred_idx in order:
        prediction = predictions[pred_idx]

        pred_box = prediction[:4]
        pred_class = prediction[5]

        best_iou = 0
        best_gt_idx = -1

        for gt_idx, gt_box in enumerate(gt_boxes):
            if gt_idx in matched_gt:
                continue

            if gt_classes[gt_idx] != pred_class:
                continue

            iou = calculate_iou(pred_box, gt_box)

            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_iou >= iou_threshold:
            matched_gt.add(best_gt_idx)
            matches.append((pred_idx, best_gt_idx))
        else:
            false_positive_indices.append(pred_idx)

    false_negative_indices = [
        idx for idx in range(len(ground_truth))
        if idx not in matched_gt
    ]

    return {
        "tp": len(matches),
        "fp": len(false_positive_indices),
        "fn": len(false_negative_indices),
        "matches": matches,
        "fp_indices": false_positive_indices,
        "fn_indices": false_negative_indices,
    }
