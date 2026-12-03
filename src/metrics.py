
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


def calculate_average_precision(tp_flags, fp_flags, num_ground_truth):
    """
    Calculate Average Precision from ordered TP/FP predictions.
    """

    if num_ground_truth == 0:
        return None

    if len(tp_flags) == 0:
        return 0.0

    tp_cumulative = np.cumsum(tp_flags)
    fp_cumulative = np.cumsum(fp_flags)

    recalls = tp_cumulative / num_ground_truth

    precisions = tp_cumulative / (
        tp_cumulative + fp_cumulative
    )

    # Add boundary points.
    recalls = np.concatenate(([0.0], recalls, [1.0]))
    precisions = np.concatenate(([0.0], precisions, [0.0]))

    # Precision envelope.
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(
            precisions[i],
            precisions[i + 1],
        )

    # Integrate the precision-recall curve.
    indices = np.where(recalls[1:] != recalls[:-1])[0]

    ap = np.sum(
        (recalls[indices + 1] - recalls[indices])
        * precisions[indices + 1]
    )

    return float(ap)


def calculate_ap_for_class(
    predictions_by_image,
    ground_truth_by_image,
    class_id,
    iou_threshold,
):
    """
    Calculate AP for one class at one IoU threshold.

    Predictions format:
        [x1, y1, x2, y2, confidence, class_id]

    Ground truth format:
        [class_id, x_center, y_center, width, height]
    """

    all_predictions = []
    num_ground_truth = 0

    # Collect ground truth boxes and predictions.
    gt_boxes_by_image = {}

    for image_idx, ground_truth in enumerate(ground_truth_by_image):
        class_gt = ground_truth[
            ground_truth[:, 0] == class_id
        ]

        gt_boxes_by_image[image_idx] = [
            yolo_to_xyxy(annotation[1:])
            for annotation in class_gt
        ]

        num_ground_truth += len(class_gt)

        predictions = predictions_by_image[image_idx]

        class_predictions = predictions[
            predictions[:, 5] == class_id
        ]

        for prediction in class_predictions:
            all_predictions.append(
                (
                    float(prediction[4]),
                    image_idx,
                    prediction[:4],
                )
            )

    if num_ground_truth == 0:
        return None

    # Sort predictions globally by confidence.
    all_predictions.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    matched_gt = {
        image_idx: set()
        for image_idx in range(len(ground_truth_by_image))
    }

    tp_flags = []
    fp_flags = []

    for confidence, image_idx, pred_box in all_predictions:
        gt_boxes = gt_boxes_by_image[image_idx]

        best_iou = 0.0
        best_gt_idx = -1

        for gt_idx, gt_box in enumerate(gt_boxes):
            if gt_idx in matched_gt[image_idx]:
                continue

            iou = calculate_iou(pred_box, gt_box)

            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_iou >= iou_threshold:
            matched_gt[image_idx].add(best_gt_idx)
            tp_flags.append(1)
            fp_flags.append(0)
        else:
            tp_flags.append(0)
            fp_flags.append(1)

    return calculate_average_precision(
        np.array(tp_flags),
        np.array(fp_flags),
        num_ground_truth,
    )


def evaluate_map(predictions_by_image, ground_truth_by_image):
    """
    Calculate mAP@50 and mAP@50:95.

    Returns:
        map50
        map50_95
        per_class_ap
    """

    # Only evaluate classes that appear in ground truth.
    class_ids = sorted({
        int(annotation[0])
        for ground_truth in ground_truth_by_image
        for annotation in ground_truth
    })

    iou_thresholds = np.arange(
        0.50,
        0.96,
        0.05,
    )

    per_class_ap = {}

    all_ap50 = []
    all_ap = []

    for class_id in class_ids:
        class_aps = []

        for iou_threshold in iou_thresholds:
            ap = calculate_ap_for_class(
                predictions_by_image,
                ground_truth_by_image,
                class_id,
                iou_threshold,
            )

            if ap is not None:
                class_aps.append(ap)

        if class_aps:
            per_class_ap[class_id] = class_aps
            all_ap50.append(class_aps[0])
            all_ap.extend(class_aps)

    map50 = float(np.mean(all_ap50)) if all_ap50 else 0.0
    map50_95 = float(np.mean(all_ap)) if all_ap else 0.0

    return {
        "map50": map50,
        "map50_95": map50_95,
        "per_class_ap": per_class_ap,
        "iou_thresholds": iou_thresholds,
    }

   