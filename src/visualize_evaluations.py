
from pathlib import Path
from PIL import Image, ImageDraw

from metrics import yolo_to_xyxy


def draw_box(draw, box, image_size, color, label):
    width, height = image_size

    x1, y1, x2, y2 = box

    coords = [
        x1 * width,
        y1 * height,
        x2 * width,
        y2 * height,
    ]

    draw.rectangle(coords, outline=color, width=3)
    draw.text((coords[0], max(0, coords[1] - 15)), label, fill=color)


def visualize_evaluation(
    image_path,
    ground_truth,
    predictions,
    matching,
    output_dir="runs/evaluation",
):
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    # Draw matched ground-truth boxes in green.
    for _, gt_idx in matching["matches"]:
        gt = ground_truth[gt_idx]
        box = yolo_to_xyxy(gt[1:])

        draw_box(
            draw, box, image.size,
            "lime", f"GT class {int(gt[0])}"
        )

    # Draw missed ground-truth boxes in orange.
    for gt_idx in matching["fn_indices"]:
        gt = ground_truth[gt_idx]
        box = yolo_to_xyxy(gt[1:])

        draw_box(
            draw, box, image.size,
            "orange", f"MISSED class {int(gt[0])}"
        )

    # Draw correctly matched predictions in blue.
    for pred_idx, _ in matching["matches"]:
        pred = predictions[pred_idx]

        draw_box(
            draw, pred[:4], image.size,
            "cyan", f"PRED {pred[4]:.2f}"
        )

    # Draw false-positive predictions in red.
    for pred_idx in matching["fp_indices"]:
        pred = predictions[pred_idx]

        draw_box(
            draw, pred[:4], image.size,
            "red", f"FP {pred[4]:.2f}"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{Path(image_path).stem}_evaluation.jpg"
    image.save(output_path)

    return output_path
