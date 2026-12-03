
import keras
import numpy as np

from kyolo.models import yolov10n
from kyolo.preprocessing import YOLOPreprocessor
from kyolo.postprocessing import YOLOPostprocessor

from dataset import load_dataset
from metrics import match_predictions_detailed, evaluate_map
from visualize_evaluations import visualize_evaluation


NUM_CLASSES = 80
IMAGE_SIZE = 640


def build_model():
    model = yolov10n(nc=NUM_CLASSES)

    dummy_input = np.zeros(
        (1, IMAGE_SIZE, IMAGE_SIZE, 3),
        dtype="float32",
    )
    model(dummy_input, training=False)

    model.load_weights("weights/yolov10n.weights.h5")

    return model


def convert_predictions_to_original(
    detections,
    ratio,
    pad,
    original_width,
    original_height,
):
    predictions = detections.copy()

    ratio_x, ratio_y = ratio
    pad_x, pad_y = pad

    predictions[:, [0, 2]] = (
        predictions[:, [0, 2]] - pad_x
    ) / ratio_x

    predictions[:, [1, 3]] = (
        predictions[:, [1, 3]] - pad_y
    ) / ratio_y

    predictions[:, [0, 2]] /= original_width
    predictions[:, [1, 3]] /= original_height

    predictions[:, [0, 2]] = np.clip(
        predictions[:, [0, 2]], 0, 1
    )

    predictions[:, [1, 3]] = np.clip(
        predictions[:, [1, 3]], 0, 1
    )

    return predictions


def main():
    dataset = load_dataset()
    model = build_model()

    preprocessor = YOLOPreprocessor(
        image_size=IMAGE_SIZE,
        normalize=True,
        letterbox=True,
    )

    postprocessor = YOLOPostprocessor(
        nc=NUM_CLASSES,
        reg_max=model.reg_max,
        strides=model.strides,
        conf_threshold=0.25,
        iou_threshold=0.45,
        max_detections=300,
    )

    total_tp = 0
    total_fp = 0
    total_fn = 0

    all_predictions = []
    all_ground_truth = []

    for sample in dataset:
        image_path = sample["image_path"]
        ground_truth = sample["annotations"]

        # Preprocess image
        batch = preprocessor.from_files(str(image_path))

        # Run model
        raw_features = model(
            batch["images"],
            training=False,
        )

        # Postprocess predictions
        detections = postprocessor(raw_features)
        detections = keras.ops.convert_to_numpy(detections)[0]

        # Remove padded empty detections
        detections = detections[detections[:, 4] > 0]

        # Get original image dimensions
        original_image = keras.utils.load_img(str(image_path))
        original_width, original_height = original_image.size

        # Get letterbox metadata
        ratio = keras.ops.convert_to_numpy(batch["ratio"])[0]
        pad = keras.ops.convert_to_numpy(batch["pad"])[0]

        # Convert predictions to original image coordinates
        predictions = convert_predictions_to_original(
            detections,
            ratio,
            pad,
            original_width,
            original_height,
        )

        # Store predictions and ground truth for mAP
        all_predictions.append(predictions)
        all_ground_truth.append(ground_truth)

        # Match predictions with ground truth
        matching = match_predictions_detailed(
            predictions,
            ground_truth,
            iou_threshold=0.5,
        )

        tp = matching["tp"]
        fp = matching["fp"]
        fn = matching["fn"]

        # Generate evaluation visualization
        output_path = visualize_evaluation(
            image_path,
            ground_truth,
            predictions,
            matching,
        )

        print("Visualization saved:", output_path)

        # Update global metrics
        total_tp += tp
        total_fp += fp
        total_fn += fn

        print(f"\nImage: {image_path.name}")
        print(f"Predictions: {len(predictions)}")
        print(f"Ground truth: {len(ground_truth)}")
        print(f"TP: {tp} | FP: {fp} | FN: {fn}")

    # Calculate Precision and Recall
    precision = (
        total_tp / (total_tp + total_fp)
        if total_tp + total_fp > 0 else 0
    )

    recall = (
        total_tp / (total_tp + total_fn)
        if total_tp + total_fn > 0 else 0
    )

    print("\n========== EVALUATION RESULTS ==========")
    print(f"Total TP: {total_tp}")
    print(f"Total FP: {total_fp}")
    print(f"Total FN: {total_fn}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")

    # Calculate mAP
    map_results = evaluate_map(
        all_predictions,
        all_ground_truth,
    )

    print("\n========== mAP RESULTS ==========")
    print(f"mAP@50:    {map_results['map50']:.4f}")
    print(f"mAP@50:95: {map_results['map50_95']:.4f}")

    print("\nPer-class AP:")

    for class_id, aps in map_results["per_class_ap"].items():
        print(
            f"Class {class_id}: "
            f"AP50={aps[0]:.4f} | "
            f"AP50:95={np.mean(aps):.4f}"
        )


if __name__ == "__main__":
    main()
