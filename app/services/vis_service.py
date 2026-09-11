import io
from typing import Any

import numpy as np
from PIL import Image


def _load_image(image) -> Image.Image:
    """
    Convert the incoming UploadFile/file-like object into a PIL image.
    """
    if hasattr(image, "file"):
        image.file.seek(0)
        image = image.file

    if hasattr(image, "seek"):
        image.seek(0)

    return Image.open(image).convert("RGB")

def _prepare_comparison_images(before_image, after_image):
    """
    Load two images and resize the second image to the first image's dimensions.
    """
    before = _load_image(before_image)
    after = _load_image(after_image)

    if after.size != before.size:
        after = after.resize(before.size)

    return before, after


def _calculate_change_mask(
    before: Image.Image,
    after: Image.Image,
    threshold: float = 25.0,
):
    """
    Calculate a simple pixel-difference mask between two RGB images.

    Pixels whose mean RGB difference is greater than the threshold
    are considered changed.
    """
    before_array = np.asarray(before).astype(np.float32)
    after_array = np.asarray(after).astype(np.float32)

    difference = np.abs(before_array - after_array).mean(axis=2)
    change_mask = difference > threshold

    return change_mask, difference


def _change_detection_evidence(
    changed_percentage: float,
    threshold: float,
) -> list[str]:
    """
    Produce human-readable evidence for detected visual change.
    """
    if changed_percentage == 0:
        return [
            "No significant pixel-level visual change was detected."
        ]

    return [
        f"Approximately {changed_percentage:.2f}% of the image "
        f"shows pixel-level change.",
        f"Change detection used an RGB difference threshold "
        f"of {threshold:.1f}.",
    ]


def run_change_detection(
    before_image,
    after_image,
    question=None,
    threshold=25.0,
):
    """
    Lightweight two-image visual change detection for SatQuery.

    Uses direct RGB pixel differences and does not require
    a machine-learning model or GPU.
    """
    try:
        before, after = _prepare_comparison_images(
            before_image,
            after_image,
        )

        change_mask, difference = _calculate_change_mask(
            before,
            after,
            threshold=threshold,
        )

        total_pixels = change_mask.size
        changed_pixels = int(change_mask.sum())

        changed_percentage = (
            changed_pixels / total_pixels * 100
            if total_pixels
            else 0.0
        )

        evidence = _change_detection_evidence(
            changed_percentage,
            threshold,
        )

        return {
            "task": "change_detection",
            "status": "success",
            "result": {
                "change_detected": changed_pixels > 0,
                "changed_area_percentage": round(
                    changed_percentage,
                    2,
                ),
                "changed_pixels": changed_pixels,
                "total_pixels": total_pixels,
                "image_size": {
                    "width": before.width,
                    "height": before.height,
                },
                "mean_pixel_difference": round(
                    float(difference.mean()),
                    2,
                ),
            },
            "confidence": None,
            "evidence": evidence,
            "metadata": {
                "question": question,
                "method": "rgb_pixel_difference",
                "threshold": threshold,
                "version": "vis-v1-change-detection",
            },
        }

    except Exception as exc:
        return {
            "task": "change_detection",
            "status": "error",
            "result": None,
            "confidence": None,
            "evidence": [],
            "metadata": {
                "question": question,
                "method": "rgb_pixel_difference",
                "threshold": threshold,
                "version": "vis-v1-change-detection",
                "message": str(exc),
            },
        }


def _image_statistics(img: Image.Image) -> dict[str, Any]:
    """
    Return basic image properties.
    """
    width, height = img.size

    return {
        "width": width,
        "height": height,
        "aspect_ratio": round(width / height, 3) if height else None,
        "mode": img.mode,
    }


def _colour_composition(img: Image.Image) -> dict[str, float]:
    """
    Estimate broad visual colour composition.

    These are visual estimates, not scientifically derived
    land-cover classifications.
    """
    pixels = np.asarray(img).astype(np.float32)

    red = pixels[:, :, 0]
    green = pixels[:, :, 1]
    blue = pixels[:, :, 2]

    total = red.shape[0] * red.shape[1]

    green_mask = (
        (green > red * 1.08)
        & (green > blue * 1.05)
        & (green > 60)
    )

    blue_mask = (
        (blue > red * 1.15)
        & (blue > green * 1.05)
        & (blue > 70)
    )

    brown_mask = (
        (red > blue * 1.20)
        & (green > blue * 1.10)
        & (red > 70)
        & (green > 45)
    )

    grey_mask = (
        (np.abs(red - green) < 20)
        & (np.abs(green - blue) < 20)
        & (red > 60)
    )

    return {
        "green_percentage": round(float(green_mask.sum() / total * 100), 2),
        "blue_percentage": round(float(blue_mask.sum() / total * 100), 2),
        "brown_percentage": round(float(brown_mask.sum() / total * 100), 2),
        "grey_percentage": round(float(grey_mask.sum() / total * 100), 2),
    }


def _estimate_land_features(composition: dict[str, float]) -> dict[str, Any]:
    """
    Convert visual colour estimates into broad visual indicators.
    """
    green = composition["green_percentage"]
    blue = composition["blue_percentage"]
    brown = composition["brown_percentage"]
    grey = composition["grey_percentage"]

    return {
        "vegetation": {
            "estimated_coverage_percentage": green,
            "detected": green >= 5.0,
        },
        "water": {
            "estimated_coverage_percentage": blue,
            "detected": blue >= 3.0,
        },
        "barren_soil": {
            "estimated_coverage_percentage": brown,
            "detected": brown >= 5.0,
        },
        "built_up_visual": {
            "estimated_coverage_percentage": grey,
            "detected": grey >= 10.0,
        },
    }


def _visual_evidence(composition: dict[str, float]) -> list[str]:
    """
    Produce human-readable evidence from the visual analysis.
    """
    evidence = []

    if composition["green_percentage"] >= 5:
        evidence.append(
            f"Green regions cover approximately "
            f"{composition['green_percentage']:.1f}% of the image."
        )

    if composition["blue_percentage"] >= 3:
        evidence.append(
            f"Blue regions cover approximately "
            f"{composition['blue_percentage']:.1f}% of the image."
        )

    if composition["brown_percentage"] >= 5:
        evidence.append(
            f"Brown/earth-toned regions cover approximately "
            f"{composition['brown_percentage']:.1f}% of the image."
        )

    if composition["grey_percentage"] >= 10:
        evidence.append(
            f"Grey/low-saturation regions cover approximately "
            f"{composition['grey_percentage']:.1f}% of the image."
        )

    if not evidence:
        evidence.append(
            "No strong broad colour pattern was detected."
        )

    return evidence


def _calculate_confidence(composition: dict[str, float]) -> float:
    """
    Provide a simple confidence estimate based on the strength
    of the detected visual signals.

    This is NOT model confidence.
    """
    strongest_signal = max(composition.values(), default=0.0)

    confidence = min(strongest_signal / 50.0, 1.0)

    return round(confidence, 2)


def run_visual_analysis(image, task, question=None):
    """
    Lightweight computer-vision analysis layer for SatQuery.

    VIS v1 intentionally uses image processing rather than
    heavy machine-learning models so it can run locally.
    """
    try:
        img = _load_image(image)

        statistics = _image_statistics(img)
        composition = _colour_composition(img)
        features = _estimate_land_features(composition)
        evidence = _visual_evidence(composition)
        confidence = _calculate_confidence(composition)

        return {
            "task": task,
            "status": "success",
            "result": {
                "image_statistics": statistics,
                "colour_composition": composition,
                "land_features": features,
            },
            "confidence": confidence,
            "evidence": evidence,
            "metadata": {
                "question": question,
                "method": "lightweight_pixel_based_analysis",
                "version": "vis-v1",
            },
        }

    except Exception as exc:
        return {
            "task": task,
            "status": "error",
            "result": None,
            "confidence": None,
            "evidence": [],
            "metadata": {
                "question": question,
                "method": "lightweight_pixel_based_analysis",
                "version": "vis-v1",
                "message": str(exc),
            },
        }