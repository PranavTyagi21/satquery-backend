import os
import tempfile

from PIL import Image

from app.services.ai_service import run_ai_analysis
from app.services.gis_service import run_gis_analysis
from app.services.vis_service import (
     run_visual_analysis,
     run_change_detection,
)
from app.services.task_router import detect_task


def analyze_image(
    image,
    question,
    red_band=None,
    nir_band=None,
    after_image=None,
):
    """Coordinate AI, VIS, and GIS analysis for an uploaded image."""

    image_data = image.file
    image_data.seek(0)

    with Image.open(image_data) as satellite_image:
        width, height = satellite_image.size
        image_format = satellite_image.format
        image_mode = satellite_image.mode

    task_info = detect_task(question)

    if isinstance(task_info, dict):
        task = task_info.get("task")
        services = task_info.get("services", [])
    else:
        task = task_info
        services = []

    if "ai" in services:
        ai_result = run_ai_analysis(
            image=image,
            question=question,
            context = {"task": task}
        )
    else:
        ai_result = {
            "status" :"not_requested",
            "result" : None,
            "confidence" : None,
            "evidence" : [],
            "metadata" : {
                "task": task,
                "message": "AI service was not requested for this task.",
            },
        }

    if "vis" in services:
        if task == "change_detection":
            if after_image is None:
                vis_result = {
                    "status": "error",
                    "result": None,
                    "confidence": None,
                    "evidence": [],
                    "metadata": {
                        "task": task,
                        "message": "A second image is required for change detection.",
                    },
                }
            else:
                image.file.seek(0)
                after_image.file.seek(0)

                vis_result = run_change_detection(
                    before_image=image,
                    after_image=after_image,
                    question=question,
                )
        else:
            image.file.seek(0)

            vis_result = run_visual_analysis(
                image=image,
                task=task,
                question=question,
            )
    else:
        vis_result = {
            "status": "not_requested",
            "result": None,
            "confidence": None,
            "evidence": [],
            "metadata": {
                "task": task,
                "message": "VIS service was not requested for this task.",
            },
        }
    image.file.seek(0)

    gis_parameters = {}

    if "gis" in services:
        if task == "ndvi":
            red_band = red_band or 4
            nir_band = nir_band or 8

            with tempfile.NamedTemporaryFile(
                suffix=".tif",
                delete=False,
            ) as temp_image:
                image.file.seek(0)
                temp_image.write(image.file.read())
                image_path = temp_image.name

            gis_parameters = {
                "red_path": image_path,
                "nir_path": image_path,
                "red_band": red_band,
                "nir_band": nir_band,
            }

            try:
                gis_result = run_gis_analysis(
                    image=image_path,
                    task=task,
                    parameters=gis_parameters,
                )
            finally:
                if os.path.exists(image_path):
                    os.remove(image_path)

        else:
            image.file.seek(0)

            gis_result = run_gis_analysis(
                image=image,
                task=task,
                parameters=gis_parameters,
            )

    else:
        gis_result = {
            "status": "not_requested",
            "result": None,
            "confidence": None,
            "evidence": [],
            "metadata": {
                "task": task,
                "message": "GIS service was not requested for this task.",
            },
        }

    analysis = {
        "task": task,
        "land_cover": {},
        "vegetation": {},
        "gis": {
            "image_width": width,
            "image_height": height,
            "image_format": image_format,
            "image_mode": image_mode,
        },
        "ai": ai_result,
        "vis": vis_result,
        "geospatial": gis_result,
    }

    if task == "ndvi" and gis_result.get("status") == "success":
        answer = "NDVI analysis completed successfully."
    else:
        answer = "Analysis pipeline received the image successfully."

    return {
        "answer": answer,
        "analysis": analysis,
    }