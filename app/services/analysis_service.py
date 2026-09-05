from PIL import Image

from app.services.ai_service import run_ai_analysis
from app.services.gis_service import run_gis_analysis
from app.services.vis_service import run_visual_analysis
from app.services.task_router import detect_task


def analyze_image(image, question):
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
    else:
        task = task_info

    ai_result = run_ai_analysis(
        question,
        context={"task": task},
    )

    image.file.seek(0)

    vis_result = run_visual_analysis(
        image=image,
        task=task,
        question=question,
    )

    image.file.seek(0)

    gis_result = run_gis_analysis(
        image=image,
        task=task,
    )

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

    return {
        "answer": "Analysis pipeline received the image successfully.",
        "analysis": analysis,
    }