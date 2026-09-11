import os

from app.services.satquery_vlm import SatQueryVLM


_vlm = None


def _get_vlm():
    """
    Create the AI model only when AI execution is explicitly enabled.
    """
    global _vlm

    if _vlm is None:
        _vlm = SatQueryVLM()

    return _vlm


def run_ai_analysis(image, question, context=None):
    """
    Run AI-based satellite image analysis.

    AI model execution is disabled by default so lightweight backend
    tests and development machines do not load CLIP/BLIP.

    Set SATQUERY_AI_ENABLED=true on the GPU machine to enable it.
    """
    context = context or {}
    task = context.get("task")

    ai_enabled = os.getenv("SATQUERY_AI_ENABLED", "false").lower() == "true"

    if not ai_enabled:
        return {
            "status": "not_connected",
            "result": None,
            "confidence": None,
            "evidence": [],
            "metadata": {
                "task": task,
                "question": question,
                "message": "AI model execution is disabled.",
            },
        }

    try:
        vlm = _get_vlm()

        result = vlm.ask(
            image=image,
            question=question,
        )

        if result.get("error"):
            return {
                "status": "error",
                "result": None,
                "confidence": None,
                "evidence": [],
                "metadata": {
                    "task": task,
                    "question": question,
                    "message": result["error"],
                },
            }

        return {
            "status": "success",
            "result": result.get("answer"),
            "confidence": result.get("confidence"),
            "evidence": [
                "AI analysis performed using CLIP and BLIP."
            ],
            "metadata": {
                "task": task,
                "question": question,
                "categories": result.get("categories", {}),
            },
        }

    except Exception as e:
        return {
            "status": "error",
            "result": None,
            "confidence": None,
            "evidence": [],
            "metadata": {
                "task": task,
                "question": question,
                "message": str(e),
            },
        }