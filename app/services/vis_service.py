def run_visual_analysis(image, task, question=None):
    """
    Interface for the VIS/CV analysis module.

    This is currently a placeholder. The actual computer vision
    model can be connected here later.
    """

    return {
        "task": task,
        "status": "not_connected",
        "result": None,
        "confidence": None,
        "evidence": [],
        "metadata": {
            "question": question,
        },
    }