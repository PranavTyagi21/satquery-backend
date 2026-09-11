def detect_task(question):
    """Detect the analysis task and required services."""

    question = question.lower().strip()

    if any(
        keyword in question
        for keyword in [
            "what changed",
            "change",
            "difference",
            "before and after",
        ]
    ):
        return {
            "task": "change_detection",
            "services": ["vis", "gis"],
        }

    if any(
        keyword in question
        for keyword in [
            "ndvi",
            "vegetation index",
            "vegetation health",
        ]
    ):
        return {
            "task": "ndvi",
            "services": ["gis"],
        }

    if any(
        keyword in question
        for keyword in [
            "describe",
            "caption",
            "what does this image show",
        ]
    ):
        return {
            "task": "captioning",
            "services": ["ai","vis"],
        }

    if any(
        keyword in question
        for keyword in [
            "is there",
            "are there",
            "does this image contain",
            "where is",
        ]
    ):
        return {
            "task": "vqa",
            "services": ["vis", "ai"],
        }

    return {
        "task": "general_analysis",
        "services": ["ai", "vis", "gis"],
    }