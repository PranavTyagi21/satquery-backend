import json
from PIL import Image

from app.services.input_validation import validate_image, validate_question, ValidationError
from app.services.clip_classifier import LandCoverClassifier
from app.services.blip_answerer import BlipAnswerer


# ---------------------------------------------------------
# STEP A: Mapping between CLIP's raw label text and short
# category names exposed in the final JSON output.
# ---------------------------------------------------------
CATEGORY_MAP = {
    "vegetation": "dense vegetation or forest",
    "water": "a river, lake, or water body",
    "urban": "an urban area with buildings and roads",
    "agriculture": "agricultural farmland",
    "barren": "barren or desert land",
    "clouds": "clouds",
    "mountain": "a mountainous or hilly terrain",
    "coastal": "a coastal area",
}


def simplify_categories(raw_categories: dict) -> dict:
    """
    Converts CLIP's long descriptive labels into short clean keys.
    """
    simplified = {}
    for short_name, long_label in CATEGORY_MAP.items():
        if long_label in raw_categories:
            simplified[short_name] = raw_categories[long_label]
    return simplified


# ---------------------------------------------------------
# STEP B: Question Router
# ---------------------------------------------------------
def detect_question_type(question: str) -> str:
    q = question.lower()

    if any(word in q for word in ["describe", "what does", "overview", "summary"]):
        return "describe"

    if any(word in q for word in ["vegetation", "plant", "forest", "green", "tree"]):
        return "vegetation"

    if any(word in q for word in ["water", "river", "lake", "sea", "ocean"]):
        return "water"

    if any(word in q for word in ["urban", "rural", "city", "village"]):
        return "urban_rural"

    if any(word in q for word in ["agricultur", "farm", "crop", "field"]):
        return "agriculture"

    if any(word in q for word in ["barren", "desert"]):
        return "barren"

    if any(word in q for word in ["object", "land cover", "land-cover", "visible", "types"]):
        return "landcover_list"

    return "general"


# ---------------------------------------------------------
# STEP C: Confidence level helper
# ---------------------------------------------------------
def confidence_level(score: float) -> str:
    if score >= 0.7:
        return "high"
    elif score >= 0.4:
        return "medium"
    elif score > 0.0:
        return "low"
    else:
        return "none"


# ---------------------------------------------------------
# STEP D: Sentence builders for each question type
# ---------------------------------------------------------
def build_describe_sentence(caption: str, categories: dict) -> str:
    top_cats = {k: v for k, v in categories.items() if v >= 0.4}
    if not top_cats:
        return f"The image shows {caption}."

    sorted_cats = sorted(top_cats.items(), key=lambda x: x[1], reverse=True)
    cat_text = ", ".join([f"{name} ({score:.1%})" for name, score in sorted_cats])
    return f"The image shows {caption}. Detected land-cover types include: {cat_text}."


def build_presence_sentence(category_name: str, score: float, raw_blip_answer: str) -> str:
    blip_says_yes = "yes" in raw_blip_answer.lower()
    present = score >= 0.5 or blip_says_yes

    if present:
        return f"Yes, {category_name} appears to be present in the image (confidence: {score:.1%})."
    else:
        return f"No significant {category_name} was detected in the image (confidence: {score:.1%})."


def build_urban_rural_sentence(categories: dict) -> str:
    urban_score = categories.get("urban", 0.0)
    veg_score = categories.get("vegetation", 0.0)
    agri_score = categories.get("agriculture", 0.0)
    rural_score = max(veg_score, agri_score)

    score_gap = abs(urban_score - rural_score)

    if score_gap < 0.1:
        return (
            f"The area appears to be a mix of urban and rural characteristics "
            f"(urban: {urban_score:.2f}, rural/vegetation: {rural_score:.2f})."
        )

    if urban_score > rural_score:
        return (
            f"The area appears to be urban, with built-up regions clearly visible "
            f"(confidence: {urban_score:.2f})."
        )
    else:
        return (
            f"The area appears to be rural, dominated by vegetation or agricultural land "
            f"(confidence: {rural_score:.2f})."
        )


def build_landcover_list_sentence(categories: dict) -> str:
    top_cats = {k: v for k, v in categories.items() if v >= 0.3}
    if not top_cats:
        return "No dominant land-cover types could be confidently identified in this image."

    sorted_cats = sorted(top_cats.items(), key=lambda x: x[1], reverse=True)
    cat_text = ", ".join([f"{name} ({score:.1%})" for name, score in sorted_cats])
    return f"The following land-cover types were detected: {cat_text}."


def build_general_sentence(raw_blip_answer: str, categories: dict) -> str:
    top_label, top_score = max(categories.items(), key=lambda x: x[1])
    answer = raw_blip_answer.strip().capitalize()
    if not answer.endswith("."):
        answer += "."
    return f"{answer} (Dominant detected feature: {top_label}, confidence {top_score:.1%})"


# ---------------------------------------------------------
# STEP E: Main unified class
# ---------------------------------------------------------
class SatQueryVLM:
    def __init__(self):
        print("Loading CLIP classifier...")
        self.classifier = LandCoverClassifier()
        print("Loading BLIP answerer...")
        self.answerer = BlipAnswerer()
        print("SatQueryVLM ready.\n")

    def ask(self, image, question: str) -> dict:
        # -----------------------------------------------------
        # STEP 0: Validate inputs BEFORE doing any expensive AI work
        # -----------------------------------------------------
        try:
            image = validate_image(image)
            question = validate_question(question)
        except ValidationError as e:
            return {
                "answer": None,
                "categories": {},
                "confidence": {"score": 0.0, "level": "none"},
                "error": str(e),
            }

        # -----------------------------------------------------
        # STEP 1-4: AI pipeline wrapped in error handling
        # -----------------------------------------------------
        try:
            raw_categories = self.classifier.classify(image, top_k=8)
            categories = simplify_categories(raw_categories)

            qtype = detect_question_type(question)

            if qtype == "describe":
                caption = self.answerer.describe(image)
                answer_text = build_describe_sentence(caption, categories)
                conf_score = max(categories.values()) if categories else 0.0

            elif qtype in ["vegetation", "water", "agriculture", "barren"]:
                raw_answer = self.answerer.answer_question(image, question)
                score = categories.get(qtype, 0.0)
                answer_text = build_presence_sentence(qtype, score, raw_answer)
                conf_score = score

            elif qtype == "urban_rural":
                answer_text = build_urban_rural_sentence(categories)
                conf_score = max(
                    categories.get("urban", 0),
                    categories.get("vegetation", 0),
                    categories.get("agriculture", 0),
                )

            elif qtype == "landcover_list":
                answer_text = build_landcover_list_sentence(categories)
                conf_score = max(categories.values()) if categories else 0.0

            else:
                raw_answer = self.answerer.answer_question(image, question)
                answer_text = build_general_sentence(raw_answer, categories)
                conf_score = max(categories.values()) if categories else 0.0

            return {
                "answer": answer_text,
                "categories": {k: round(v, 3) for k, v in categories.items()},
                "confidence": {
                    "score": round(conf_score, 3),
                    "level": confidence_level(conf_score),
                },
                "error": None,
            }

        except Exception as e:
            print(f"[SatQueryVLM ERROR] Unexpected failure: {e}")
            return {
                "answer": "Sorry, something went wrong while analyzing this image. Please try again.",
                "categories": {},
                "confidence": {"score": 0.0, "level": "none"},
                "error": str(e),
            }


# ---------------------------------------------------------
# STEP F: Execution and saving output
# ---------------------------------------------------------
if __name__ == "__main__":
    satquery = SatQueryVLM()

    test_image_path = "test_images/forest_sample.jpg"
    image = Image.open(test_image_path).convert("RGB")

    test_questions = [
        "Describe this image.",
        "Is there vegetation?",
        "Is there a water body?",
        "What objects or land-cover types are visible?",
        "Is the area urban or rural?",
    ]

    all_results = {}

    for question in test_questions:
        result = satquery.ask(image, question)
        all_results[question] = result

        print(f"QUESTION: {question}")
        print(json.dumps(result, indent=2))
        print("-" * 60)

    with open("day3_sample_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("Saved results to day3_sample_results.json")