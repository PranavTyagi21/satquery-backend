import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image


class LandCoverClassifier:
    def __init__(self, model_name="openai/clip-vit-base-patch32", device=None):
        # Automatically pick GPU if available, else use CPU
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print("LandCoverClassifier is using device:", self.device)

        # Load the pretrained CLIP model and its processor
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()  # inference mode, not training mode

        # Candidate land-cover categories we want CLIP to check for
        self.labels = [
            "a satellite image showing dense vegetation or forest",
            "a satellite image showing a river, lake, or water body",
            "a satellite image showing an urban area with buildings and roads",
            "a satellite image showing agricultural farmland",
            "a satellite image showing barren or desert land",
            "a satellite image showing clouds",
            "a satellite image showing a mountainous or hilly terrain",
            "a satellite image showing a coastal area",
        ]

    def classify(self, image: Image.Image, top_k=5):
        # Step A: Convert image + text labels into tensors CLIP understands
        inputs = self.processor(
            text=self.labels,
            images=image,
            return_tensors="pt",
            padding=True,
        ).to(self.device)

        # Step B: Run the model (no training, just prediction)
        with torch.no_grad():
            outputs = self.model(**inputs)

        # Step C: Get raw similarity scores between image and each label
        logits = outputs.logits_per_image[0]

        # Step D: Convert scores into independent 0-1 confidence values
        # (sigmoid instead of softmax because multiple labels can be true together)
        probs = logits.softmax(dim=-1)

        # Step E: Build a clean dictionary: {label: score}
        result = {}
        for label, score in zip(self.labels, probs.tolist()):
            clean_label = label.replace("a satellite image showing ", "")
            result[clean_label] = round(score, 3)

        # Step F: Sort by highest confidence first, keep top_k
        sorted_result = dict(
            sorted(result.items(), key=lambda x: x[1], reverse=True)[:top_k]
        )
        return sorted_result


# This block only runs when you execute this file directly (not when imported elsewhere)
if __name__ == "__main__":
    classifier = LandCoverClassifier()

    # Change this filename to test different images
    image_path = "test_images/water_sample.jpg"
    image = Image.open(image_path).convert("RGB")

    result = classifier.classify(image)

    print("\n--- CLASSIFICATION RESULT ---")
    for label, score in result.items():
        print(f"{label}: {score :.1%}")