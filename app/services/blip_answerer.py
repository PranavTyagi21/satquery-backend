import os
from PIL import Image
import torch
from transformers import (
    BitsAndBytesConfig,
    Blip2ForConditionalGeneration,
    Blip2Processor,
)


class BlipAnswerer:

    def __init__(self, model_name="Salesforce/blip2-opt-2.7b"):
        print("Loading processor...")
        self.processor = Blip2Processor.from_pretrained(model_name)

        print("Loading model in 4-bit NF4 precision...")
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )

        self.model = Blip2ForConditionalGeneration.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map="auto",
        )
        self.model.eval()

    def describe(self, image: Image.Image, max_new_tokens=40):
        device = self.model.device
        inputs = self.processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, num_beams=4
            )
        return self.processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0].strip()

    def answer_question(
        self, image: Image.Image, question: str, max_new_tokens=40
    ):
        device = self.model.device
        prompt = f"This is a satellite image. Question: {question} Answer:"
        inputs = self.processor(
            images=image, text=prompt, return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, num_beams=4
            )

        raw_text = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True
        )[0].strip()

        # Isolate the response from the echoed prompt
        if "Answer:" in raw_text:
            return raw_text.split("Answer:", 1)[1].strip()
        return raw_text


if __name__ == "__main__":
    image_path = "test_images/forest_sample.jpg"

    answerer = BlipAnswerer()

    image = Image.open(image_path).convert("RGB")

    print("\n--- CAPTION ---")
    print(answerer.describe(image))

    print("\n--- Q&A ---")
    questions = [
        "Describe the major land cover in this image.",
        "Is there vegetation visible?",
        "Is there a water body?",
        "Is the area urban or rural?",
    ]
    for q in questions:
        ans = answerer.answer_question(image, q)
        print(f"Q: {q}\nA: {ans}\n")