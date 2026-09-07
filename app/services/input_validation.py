from PIL import Image, UnidentifiedImageError


class ValidationError(Exception):
    """Custom error type for invalid inputs, so we can catch it specifically."""
    pass


def validate_image(image_input) -> Image.Image:
    """
    Accepts either a file path (string) or an already-loaded PIL Image.
    Returns a clean, validated PIL Image in RGB format.
    Raises ValidationError with a clear message if anything is wrong.
    """
    # Case 1: input is a file path
    if isinstance(image_input, str):
        try:
            image = Image.open(image_input)
        except FileNotFoundError:
            raise ValidationError(f"Image file not found: {image_input}")
        except UnidentifiedImageError:
            raise ValidationError(f"File is not a valid image: {image_input}")
    # Case 2: input is already a PIL Image object
    elif isinstance(image_input, Image.Image):
        image = image_input
    else:
        raise ValidationError(
            f"Unsupported image input type: {type(image_input)}. "
            "Expected a file path (str) or PIL.Image.Image."
        )

    # Convert to RGB (handles grayscale, RGBA, CMYK images uniformly)
    try:
        image = image.convert("RGB")
    except Exception as e:
        raise ValidationError(f"Could not convert image to RGB: {e}")

    # Check image dimensions are reasonable
    width, height = image.size
    if width < 32 or height < 32:
        raise ValidationError(
            f"Image is too small ({width}x{height}). Minimum size is 32x32 pixels."
        )
    if width > 6000 or height > 6000:
        raise ValidationError(
            f"Image is too large ({width}x{height}). Maximum size is 6000x6000 pixels. "
            "Please resize before uploading."
        )

    return image


def validate_question(question) -> str:
    """
    Ensures the question is a non-empty, reasonably sized string.
    Returns a cleaned-up version (stripped of extra whitespace).
    """
    if not isinstance(question, str):
        raise ValidationError(f"Question must be text (str), got {type(question)}.")

    cleaned = question.strip()

    if len(cleaned) == 0:
        raise ValidationError("Question cannot be empty.")

    if len(cleaned) > 500:
        raise ValidationError(
            "Question is too long (max 500 characters). Please ask something more concise."
        )

    return cleaned