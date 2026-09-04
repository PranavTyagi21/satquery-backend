from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from app.schemas.response import AnalysisResponse
from app.services.analysis_service import analyze_image
app = FastAPI()


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/analyze", response_model=AnalysisResponse)
def analyze(
    image: UploadFile = File(...),
    question: str = Form(...),
):
    allowed_types = {
        "image/jpeg",
        "image/png",
        "image/tiff",
    }

    if image.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "INVALID_IMAGE_TYPE",
                "message": "Only JPG, PNG, and TIFF images are supported.",
            },
        )

    max_size = 10 * 1024 * 1024

    image.file.seek(0, 2)
    file_size = image.file.tell()
    image.file.seek(0)

    if file_size > max_size:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "IMAGE_TOO_LARGE",
                "message": "Image size must not exceed 10 MB.",
            },
        )

    result = analyze_image(image, question)




    return {
        "success": True,
        "answer": result["answer"],
        "analysis": result["analysis"],
        "metadata": {
            "filename": image.filename,
            "question": question,
            "file_size_bytes": file_size,
        },
    }
