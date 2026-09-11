from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from app.schemas.response import AnalysisResponse
from app.services.analysis_service import analyze_image
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/analyze", response_model=AnalysisResponse)
def analyze(
    image: UploadFile = File(...),
    question: str = Form(...),
    red_band: int | None = Form(default=None),
    nir_band: int | None = Form(default=None),
    image_after: UploadFile | None = File(default=None),
):
    allowed_types = {
        "image/jpeg",
        "image/png",
        "image/tiff",
        "image/geotiff",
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

    if image_after is not None:
        if image_after.content_type not in allowed_types:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "INVALID_AFTER_IMAGE_TYPE",
                    "message": "The second image must be JPG, PNG, or TIFF.",
                },
            )

        image_after.file.seek(0, 2)
        after_file_size = image_after.file.tell()
        image_after.file.seek(0)

        if after_file_size > max_size:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "AFTER_IMAGE_TOO_LARGE",
                    "message": "The second image size must not exceed 10 MB.",
                },
            )

    if red_band is not None and red_band < 1:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "INVALID_RED_BAND",
                "message": "Red band number must be greater than or equal to 1.",
            },
        )

    if nir_band is not None and nir_band < 1:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "INVALID_NIR_BAND",
                "message": "NIR band number must be greater than or equal to 1.",
            },
        )

    result = analyze_image(
        image,
        question,
        red_band=red_band,
        nir_band=nir_band,
        after_image=image_after,
    )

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