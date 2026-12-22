from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from pii_mask.config import Settings
from pii_mask.pipeline import MaskingPipeline, load_pipeline
from pii_mask.schemas import MaskRequest, MaskResponse, PIICategory


_CATEGORY_DESCRIPTIONS = {
    PIICategory.PERSON: "Names of people.",
    PIICategory.EMAIL: "Email addresses.",
    PIICategory.PHONE: "Telephone numbers.",
    PIICategory.NATIONAL_ID: "Government-issued identifiers such as NIK, NPWP, and SSN.",
    PIICategory.CREDIT_CARD: "Payment card numbers.",
    PIICategory.ADDRESS: "Physical and mailing addresses.",
    PIICategory.IP_ADDRESS: "Internet Protocol addresses.",
}


def create_app(
    pipeline: MaskingPipeline | None = None, settings: Settings | None = None
) -> FastAPI:
    if settings is None:
        settings = Settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if pipeline is None:
            application.state.pipeline = load_pipeline(settings)
            application.state.models_loaded = True
        yield

    application = FastAPI(lifespan=lifespan)
    application.state.pipeline = pipeline
    application.state.models_loaded = pipeline is not None

    @application.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        # Pydantic errors can include the entire request body in their input or context.
        details = [
            {"type": error["type"], "loc": error["loc"], "msg": "Invalid request"}
            for error in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": details})

    @application.post("/v1/mask")
    def mask(request: MaskRequest) -> MaskResponse:
        try:
            return application.state.pipeline.run(request)
        except Exception:
            # An extractor or decider exception may contain the transcript.
            raise HTTPException(status_code=500, detail="Masking failed") from None

    @application.get("/v1/categories")
    def categories() -> dict[str, list[dict[str, str]]]:
        return {
            "categories": [
                {"category": category.value, "description": _CATEGORY_DESCRIPTIONS[category]}
                for category in PIICategory
            ]
        }

    @application.get("/v1/health")
    def health() -> dict[str, str | bool]:
        return {
            "status": "ok",
            "models_loaded": application.state.models_loaded,
            "decider_model": settings.decider_model_id,
            "ner_model": settings.ner_model_id,
        }

    return application


app = create_app()
