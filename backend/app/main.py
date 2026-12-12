"""Punto de entrada de AuraSync API.

Arranque en desarrollo::

    uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000

``--host 0.0.0.0`` no es opcional si la app Android va a conectarse: con el
valor por defecto (``127.0.0.1``) el emulador (``10.0.2.2``) y cualquier móvil de
la red local se quedan esperando hasta el *timeout* de conexión.

La aplicación se construye con el patrón *factory* (``create_app``) para poder
inyectar una configuración distinta en tests sin tocar variables globales.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .api.v1.router import api_router
from .core.config import Settings, get_settings
from .core.exceptions import AuraSyncError
from .core.logging import configure_logging
from .core.storage import JobStorage
from .services.audio_mixer_service import AudioMixerService
from .services.audio_processor import AudioProcessor
from .services.background_jobs import BackgroundJobRunner
from .services.segmented_dubbing import SegmentedDubbingService
from .services.transcription_service import TranscriptionService
from .services.translation_service import TranslationService
from .services.voice_conversion_service import VoiceConversionService
from .services.voice_models import VoiceRegistry

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Construye la aplicación FastAPI con su configuración y servicios."""
    app_settings = settings or get_settings()
    configure_logging(app_settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Inicializa y libera los recursos de larga vida del proceso."""
        storage = JobStorage(
            app_settings.data_dir,
            max_upload_bytes=app_settings.max_upload_size_bytes,
            ttl_hours=app_settings.job_ttl_hours,
        )
        processor = AudioProcessor(app_settings)
        transcription = TranscriptionService(app_settings)
        translation = TranslationService(app_settings)
        voices = VoiceRegistry(
            app_settings.voice_models_dir, sample_rate=app_settings.voice_sample_rate
        )
        voice_conversion = VoiceConversionService(app_settings, voices)
        mixer = AudioMixerService()

        app.state.settings = app_settings
        app.state.storage = storage
        app.state.processor = processor
        app.state.transcription = transcription
        app.state.translation = translation
        app.state.voices = voices
        app.state.voice_conversion = voice_conversion
        app.state.mixer = mixer
        app.state.dubbing = SegmentedDubbingService(
            app_settings, processor, transcription, translation, voices, voice_conversion, mixer
        )
        app.state.started_at = time.perf_counter()

        jobs = BackgroundJobRunner(
            storage,
            capacity=app_settings.voice_job_capacity,
            api_prefix=app_settings.api_v1_prefix,
        )
        app.state.jobs = jobs
        purged = storage.purge_expired()
        logger.info(
            "%s v%s arrancado [env=%s, separación=%s, transcripción=%s, traducción=%s, "
            "voz=%s, data_dir=%s, purgados=%d]",
            app_settings.app_name,
            app_settings.version,
            app_settings.environment,
            app_settings.engine,
            app_settings.transcription_engine,
            translation.describe()["provider"],
            voice_conversion.describe()["engine"],
            storage.root,
            purged,
        )
        if not processor.engine_ready():
            logger.warning(
                "Motor '%s' no operativo: /health responderá 'degraded'. "
                "Instala torch+demucs o usa AURASYNC_ENGINE=mock.",
                app_settings.engine,
            )
        if not transcription.engine_ready():
            logger.warning(
                "Transcripción '%s' no operativa: instala whisperx o usa "
                "AURASYNC_TRANSCRIPTION_ENGINE=mock.",
                app_settings.transcription_engine,
            )
        if not voice_conversion.engine_ready():
            logger.warning(
                "Conversión de voz '%s' no operativa: /health responderá 'degraded'.",
                voice_conversion.describe()["engine"],
            )

        try:
            yield
        finally:
            # Drenar inferencias aceptadas sin bloquear el event loop del servidor.
            await asyncio.to_thread(jobs.shutdown)
            logger.info("apagando %s", app_settings.app_name)

    app = FastAPI(
        title=app_settings.app_name,
        version=app_settings.version,
        description=(
            "Backend de **AuraSync**: doblaje, traducción y clonación de voz con IA.\n\n"
            "Fase 1 — gestión de archivos y separación de pistas (Demucs).\n\n"
            "Fase 2 — transcripción con marcas por palabra (WhisperX) y traducción "
            "adaptada al español latinoamericano.\n\n"
            "Fase 3 — clonación/conversión de voz (RVC + F0) y mezcla final con el "
            "instrumental. `POST /voice/convert` responde 202 y el progreso se consulta "
            "en `GET /jobs/{job_id}`."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        debug=app_settings.debug,
    )

    app.state.settings = app_settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(app_settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    _register_exception_handlers(app)
    _register_routes(app, app_settings)

    return app


def _register_routes(app: FastAPI, settings: Settings) -> None:
    """Monta los routers y los endpoints informativos."""

    @app.get("/", tags=["Sistema"], summary="Información del servicio")
    def root() -> dict[str, object]:
        """Índice con los enlaces principales de la API."""
        return {
            "app": settings.app_name,
            "version": settings.version,
            "docs": "/docs",
            "health": "/health",
            "api": settings.api_v1_prefix,
        }

    # ``/health`` en la raíz (requisito de la Fase 1) y también bajo /api/v1.
    from .api.v1.endpoints.health import router as health_router

    app.include_router(health_router)
    app.include_router(api_router, prefix=settings.api_v1_prefix)


def _register_exception_handlers(app: FastAPI) -> None:
    """Traduce excepciones de dominio y de validación a JSON uniforme."""

    @app.exception_handler(AuraSyncError)
    async def _handle_domain_error(_: Request, exc: AuraSyncError) -> JSONResponse:
        logger.warning("error de dominio code=%s message=%s", exc.code, exc.message)
        return JSONResponse(status_code=exc.status_code, content={"error": exc.to_payload()})

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "La petición no cumple el contrato de la API.",
                    "details": {"errors": jsonable_encoder(exc.errors())},
                }
            },
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("error no controlado: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "Se produjo un error inesperado en el servidor.",
                }
            },
        )


app = create_app()

__all__ = ["app", "create_app"]
