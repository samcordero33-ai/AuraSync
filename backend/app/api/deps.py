"""Dependencias compartidas de FastAPI.

Los servicios viven en ``app.state`` (creados una sola vez en el *lifespan*), de
modo que cada petición recibe la misma instancia cacheada del motor Demucs.
"""

from __future__ import annotations

from fastapi import Request

from ..core.config import Settings
from ..core.storage import JobStorage
from ..services.audio_mixer_service import AudioMixerService
from ..services.audio_processor import AudioProcessor
from ..services.background_jobs import BackgroundJobRunner
from ..services.segmented_dubbing import SegmentedDubbingService
from ..services.transcription_service import TranscriptionService
from ..services.translation_service import TranslationService
from ..services.voice_conversion_service import VoiceConversionService
from ..services.voice_models import VoiceRegistry


def get_settings_dep(request: Request) -> Settings:
    """Configuración activa de la aplicación."""
    return request.app.state.settings


def get_storage(request: Request) -> JobStorage:
    """Almacén de trabajos en disco."""
    return request.app.state.storage


def get_processor(request: Request) -> AudioProcessor:
    """Motor de separación de pistas."""
    return request.app.state.processor


def get_transcription_service(request: Request) -> TranscriptionService:
    """Motor de transcripción (WhisperX)."""
    return request.app.state.transcription


def get_translation_service(request: Request) -> TranslationService:
    """Servicio de traducción adaptada al doblaje."""
    return request.app.state.translation


def get_voice_registry(request: Request) -> VoiceRegistry:
    """Catálogo de perfiles de voz (modelos RVC y referencias)."""
    return request.app.state.voices


def get_voice_conversion(request: Request) -> VoiceConversionService:
    """Motor de conversión Speech-to-Speech (RVC/DSP)."""
    return request.app.state.voice_conversion


def get_background_jobs(request: Request) -> BackgroundJobRunner:
    """Worker local para encolar y consultar conversiones."""
    return request.app.state.jobs


def get_mixer(request: Request) -> AudioMixerService:
    """Servicio de mezcla y masterización final."""
    return request.app.state.mixer


def get_dubbing_service(request: Request) -> SegmentedDubbingService:
    """Orquestador del doblaje completo por segmentos."""
    return request.app.state.dubbing
