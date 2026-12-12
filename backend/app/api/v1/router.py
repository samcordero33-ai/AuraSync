"""Agregador de rutas de la versión 1 de la API."""

from fastapi import APIRouter

from .endpoints import audio, health, jobs, mix, pipeline, text, transcription, voice

api_router = APIRouter()
api_router.include_router(audio.router)
api_router.include_router(transcription.router)
api_router.include_router(text.router)
api_router.include_router(voice.router)
api_router.include_router(jobs.router)
api_router.include_router(mix.router)
api_router.include_router(pipeline.router)
api_router.include_router(health.router)

__all__ = ["api_router"]
