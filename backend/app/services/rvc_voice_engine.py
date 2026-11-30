"""Adaptador opcional de ``rvc-python`` para el backend ``engine='rvc'``.

Integración del entorno
----------------------
Instala ``requirements-rvc.txt`` en un entorno compatible con sus dependencias
(incluido fairseq); importar este módulo no importa RVC ni descarga pesos.
Configura ``AURASYNC_VOICE_ENGINE=rvc`` y ``AURASYNC_VOICE_MODELS_DIR`` con perfiles
que apunten a checkpoints ``.pth`` reales y, opcionalmente, índices FAISS
``.index``. ``AURASYNC_RVC_DEVICE`` selecciona el dispositivo en el servicio.
``AURASYNC_RVC_F0_METHOD`` proporciona el método por defecto del runtime. Los
parámetros por petición tienen prioridad; la API traduce los valores por defecto
``AURASYNC_RVC_INDEX_RATE``, ``AURASYNC_RVC_FILTER_RADIUS`` y
``AURASYNC_RVC_RMS_MIX_RATE`` a ``ConversionParams``.

``AURASYNC_RVC_FALLBACK_TO_DSP=true`` permite que el servicio degrade a DSP si
falta el runtime o el checkpoint del perfil seleccionado; ``auto`` siempre
permite esa degradación. Este adaptador no implementa DSP ni presenta un audio
copiado como inferencia neuronal. Un ``runtime_factory`` inyectado permite
comprobar el contrato sin instalar RVC ni usar checkpoints reales.

El contrato es el que ya usa AuraSync: ``RVCInference(device=...)``,
``load_model(path, index_path=...)``, ``set_params(...)`` e
``infer_file(source, target)``; ``unload_model()`` se invoca si está disponible.
"""

from __future__ import annotations

import importlib.util
import logging
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from ..core.config import Settings
from ..core.exceptions import EngineUnavailableError, VoiceConversionError
from .audio_io import AudioClip, load_audio, save_audio
from .voice_models import VoiceProfile

if TYPE_CHECKING:
    from .voice_conversion_service import ConversionParams

logger = logging.getLogger(__name__)


class RvcRuntime(Protocol):
    """Frontera de inferencia por archivos; no depende de clases de rvc-python."""

    def load_model(self, path: str, *, index_path: str = "") -> None: ...

    def set_params(self, **kwargs: object) -> None: ...

    def infer_file(self, source: str, target: str) -> None: ...


class RvcVoiceEngine:
    """Conversión neuronal por WAV temporal, con runtime importado bajo demanda.

    La factoría recibe ``device`` y crea una instancia por conversión. No se
    comparte un modelo mutable entre solicitudes. Si la instancia dispone de
    ``unload_model``, se libera en ``finally``, incluso si cargar el modelo,
    configurar los parámetros, inferir o decodificar la salida falla.
    """

    engine = "rvc"

    def __init__(
        self,
        settings: Settings,
        *,
        runtime_factory: Callable[..., RvcRuntime] | None = None,
    ) -> None:
        self._settings = settings
        self._runtime_factory = runtime_factory

    def available(self) -> bool:
        """Indica presencia del runtime, no valida checkpoints ni inferencia real."""
        return self._runtime_factory is not None or self.runtime_available()

    @staticmethod
    def runtime_available() -> bool:
        """Sondea el paquete sin importar dependencias pesadas."""
        try:
            return importlib.util.find_spec("rvc_python") is not None
        except (ImportError, ValueError):
            return False

    @staticmethod
    def import_runtime() -> Callable[..., RvcRuntime]:
        """Importación diferida con error de dominio si el entorno está incompleto."""
        try:
            from rvc_python.infer import RVCInference
        except ImportError as exc:
            raise EngineUnavailableError(
                "El runtime de RVC no está instalado o sus dependencias no están disponibles. "
                "Instala 'requirements-rvc.txt' o usa AURASYNC_VOICE_ENGINE=dsp."
            ) from exc
        return RVCInference

    def f0_method(self, requested: str) -> str:
        """Traduce nombres locales a métodos aceptados por el runtime de RVC."""
        mapping = {"rmvpe": "rmvpe", "crepe": "crepe", "pyin": "harvest", "dsp": "pm"}
        default = self._settings.rvc_f0_method
        # 'auto' es una política local, no un extractor del runtime.
        return mapping.get(requested, mapping.get(default, "rmvpe"))

    def convert(
        self,
        clip: AudioClip,
        voice: VoiceProfile,
        params: ConversionParams,
        pitch_semitones: float,
        device: str,
    ) -> AudioClip:
        """Carga el perfil, aplica los controles RVC y decodifica su archivo de salida.

        ``pitch_semitones`` es el pitch ya resuelto por el servicio (desplazamiento
        solicitado más ajuste opcional al perfil); RVC recibe semitonos enteros.
        La salida se remuestrea al formato de entrada. El servicio conserva la
        duración exacta y controla picos después de esta frontera de inferencia.
        """
        if not voice.rvc_ready:
            raise VoiceConversionError(
                f"El perfil '{voice.voice_id}' no tiene checkpoint .pth para RVC.",
                details={"voice_id": voice.voice_id, "engine": self.engine},
            )

        runtime_factory = self._runtime_factory or self.import_runtime()
        with tempfile.TemporaryDirectory(prefix="aurasync-rvc-") as tmp:
            inference: RvcRuntime | None = None
            try:
                source_wav = save_audio(Path(tmp) / "input.wav", clip, subtype="PCM_16")
                target_wav = Path(tmp) / "output.wav"
                inference = runtime_factory(device=device)
                inference.load_model(
                    str(voice.model_path),
                    index_path=str(voice.index_path) if voice.index_path else "",
                )
                inference.set_params(
                    f0up_key=round(pitch_semitones),
                    f0method=self.f0_method(params.f0_method),
                    index_rate=float(params.index_rate),
                    filter_radius=int(params.filter_radius),
                    resample_sr=int(clip.sample_rate),
                    rms_mix_rate=float(params.rms_mix_rate),
                    protect=float(params.protect),
                )
                inference.infer_file(str(source_wav), str(target_wav))
                if not target_wav.is_file():
                    raise VoiceConversionError(
                        "RVC no generó el archivo de salida.",
                        details={"voice_id": voice.voice_id},
                    )
                return load_audio(target_wav, sample_rate=clip.sample_rate, mono=True)
            except (EngineUnavailableError, VoiceConversionError):
                raise
            except Exception as exc:
                raise VoiceConversionError(
                    f"RVC falló al convertir la voz: {exc}",
                    details={"voice_id": voice.voice_id, "device": device},
                ) from exc
            finally:
                unload = getattr(inference, "unload_model", None)
                if callable(unload):
                    try:
                        unload()
                    except Exception:
                        # No ocultar el error original de carga/inferencia/decodificación.
                        logger.warning(
                            "RVC no pudo liberar el modelo voice=%s", voice.voice_id, exc_info=True
                        )


__all__ = ["RvcVoiceEngine"]
