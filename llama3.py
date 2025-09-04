"""
Assistente de voz pessoal usando:
- sounddevice (captura de áudio)
- scipy.io.wavfile (salvar WAV)
- playsound (reproduzir sons/voz)
- pynput.keyboard (hotkeys)
- faster_whisper (transcrição offline/CPU/GPU)
- langchain_groq.ChatGroq (LLM Llama 3 via Groq)
- openai (TTS opcional para falar a resposta)

Atalhos:
- F9: alterna Gravar/Parar (push-to-talk por toggle)
- ESC: sair do programa

Requisitos de ambiente:
- GROQ_API_KEY: chave da API do Groq
- OPENAI_API_KEY: (opcional) para TTS
- WHISPER_MODEL: (opcional) ex.: "base", "small", "medium", "large-v3"; padrão: "small"
- GROQ_LLM_MODEL: (opcional) ex.: "llama-3.1-70b-versatile" (padrão abaixo)

"""
from __future__ import annotations

import os
import sys
import io
import queue
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import sounddevice as sd
from scipy.io import wavfile
from playsound import playsound
from pynput import keyboard

from faster_whisper import WhisperModel
from langchain_groq import ChatGroq

try:
    # A biblioteca correta é `from openai import OpenAI`
    from openai import OpenAI
except Exception:
    OpenAI = None  # TTS ficará desativado se não estiver disponível

# ==========================
# Configurações
# ==========================
SAMPLE_RATE = 16000
CHANNELS = 1
DTYPE = "int16"  # plays nice com WAV PCM
BLOCKSIZE = 1024
BEEP_START = None  # opcional: caminho para um wav/mp3 curto de início (ex.: "assets/start.wav")
BEEP_STOP = None   # opcional: caminho para um wav/mp3 curto de fim

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE", "int8")  # "int8", "float16", "float32"

GROQ_MODEL = os.getenv("GROQ_LLM_MODEL", "llama-3.1-70b-versatile")
SYSTEM_PROMPT = (
    "Você é um assistente de voz útil, direto, e objetivo. Responda em português do Brasil por padrão."
)

ENABLE_TTS = bool(os.getenv("OPENAI_API_KEY")) and (OpenAI is not None)
TTS_MODEL = os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts")
TTS_VOICE = os.getenv("OPENAI_TTS_VOICE", "alloy")

# ==========================
# Utilidades de áudio
# ==========================
@dataclass
class AudioBuffer:
    sample_rate: int
    dtype: str = DTYPE
    frames: List[np.ndarray] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def add(self, data: np.ndarray):
        with self._lock:
            self.frames.append(data.copy())

    def clear(self):
        with self._lock:
            self.frames.clear()

    def to_wav(self, path: str):
        with self._lock:
            if not self.frames:
                raise RuntimeError("Nenhum áudio capturado")
            audio = np.concatenate(self.frames, axis=0)
        # Convert to int16 if not already
        if audio.dtype != np.int16:
            # normaliza caso esteja em float
            if np.issubdtype(audio.dtype, np.floating):
                audio = np.clip(audio, -1.0, 1.0)
                audio = (audio * 32767).astype(np.int16)
            else:
                audio = audio.astype(np.int16)
        wavfile.write(path, self.sample_rate, audio)


class Recorder:
    def __init__(self, samplerate=SAMPLE_RATE, channels=CHANNELS, dtype=DTYPE):
        self.samplerate = samplerate
        self.channels = channels
        self.dtype = dtype
        self._buffer = AudioBuffer(sample_rate=samplerate, dtype=dtype)
        self._stream: Optional[sd.InputStream] = None
        self._recording = False

    def _callback(self, indata, frames, time_info, status):
        if status:
            print(f"[sounddevice] status: {status}")
        if self._recording:
            # cast para dtype alvo
            data = indata.copy()
            if self.dtype == "int16" and data.dtype != np.int16:
                data = (data * 32767).astype(np.int16)
            self._buffer.add(data)

    def start(self):
        if self._recording:
            return
        self._buffer.clear()
        if BEEP_START:
            try:
                playsound(BEEP_START, block=False)
            except Exception:
                pass
        self._stream = sd.InputStream(
            samplerate=self.samplerate,
            channels=self.channels,
            dtype="float32",  # captura em float32 para melhor SNR; convertemos no callback
            blocksize=BLOCKSIZE,
            callback=self._callback,
        )
        self._stream.start()
        self._recording = True
        print("🎙️ Gravando... (F9 para parar)")

    def stop(self) -> str:
        if not self._recording:
            return ""
        self._recording = False
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if BEEP_STOP:
            try:
                playsound(BEEP_STOP, block=False)
            except Exception:
                pass
        # salva em arquivo temporário
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        self._buffer.to_wav(tmp.name)
        print(f"💾 Áudio salvo em {tmp.name}")
        return tmp.name


# ==========================
# Transcrição com faster-whisper
# ==========================
class Transcriber:
    def __init__(self, model_name=WHISPER_MODEL, compute_type=COMPUTE_TYPE):
        print(f"Carregando WhisperModel: {model_name} ({compute_type})...")
        self.model = WhisperModel(model_name, compute_type=compute_type)

    def transcribe(self, wav_path: str) -> str:
        segments, info = self.model.transcribe(
            wav_path,
            language="pt",
            vad_filter=True,
            beam_size=5,
        )
        text_parts = [seg.text for seg in segments]
        text = " ".join(t.strip() for t in text_parts).strip()
        print(f"📝 Transcrição: {text}")
        return text


# ==========================
# LLM via Groq (Llama 3)
# ==========================
class LLM:
    def __init__(self, model_name=GROQ_MODEL):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError("Defina GROQ_API_KEY no ambiente.")
        self.chat = ChatGroq(model=model_name, temperature=0.6)
        self.history: List[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

    def ask(self, user_text: str) -> str:
        self.history.append({"role": "user", "content": user_text})
        # LangChain ChatGroq aceita messages via .invoke com lista estruturada
        from langchain.schema import HumanMessage, SystemMessage, AIMessage

        lc_messages = []
        for m in self.history:
            if m["role"] == "system":
                lc_messages.append(SystemMessage(content=m["content"]))
            elif m["role"] == "user":
                lc_messages.append(HumanMessage(content=m["content"]))
            else:
                lc_messages.append(AIMessage(content=m["content"]))

        resp = self.chat.invoke(lc_messages)
        answer = resp.content if hasattr(resp, "content") else str(resp)
        self.history.append({"role": "assistant", "content": answer})
        print(f"🤖 Assistente: {answer}")
        return answer


# ==========================
# TTS via OpenAI (opcional)
# ==========================
class Speaker:
    def __init__(self):
        if not ENABLE_TTS:
            self.enabled = False
            print("[TTS] Desativado (defina OPENAI_API_KEY para ativar)")
            self.client = None
        else:
            self.enabled = True
            self.client = OpenAI()
            print("[TTS] Ativado com OpenAI")

    def speak(self, text: str):
        if not self.enabled:
            return
        try:
            out_path = os.path.join(tempfile.gettempdir(), "assistant_tts.mp3")
            # API nova com streaming; fallback simples aqui
            audio = self.client.audio.speech.create(
                model=TTS_MODEL,
                voice=TTS_VOICE,
                input=text,
            )
            with open(out_path, "wb") as f:
                f.write(audio.content if hasattr(audio, "content") else audio)  # compat
            playsound(out_path)
        except Exception as e:
            print(f"[TTS] Falha ao sintetizar/rodar áudio: {e}")


# ==========================
# App principal: Hotkeys e loop
# ==========================
class VoiceAssistantApp:
    def __init__(self):
        self.rec = Recorder()
        self.stt = Transcriber()
        self.llm = LLM()
        self.spk = Speaker()
        self._recording = False
        self._stop_event = threading.Event()

    def toggle_record(self):
        if not self._recording:
            self._recording = True
            self.rec.start()
        else:
            path = self.rec.stop()
            self._recording = False
            if path:
                try:
                    text = self.stt.transcribe(path)
                    if text:
                        answer = self.llm.ask(text)
                        self.spk.speak(answer)
                finally:
                    try:
                        os.remove(path)
                    except Exception:
                        pass

    def start(self):
        print("=== Assistente de Voz (F9: gravar/parar, ESC: sair) ===")
        print(f"Whisper: {WHISPER_MODEL} | LLM: {GROQ_MODEL} | TTS: {'on' if self.spk.enabled else 'off'}")

        def on_press(key):
            try:
                if key == keyboard.Key.f9:
                    self.toggle_record()
                elif key == keyboard.Key.esc:
                    if self._recording:
                        self.toggle_record()
                    self._stop_event.set()
                    return False  # parar listener
            except Exception as e:
                print(f"[Hotkey] erro: {e}")

        with keyboard.Listener(on_press=on_press) as listener:
            while not self._stop_event.is_set():
                time.sleep(0.1)
            listener.stop()
        print("Encerrado.")


if __name__ == "__main__":
    try:
        app = VoiceAssistantApp()
        app.start()
    except KeyboardInterrupt:
        print("Interrompido pelo usuário.")
    except Exception as e:
        print(f"Erro fatal: {e}")
        sys.exit(1)
