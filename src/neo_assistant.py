"""
neo_assistant.py
=================
Neo — General-Purpose Voice Assistant — Genesis Audio Stack
- Audio: pymumble (Mumla on Android, same as Genesis)
- STT:   faster-whisper distil-medium.en, cuda float16
- TTS:   FridayTTS (piper, same voice model as Nyx)
- LLM:   genesis_llm.llm_call (adopts existing llama-server)
- Fully conversational — no fixed flow, no exchange limit
- Ends when user says goodbye/exit/quit
"""

import json
import os
import queue
import re
import signal
import sys
import threading
import time
from datetime import datetime

import numpy as np
import pymumble_py3
import yaml
from faster_whisper import WhisperModel

# Genesis LLM client — adopts whatever server is already running
sys.path.insert(0, os.path.expanduser("~/assistant"))
from genesis_llm import start_model, llm_call
from friday_tts import FridayTTS

SENT_END = re.compile(r"(?<=[.!?])\s+")


class NeoAssistant:
    def __init__(self, config_path: str = "config.yaml"):
        self._load_config(config_path)
        self._init_state()
        self._setup_signal_handler()
        self._init_audio()
        self._init_stt()
        self._init_tts()
        self._init_llm()

    # ─────────────────────────────────────────────────────────────────────────
    # INIT
    # ─────────────────────────────────────────────────────────────────────────

    def _load_config(self, path: str):
        config_dir = os.path.dirname(os.path.abspath(path))
        with open(path) as f:
            raw = yaml.safe_load(f)

        self.assistant_name = raw.get("A", {}).get("name", "Neo")
        self.persona        = raw.get("A", {}).get("persona", "You are Neo, a helpful, friendly, and knowledgeable AI assistant.")
        self.llm_cfg        = raw.get("llm", {})
        self.audio_cfg      = raw.get("audio", {})
        self.tts_cfg        = raw.get("tts", {})
        self.perf_cfg       = raw.get("performance", {})

        # Transcript dir — relative to config location
        td = self.perf_cfg.get("transcripts_dir", "data/transcripts")
        self.transcripts_dir = td if os.path.isabs(td) else os.path.join(config_dir, td)

    def _init_state(self):
        self.transcript   = []
        self.history      = []
        self.session_id   = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.turn_num     = 0
        self.perf         = {"tts": [], "stt": [], "llm": []}

        # Mumble audio
        self.audio_q          = queue.Queue()
        self.assistant_speaking_until = [0.0]
        self.listening        = [False]
        self.listen_until     = [0.0]

    def _setup_signal_handler(self):
        def on_interrupt(sig, frame):
            print(f"\n[{self.assistant_name}] Interrupted — saving transcript...")
            self._save_transcript()
            self._print_perf()
            sys.exit(0)
        signal.signal(signal.SIGINT, on_interrupt)

    def _init_audio(self):
        """Connect to Mumble server (same pattern as Genesis)."""
        cfg = self.audio_cfg
        host    = cfg.get("mumble_host",    "127.0.0.1")
        port    = cfg.get("mumble_port",    64738)
        user    = cfg.get("mumble_user",    "Interview_Bot")
        channel = cfg.get("mumble_channel", "Root")

        print(f"Connecting to Mumble at {host}:{port} as {user}...")
        self.mumble = pymumble_py3.Mumble(host, user=user, port=port, reconnect=True)
        self.mumble.callbacks.set_callback(
            pymumble_py3.constants.PYMUMBLE_CLBK_SOUNDRECEIVED,
            self._sound_received
        )
        self.mumble.set_receive_sound(True)
        self.mumble.start()
        self.mumble.is_ready()

        # Join channel
        try:
            ch = self.mumble.channels.find_by_name(channel)
            self.mumble.users.myself.move_in(ch.get("channel_id", 0))
        except Exception:
            pass

        print(f"[audio] Mumble connected — channel: {channel}")

    def _init_stt(self):
        cfg = self.audio_cfg
        model_name   = cfg.get("whisper_model",   "distil-medium.en")
        device       = cfg.get("whisper_device",  "cuda")
        compute_type = cfg.get("whisper_compute", "float16")

        print(f"Loading Whisper ({model_name})...")
        try:
            self.whisper = WhisperModel(model_name, device=device, compute_type=compute_type)
            print(f"[stt] Whisper ready ({device.upper()})")
        except Exception as e:
            print(f"[stt] CUDA failed ({e}), falling back to CPU...")
            self.whisper = WhisperModel(model_name, device="cpu", compute_type="int8")
            print("[stt] Whisper ready (CPU fallback)")

        self.stt_cfg = cfg

    def _init_tts(self):
        print(f"Loading {self.assistant_name} voice model...")
        self.tts = FridayTTS()
        print(f"[tts] {self.assistant_name} voice ready")

    def _init_llm(self):
        model_key = self.llm_cfg.get("model_key", "9B")
        print(f"Starting LLM server ({model_key})...")
        start_model(model_key)
        self._current_model = model_key
        print(f"[llm] Server ready ({model_key})")

    # ─────────────────────────────────────────────────────────────────────────
    # AUDIO CALLBACKS (same pattern as Genesis)
    # ─────────────────────────────────────────────────────────────────────────

    def _sound_received(self, user, chunk_data):
        # Ignore bot's own TTS audio
        if user.get("name", "") in ["Interview_Bot", self.assistant_name]:
            return
        # Gate: don't record while assistant is speaking
        if time.time() < self.assistant_speaking_until[0]:
            return
        if not self.listening[0]:
            return
        if time.time() > self.listen_until[0]:
            self.listening[0] = False
            return
        self.audio_q.put(chunk_data.pcm)  # raw 48kHz

    def _block_mic(self, seconds: float):
        self.assistant_speaking_until[0] = time.time() + seconds + 0.3

    # ─────────────────────────────────────────────────────────────────────────
    # STT — record + transcribe (same downsampling as Genesis: 48kHz → 16kHz)
    # ─────────────────────────────────────────────────────────────────────────

    def _record(self) -> np.ndarray:
        """Collect audio from Mumble queue with VAD silence detection."""
        cfg             = self.stt_cfg
        sil_threshold   = cfg.get("silence_threshold",   0.003)
        sil_duration    = cfg.get("silence_duration",    1.5)
        max_duration    = cfg.get("max_duration",        30)
        speech_timeout  = cfg.get("speech_start_timeout", 10)

        # Clear stale audio
        while not self.audio_q.empty():
            try: self.audio_q.get_nowait()
            except Exception: break

        # Open listen window
        self.listening[0]   = True
        self.listen_until[0] = time.time() + max_duration

        chunks      = []
        has_speech  = False
        sil_count   = 0
        nospeech_ct = 0
        start       = time.time()

        # ~20ms per chunk at 48kHz/960 samples
        chunk_dur    = 0.02
        sil_needed   = int(sil_duration    / chunk_dur)
        nospeech_max = int(speech_timeout  / chunk_dur)

        while True:
            if time.time() - start > max_duration:
                break
            try:
                pcm = self.audio_q.get(timeout=0.1)
            except queue.Empty:
                if not self.listening[0]:
                    break
                continue

            # Downsample 48kHz → 16kHz (take every 3rd sample)
            arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
            arr_16k = arr[::3]
            chunks.append(arr_16k)

            rms = float(np.sqrt(np.mean(arr_16k ** 2)))

            if rms > sil_threshold:
                has_speech  = True
                sil_count   = 0
                nospeech_ct = 0
            elif has_speech:
                sil_count += 1
                if sil_count >= sil_needed:
                    break
            else:
                nospeech_ct += 1
                if nospeech_ct >= nospeech_max:
                    break

        self.listening[0] = False

        if not chunks:
            return np.array([], dtype=np.float32)

        audio = np.concatenate(chunks)
        return np.clip(audio.astype(np.float32), -1.0, 1.0)

    def _transcribe(self, audio: np.ndarray) -> str:
        if len(audio) < 8000:  # < 0.5s at 16kHz
            return ""
        rms = float(np.sqrt(np.mean(audio ** 2)))
        if rms < 0.002:  # near-silence — Whisper hallucinates on this
            return ""
        try:
            segments, _ = self.whisper.transcribe(
                audio,
                language="en",
                beam_size=1,
                no_speech_threshold=0.6,
            )
            return " ".join(s.text for s in segments if s.no_speech_prob < 0.6).strip()
        except Exception as e:
            print(f"[stt] transcription error: {e}")
            return ""

    def _listen(self, retries: int = 2) -> str:
        """Record + transcribe with retry on silence."""
        print("\n🎤 Listening...")
        t0     = time.time()
        audio  = self._record()
        t_rec  = time.time() - t0

        t1    = time.time()
        text  = self._transcribe(audio)
        t_stt = time.time() - t1

        self.perf["stt"].append(t_rec + t_stt)
        print(f"[timing] record={t_rec:.2f}s  whisper={t_stt:.2f}s")

        if text and len(text.strip()) >= 3:
            return text.strip()

        for attempt in range(1, retries + 1):
            print(f"[stt] no speech (attempt {attempt}/{retries}) — asking again...")
            self._speak_direct("Sorry, I didn't catch that — could you please try again?")
            t0    = time.time()
            audio = self._record()
            text  = self._transcribe(audio)
            self.perf["stt"].append(time.time() - t0)
            if text and len(text.strip()) >= 3:
                return text.strip()

        return ""

    # ─────────────────────────────────────────────────────────────────────────
    # TTS
    # ─────────────────────────────────────────────────────────────────────────

    def _respond(self, user_text: str) -> str:
        """Stream LLM response and speak each sentence as it arrives — same as Genesis."""
        max_ctx = 8
        ctx_messages = []
        for h in self.history[-max_ctx:]:
            if h.get("assistant"):
                ctx_messages.append({"role": "assistant", "content": h["assistant"]})
            if h.get("user"):
                ctx_messages.append({"role": "user", "content": h["user"]})

        messages = [
            {"role": "system", "content": (
                self.persona + "\n"
                "Rules:\n"
                "- Never use markdown, bullet points, or headers — this is voice.\n"
                "- Keep responses concise and natural — 1 to 4 sentences.\n"
                "- Be warm, helpful, and conversational.\n"
                "- If asked something you don't know, say so honestly."
            )},
            *ctx_messages,
            {"role": "user", "content": user_text},
        ]

        t0_llm   = time.time()
        full     = ""
        buffer   = ""
        first    = True
        tts_t0   = None
        ttft     = None   # time to first token

        try:
            for token in llm_call(messages, stream=True, think=False,
                                  max_tokens=self.llm_cfg.get("max_tokens", 150)):
                if ttft is None:
                    ttft = time.time() - t0_llm
                full   += token
                buffer += token

                # Speak whenever we hit a sentence boundary
                match = SENT_END.search(buffer)
                if match:
                    sentence = buffer[:match.end()].strip()
                    buffer   = buffer[match.end():]

                    # Strip think tags from sentence
                    sentence = re.sub(r"<think>.*?</think>", "", sentence, flags=re.DOTALL).strip()
                    sentence = re.sub(rf"^{self.assistant_name}:\s*", "", sentence).strip()

                    if sentence and len(sentence.split()) > 1:
                        if first:
                            self.perf["llm"].append(time.time() - t0_llm)
                            tts_t0 = time.time()
                            print(f"[timing] ttft={ttft:.2f}s  t_first_sentence={time.time()-t0_llm:.2f}s")
                            print(f"{self.assistant_name}: {sentence}", end=" ", flush=True)
                            first = False
                        else:
                            print(sentence, end=" ", flush=True)

                        est = max(1.5, len(sentence.split()) * 0.42)
                        self._block_mic(est + 1.5)
                        self.tts.speak(sentence)
                        time.sleep(0.05)

            # Speak any remaining buffer
            remainder = buffer.strip()
            remainder = re.sub(r"<think>.*?</think>", "", remainder, flags=re.DOTALL).strip()
            remainder = re.sub(rf"^{self.assistant_name}:\s*", "", remainder).strip()
            if remainder and len(remainder.split()) > 1:
                print(remainder, flush=True)
                self._block_mic(max(1.5, len(remainder.split()) * 0.42) + 1.5)
                self.tts.speak(remainder)
            elif not first:
                print(flush=True)

            if first:  # nothing was spoken — model returned empty
                self.perf["llm"].append(time.time() - t0_llm)

        except Exception as e:
            print(f"\n[llm] error: {e}")
            fallback = "Sorry, I ran into an issue. Could you say that again?"
            self._speak_direct(fallback)
            return fallback

        # Wait for TTS to fully drain, then release mic
        self.tts.wait_done()
        self.assistant_speaking_until[0] = 0.0
        time.sleep(0.3)

        if tts_t0:
            self.perf["tts"].append(time.time() - tts_t0)

        full_clean = re.sub(r"<think>.*?</think>", "", full, flags=re.DOTALL).strip()
        return full_clean

    def _speak_direct(self, text: str):
        """Speak a fixed string directly (for errors/nudges — not streamed)."""
        if not text or not text.strip():
            return
        print(f"{self.assistant_name}: {text}")
        t0 = time.time()
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        for s in sentences:
            s = s.strip()
            if s and len(s.split()) > 1:
                self._block_mic(max(1.5, len(s.split()) * 0.42) + 1.5)
                self.tts.speak(s)
                time.sleep(0.05)
        self.tts.wait_done()
        self.assistant_speaking_until[0] = 0.0
        time.sleep(0.3)
        self.perf["tts"].append(time.time() - t0)

    # ─────────────────────────────────────────────────────────────────────────
    # TRANSCRIPT
    # ─────────────────────────────────────────────────────────────────────────

    def _log(self, speaker: str, text: str):
        self.transcript.append({
            "speaker": speaker,
            "text":    text,
            "time":    datetime.now().isoformat(),
        })

    def _save_transcript(self):
        if not self.transcript:
            return
        os.makedirs(self.transcripts_dir, exist_ok=True)
        path = os.path.join(self.transcripts_dir, f"session_{self.session_id}.json")
        with open(path, "w") as f:
            json.dump(self.transcript, f, indent=2)
        print(f"[transcript] saved → {path}")

    def _print_perf(self):
        print("\n=== Performance ===")
        for name, times in self.perf.items():
            if times:
                avg = sum(times) / len(times)
                mx  = max(times)
                print(f"  {name.upper():5s}: avg={avg:.2f}s  max={mx:.2f}s  n={len(times)}")

    # ─────────────────────────────────────────────────────────────────────────
    # MAIN LOOP
    # ─────────────────────────────────────────────────────────────────────────

    def run(self):
        print("\n" + "=" * 60)
        print(f"  🤖  {self.assistant_name.upper()} — Voice Assistant")
        print("=" * 60)
        print("  Say 'goodbye', 'bye', or 'exit' to end the session")
        print("  Press Ctrl+C at any time to quit")
        print("=" * 60 + "\n")

        # Greeting
        greeting = f"Hey! I'm {self.assistant_name}. How can I help you today?"
        self._speak_direct(greeting)
        self._log(self.assistant_name, greeting)
        self.history.append({"assistant": greeting, "user": ""})

        EXIT_PHRASES = {"goodbye", "bye", "exit", "quit", "done", "stop", "shut down", "shutting down"}

        while True:
            self.turn_num += 1
            print(f"\n[neo] Turn {self.turn_num}")

            user_text = self._listen()

            if not user_text:
                nudge = "I didn't catch that — could you try again?"
                self._speak_direct(nudge)
                self._log(self.assistant_name, nudge)
                continue

            print(f"You: {user_text}")
            self._log("user", user_text)
            self.history[-1]["user"] = user_text

            if any(re.search(rf"\b{re.escape(phrase)}\b", user_text.lower()) for phrase in EXIT_PHRASES):
                break

            response = self._respond(user_text)
            self._log(self.assistant_name, response)
            self.history.append({"assistant": response, "user": ""})

        # Sign off
        farewell = "Goodbye! Talk to you later."
        self._speak_direct(farewell)
        self._log(self.assistant_name, farewell)

        self._save_transcript()
        self._print_perf()

        print("\n" + "=" * 60)
        print("  ✅ Session ended.")
        print("=" * 60)
