/* RoomTwin Agent — Web Speech API PTT + TTS + Lip-Sync Amplitude Driver */
(function (global) {
  'use strict';

  class RoomTwinVoice {
    constructor(options) {
      options = options || {};
      this.onTranscript = options.onTranscript || function () {};
      this.onListeningChange = options.onListeningChange || function () {};
      this.onSpeakingChange = options.onSpeakingChange || function () {};
      this.onAmplitude = options.onAmplitude || function () {};
      this.onVoicesChanged = options.onVoicesChanged || function () {};
      this.onError = options.onError || function () {};

      this.enabled = true;
      this.selectedVoiceURI = '';
      this.listening = false;
      this.speaking = false;

      this._recognition = null;
      this._starting = false;
      this._pendingStop = false;
      this._finalTranscript = '';
      this._speechTimer = null;
      this._rafId = null;
      this._envelope = 0;
      this._targetEnvelope = 0;
      this._lastPulseTime = 0;

      // Optional Web Audio AnalyserNode for external TTS audio URL playback
      this._audioCtx = null;
      this._analyser = null;
      this._analyserData = null;
      this._audioEl = null;

      this._initRecognition();
      this._initVoices();
    }

    isSTTSupported() {
      return Boolean(global.SpeechRecognition || global.webkitSpeechRecognition);
    }

    isTTSSupported() {
      return Boolean(global.speechSynthesis && global.SpeechSynthesisUtterance);
    }

    _initRecognition() {
      const SpeechRec = global.SpeechRecognition || global.webkitSpeechRecognition;
      if (!SpeechRec) return;

      const rec = new SpeechRec();
      rec.continuous = false;
      rec.interimResults = true;
      rec.lang = navigator.language || 'en-US';

      rec.onstart = () => {
        this._starting = false;
        if (this._pendingStop) {
          this._pendingStop = false;
          this.listening = false;
          try {
            this._recognition.stop();
          } catch (_e) {
            try { this._recognition.abort(); } catch (_e2) {}
          }
          return;
        }
        this.listening = true;
        this._finalTranscript = '';
        this.onListeningChange(true);
      };

      rec.onresult = (event) => {
        let interim = '';
        let finalChunk = '';
        for (let i = event.resultIndex; i < event.results.length; i++) {
          const res = event.results[i];
          const txt = res[0] ? res[0].transcript : '';
          if (res.isFinal) {
            finalChunk += txt;
          } else {
            interim += txt;
          }
        }
        if (finalChunk) {
          this._finalTranscript = (this._finalTranscript + ' ' + finalChunk).trim();
        }
        const combined = (this._finalTranscript + ' ' + interim).trim();
        if (combined) {
          this.onTranscript(combined, false);
        }
      };

      rec.onerror = (event) => {
        this._starting = false;
        const code = event && event.error ? event.error : 'unknown';
        if (code !== 'no-speech' && code !== 'aborted') {
          this.onError('Speech recognition error: ' + code);
        }
      };

      rec.onend = () => {
        const wasListening = this.listening;
        this._starting = false;
        this._pendingStop = false;
        this.listening = false;
        this.onListeningChange(false);
        if (wasListening && this._finalTranscript) {
          const finalText = this._finalTranscript;
          this._finalTranscript = '';
          this.onTranscript(finalText, true);
        }
      };

      this._recognition = rec;
    }

    _initVoices() {
      if (!this.isTTSSupported()) return;
      const emitVoices = () => {
        const list = this.getVoices();
        this.onVoicesChanged(list);
      };
      emitVoices();
      if (typeof global.speechSynthesis.addEventListener === 'function') {
        global.speechSynthesis.addEventListener('voiceschanged', emitVoices);
      } else {
        global.speechSynthesis.onvoiceschanged = emitVoices;
      }
    }

    getVoices() {
      if (!this.isTTSSupported()) return [];
      try {
        return global.speechSynthesis.getVoices() || [];
      } catch (_e) {
        return [];
      }
    }

    setVoiceURI(uri) {
      this.selectedVoiceURI = uri || '';
    }

    setEnabled(flag) {
      this.enabled = Boolean(flag);
      if (!this.enabled) {
        this.stopSpeaking();
      }
    }

    startListening() {
      if (!this._recognition) {
        this.onError('Web Speech Recognition is not supported in this browser.');
        return false;
      }
      if (this.listening || this._starting) {
        this._pendingStop = false;
        return true;
      }
      this.stopSpeaking();
      try {
        this._finalTranscript = '';
        this._starting = true;
        this._pendingStop = false;
        this._recognition.start();
        return true;
      } catch (err) {
        this._starting = false;
        this._pendingStop = false;
        this.onError('Unable to start microphone: ' + (err.message || err));
        return false;
      }
    }

    stopListening() {
      if (!this._recognition) return;
      if (this._starting && !this.listening) {
        this._pendingStop = true;
        try {
          this._recognition.abort();
        } catch (_e) {}
        return;
      }
      if (!this.listening) return;
      this._pendingStop = false;
      try {
        this._recognition.stop();
      } catch (_e) {
        this._starting = false;
        this.listening = false;
        this.onListeningChange(false);
      }
    }

    toggleListening() {
      if (this.listening || this._starting) {
        this.stopListening();
      } else {
        this.startListening();
      }
    }

    speak(text, audioUrl) {
      const clean = String(text || '').trim();
      if (!clean) return;
      this.stopSpeaking();
      if (!this.enabled) return;

      if (audioUrl) {
        this._speakWithAudioUrl(audioUrl, clean);
        return;
      }

      if (!this.isTTSSupported()) {
        // Fallback: animate avatar mouth briefly even if browser has no TTS
        this._runFallbackMouthOnly(Math.min(5000, Math.max(1200, clean.length * 55)));
        return;
      }

      try {
        const utter = new global.SpeechSynthesisUtterance(clean);
        const voices = this.getVoices();
        if (this.selectedVoiceURI && voices.length) {
          const match = voices.find((v) => v.voiceURI === this.selectedVoiceURI || v.name === this.selectedVoiceURI);
          if (match) utter.voice = match;
        }
        utter.rate = 1.04;
        utter.pitch = 1.0;

        utter.onstart = () => {
          this.speaking = true;
          this.onSpeakingChange(true);
          this._startEnvelopeLoop();
        };

        utter.onboundary = () => {
          // Syllable/word boundary kick for realistic lip-sync
          this._targetEnvelope = 0.65 + Math.random() * 0.35;
          this._lastPulseTime = performance.now();
        };

        utter.onend = () => {
          this._finishSpeaking();
        };

        utter.onerror = () => {
          this._finishSpeaking();
        };

        // Safety fallback in case Chrome/Windows speechSynthesis stalls
        const maxDurationMs = Math.min(35000, Math.max(4000, clean.length * 95));
        this._speechTimer = setTimeout(() => {
          if (this.speaking) this._finishSpeaking();
        }, maxDurationMs);

        global.speechSynthesis.speak(utter);
      } catch (_e) {
        this._runFallbackMouthOnly(2200);
      }
    }

    _speakWithAudioUrl(audioUrl, fallbackText) {
      try {
        const AudioCtx = global.AudioContext || global.webkitAudioContext;
        if (!AudioCtx) {
          this.speak(fallbackText, '');
          return;
        }
        if (!this._audioCtx) {
          this._audioCtx = new AudioCtx();
        }
        if (this._audioCtx.state === 'suspended') {
          this._audioCtx.resume().catch(() => {});
        }
        const audio = new Audio(audioUrl);
        audio.crossOrigin = 'anonymous';
        this._audioEl = audio;

        const src = this._audioCtx.createMediaElementSource(audio);
        const analyser = this._audioCtx.createAnalyser();
        analyser.fftSize = 256;
        src.connect(analyser);
        analyser.connect(this._audioCtx.destination);
        this._analyser = analyser;
        this._analyserData = new Uint8Array(analyser.frequencyBinCount);

        audio.onplay = () => {
          this.speaking = true;
          this.onSpeakingChange(true);
          this._startAnalyserLoop();
        };
        audio.onended = () => this._finishSpeaking();
        audio.onerror = () => {
          this._finishSpeaking();
          this.speak(fallbackText, '');
        };
        audio.play().catch(() => {
          this._finishSpeaking();
          this.speak(fallbackText, '');
        });
      } catch (_e) {
        this.speak(fallbackText, '');
      }
    }

    _runFallbackMouthOnly(durationMs) {
      this.speaking = true;
      this.onSpeakingChange(true);
      this._startEnvelopeLoop();
      this._speechTimer = setTimeout(() => this._finishSpeaking(), durationMs);
    }

    _startAnalyserLoop() {
      const tick = () => {
        if (!this.speaking || !this._analyser || !this._analyserData) {
          this.onAmplitude(0);
          return;
        }
        this._analyser.getByteTimeDomainData(this._analyserData);
        let sumSq = 0;
        for (let i = 0; i < this._analyserData.length; i++) {
          const norm = (this._analyserData[i] - 128) / 128;
          sumSq += norm * norm;
        }
        const rms = Math.sqrt(sumSq / this._analyserData.length);
        const amp = Math.min(1, rms * 4.5);
        this.onAmplitude(amp);
        this._rafId = requestAnimationFrame(tick);
      };
      this._rafId = requestAnimationFrame(tick);
    }

    _startEnvelopeLoop() {
      this._lastPulseTime = performance.now();
      const tick = (now) => {
        if (!this.speaking) {
          this._envelope = 0;
          this.onAmplitude(0);
          return;
        }
        // Keep syllable cadence alive even on browsers that rarely fire onboundary
        if (now - this._lastPulseTime > 150) {
          this._lastPulseTime = now;
          const wave = 0.5 + 0.5 * Math.sin(now * 0.017);
          this._targetEnvelope = 0.25 + wave * 0.65 * (0.65 + Math.random() * 0.35);
        }
        this._targetEnvelope *= 0.92;
        this._envelope += (this._targetEnvelope - this._envelope) * 0.32;
        this.onAmplitude(Math.max(0, Math.min(1, this._envelope)));
        this._rafId = requestAnimationFrame(tick);
      };
      this._rafId = requestAnimationFrame(tick);
    }

    stopSpeaking() {
      if (this._speechTimer) {
        clearTimeout(this._speechTimer);
        this._speechTimer = null;
      }
      if (this._rafId) {
        cancelAnimationFrame(this._rafId);
        this._rafId = null;
      }
      if (this._audioEl) {
        try {
          this._audioEl.pause();
          this._audioEl.src = '';
        } catch (_e) {}
        this._audioEl = null;
      }
      if (this.isTTSSupported()) {
        try {
          global.speechSynthesis.cancel();
        } catch (_e) {}
      }
      this._finishSpeaking();
    }

    _finishSpeaking() {
      if (this._speechTimer) {
        clearTimeout(this._speechTimer);
        this._speechTimer = null;
      }
      if (this._rafId) {
        cancelAnimationFrame(this._rafId);
        this._rafId = null;
      }
      const wasSpeaking = this.speaking;
      this.speaking = false;
      this._envelope = 0;
      this._targetEnvelope = 0;
      this.onAmplitude(0);
      if (wasSpeaking) {
        this.onSpeakingChange(false);
      }
    }
  }

  global.RoomTwinVoice = RoomTwinVoice;
})(window);
