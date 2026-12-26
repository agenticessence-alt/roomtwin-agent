/* RoomTwin Agent — Main HUD Controller, WebSocket/SSE Stream & API Client */
(function (global) {
  'use strict';

  const SESSION_KEY = 'roomtwin_session_id';
  const VOICE_PREF_KEY = 'roomtwin_tts_voice';
  const VOICE_ENABLED_KEY = 'roomtwin_tts_enabled';
  const SUBTITLE_AUTOFADE_MS = 6000;
  const NON_CHAT_MODEL_RE = /(-tts|\btts\b|embedding|imagen|veo|whisper|audio-|dall-e|speech|transcribe|moderation|lyria)/i;

  const DEFAULT_PROVIDERS = {
    gemini: {
      id: 'gemini',
      label: 'Google Gemini',
      mode: 'openai_compatible',
      base_url: 'https://generativelanguage.googleapis.com/v1beta/openai',
      default_model: 'gemini-2.5-flash',
      models: ['gemini-2.5-flash', 'gemini-2.5-pro', 'gemini-2.0-flash'],
      requires_key: true,
      key_hint: 'Paste your Google AI Studio Gemini API key'
    },
    openrouter: {
      id: 'openrouter',
      label: 'OpenRouter',
      mode: 'openai_compatible',
      base_url: 'https://openrouter.ai/api/v1',
      default_model: 'google/gemini-2.5-flash',
      models: [
        'google/gemini-2.5-flash',
        'anthropic/claude-3.5-sonnet',
        'openai/gpt-4o-mini',
        'meta-llama/llama-3.3-70b-instruct:free'
      ],
      requires_key: true,
      key_hint: 'Paste your OpenRouter API key (sk-or-...)'
    },
    groq: {
      id: 'groq',
      label: 'Groq',
      mode: 'openai_compatible',
      base_url: 'https://api.groq.com/openai/v1',
      default_model: 'llama-3.3-70b-versatile',
      models: ['llama-3.3-70b-versatile', 'llama-3.1-8b-instant'],
      requires_key: true,
      key_hint: 'Paste your Groq API key (gsk_...)'
    },
    openai: {
      id: 'openai',
      label: 'OpenAI',
      mode: 'openai_compatible',
      base_url: 'https://api.openai.com/v1',
      default_model: 'gpt-4o-mini',
      models: ['gpt-4o-mini', 'gpt-4o', 'o4-mini'],
      requires_key: true,
      key_hint: 'Paste your OpenAI API key (sk-...)'
    },
    ollama: {
      id: 'ollama',
      label: 'Ollama (Local)',
      mode: 'openai_compatible',
      base_url: 'http://127.0.0.1:11434/v1',
      default_model: 'llama3.2',
      models: ['llama3.2', 'qwen2.5:7b', 'huihui_ai/qwen3.5-abliterated:4B'],
      requires_key: false,
      key_hint: 'No key needed for local Ollama'
    },
    custom: {
      id: 'custom',
      label: 'Custom / Proxy',
      mode: 'openai_compatible',
      base_url: 'http://127.0.0.1:11434/v1',
      default_model: 'llama3.2',
      models: [],
      requires_key: false,
      key_hint: 'Any OpenAI-compatible URL, Agent Zero, or Hermes'
    }
  };

  const DEFAULT_PERSONAS = {
    swarm: {
      id: 'swarm',
      name: 'RoomTwin Swarm',
      short: 'Swarm',
      color: '#00f0ff',
      tagline: 'Unified spatial coordinator'
    },
    ada: {
      id: 'ada',
      name: 'Ada Lovelace',
      short: 'Ada',
      color: '#c084fc',
      tagline: 'Creative spatial architect'
    },
    turing: {
      id: 'turing',
      name: 'Alan Turing',
      short: 'Turing',
      color: '#10b981',
      tagline: 'Systems & security analyst'
    },
    knuth: {
      id: 'knuth',
      name: 'Donald Knuth',
      short: 'Knuth',
      color: '#ffb020',
      tagline: 'Master engineer & builder'
    }
  };

  function cloneCatalog(obj) {
    const out = {};
    Object.keys(obj || {}).forEach((k) => {
      const item = obj[k];
      out[k] = Object.assign({}, item, Array.isArray(item.models) ? { models: item.models.slice() } : {});
    });
    return out;
  }

  function createSessionId() {
    if (global.crypto && typeof global.crypto.randomUUID === 'function') {
      return 'rt-' + global.crypto.randomUUID().slice(0, 12);
    }
    return 'rt-' + Math.random().toString(36).slice(2, 10) + Date.now().toString(36).slice(-4);
  }

  function escapeHtml(str) {
    return String(str == null ? '' : str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function nowStamp() {
    const d = new Date();
    return d.toTimeString().slice(0, 8);
  }

  function isSafeHttpUrl(url) {
    return typeof url === 'string' && /^https?:\/\//i.test(url.trim());
  }

  class RoomTwinApp {
    constructor() {
      this.sessionId = localStorage.getItem(SESSION_KEY) || createSessionId();
      localStorage.setItem(SESSION_KEY, this.sessionId);

      this.config = null;
      this.presets = {
        providers: cloneCatalog(DEFAULT_PROVIDERS),
        personas: cloneCatalog(DEFAULT_PERSONAS)
      };
      this.activePersona = 'swarm';
      this.selectedProviderPreset = 'gemini';
      this.renderMode = 'architectural';
      this.cleanView = false;
      this._fetchedModelsByProvider = {};
      this.scannerStatus = null;
      this.currentScene = null;
      this.scans = [];
      this.busy = false;
      this.spaceHoldActive = false;
      this._subtitleFadeTimer = null;
      this._subtitleHideTimer = null;
      this._isSpeaking = false;
      this._isListening = false;

      this.laptopState = {
        open: false,
        expanded: false,
        query: '',
        url: '',
        title: '',
        summary: '',
        results: [],
        embeddable_hint: true
      };

      // Realtime transport state
      this._ws = null;
      this._wsReconnectTimer = null;
      this._wsRetryMs = 1000;
      this._sse = null;
      this._lastSpeakTimestamp = 0;

      this._cacheDom();
      this._bindUI();
      this._initSubsystems();
      this._boot();
    }

    _cacheDom() {
      const $ = (id) => document.getElementById(id);
      this.el = {
        canvas: $('scene-canvas'),
        statePill: $('agent-state-pill'),
        stateText: $('agent-state-text'),
        d435iPill: $('d435i-status-pill'),
        d435iText: $('d435i-status-text'),
        llmPill: $('llm-status-pill'),
        llmText: $('llm-status-text'),
        demoBadge: $('demo-mode-badge'),
        wsPill: $('ws-status-pill'),
        wsText: $('ws-status-text'),

        btnToggleTools: $('btn-toggle-tools'),
        btnCleanView: $('btn-clean-view'),
        btnExitCleanView: $('btn-exit-clean-view'),
        btnOpenSettings: $('btn-open-settings'),

        toolsBackdrop: $('tools-backdrop'),
        toolsDrawer: $('tools-drawer'),
        btnCloseTools: $('btn-close-tools'),
        drawerD435iBtn: $('drawer-d435i-btn'),
        drawerD435iStatus: $('drawer-d435i-status'),
        drawerLlmBtn: $('drawer-llm-btn'),
        drawerLlmStatus: $('drawer-llm-status'),
        renderModeGroup: $('render-mode-group'),

        btnScanRoom: $('btn-scan-room'),
        btnSampleRoom: $('btn-sample-room'),
        btnRedetectObjects: $('btn-redetect-objects'),
        savedScansSelect: $('saved-scans-select'),
        btnUploadRoom: $('btn-upload-room'),
        roomFileInput: $('room-file-input'),
        btnPlaceLaptop: $('btn-place-laptop'),
        btnToggleGrid: $('btn-toggle-grid'),

        bannerNoCamera: $('banner-no-camera'),
        bannerNoCameraMsg: $('banner-no-camera-msg'),
        btnBannerSample: $('btn-banner-sample'),
        bannerLlmError: $('banner-llm-error'),
        bannerLlmErrorMsg: $('banner-llm-error-msg'),
        btnBannerSettings: $('btn-banner-settings'),
        btnBannerDemo: $('btn-banner-demo'),
        bannerPlaceLaptop: $('banner-place-laptop'),
        btnCancelPlaceLaptop: $('btn-cancel-place-laptop'),

        cameraBar: $('camera-preset-bar'),
        sceneMetaBadge: $('scene-meta-badge'),
        teleAvatarPose: $('tele-avatar-pose'),
        teleLastPath: $('tele-last-path'),
        teleObjectCount: $('tele-object-count'),
        roomObjectsChips: $('room-objects-chips'),
        actionFeed: $('action-feed'),
        btnClearFeed: $('btn-clear-feed'),

        laptopDockPill: $('laptop-dock-pill'),
        laptopDockLabel: $('laptop-dock-label'),
        laptopOverlay: $('laptop-overlay'),
        laptopWindowTitle: $('laptop-window-title'),
        btnLaptopZoom3d: $('btn-laptop-zoom-3d'),
        laptopExternalLink: $('laptop-external-link'),
        btnCollapseLaptop: $('btn-collapse-laptop'),
        btnCloseLaptop: $('btn-close-laptop'),
        laptopBrowseForm: $('laptop-browse-form'),
        laptopUrlInput: $('laptop-url-input'),
        laptopResultsCount: $('laptop-results-count'),
        laptopResultsList: $('laptop-results-list'),
        iframeBlockedNotice: $('iframe-blocked-notice'),
        iframeFallbackLink: $('iframe-fallback-link'),
        btnSwitchSummary: $('btn-switch-summary'),
        laptopIframe: $('laptop-iframe'),
        laptopIframePlaceholder: $('laptop-iframe-placeholder'),
        laptopSummaryMeta: $('laptop-summary-meta'),
        laptopSummaryText: $('laptop-summary-text'),

        subtitleBar: $('subtitle-bar'),
        subtitleVoiceBars: $('subtitle-voice-bars'),
        subtitleRole: $('subtitle-role'),
        subtitleText: $('subtitle-text'),
        btnStopTts: $('btn-stop-tts'),
        btnPersonaCycle: $('btn-persona-cycle'),
        personaChipName: $('persona-chip-name'),
        personaSwitcher: $('persona-switcher'),
        personaTagline: $('persona-tagline'),

        promptForm: $('prompt-form'),
        btnPtt: $('btn-ptt'),
        pttLabel: $('ptt-label'),
        promptInput: $('prompt-input'),
        btnSend: $('btn-send'),

        toastContainer: $('toast-container'),

        settingsBackdrop: $('settings-backdrop'),
        settingsDrawer: $('settings-drawer'),
        btnCloseSettings: $('btn-close-settings'),
        settingsForm: $('settings-form'),
        providerPresetGrid: $('provider-preset-grid'),
        cfgPresetBadge: $('cfg-preset-badge'),
        cfgMode: $('cfg-mode'),
        cfgBaseUrl: $('cfg-base-url'),
        cfgApiKey: $('cfg-api-key'),
        cfgApiKeyStatus: $('cfg-api-key-status'),
        cfgApiKeyHint: $('cfg-api-key-hint'),
        btnClearKey: $('btn-clear-key'),
        cfgModelName: $('cfg-model-name'),
        cfgModelSuggestions: $('cfg-model-suggestions'),
        cfgModelHint: $('cfg-model-hint'),
        btnFetchModels: $('btn-fetch-models'),
        cfgModelWarning: $('cfg-model-warning'),
        cfgModelWarningText: $('cfg-model-warning-text'),
        btnFixNonchatModel: $('btn-fix-nonchat-model'),
        cfgAdvancedDetails: $('cfg-advanced-details'),
        cfgAdvancedPreview: $('cfg-advanced-preview'),
        cfgMaxSteps: $('cfg-max-steps'),
        cfgSystemPrompt: $('cfg-system-prompt'),
        cfgAutoZoom: $('cfg-auto-zoom'),
        cfgDemoMode: $('cfg-demo-mode'),
        cfgTtsVoice: $('cfg-tts-voice'),
        cfgTtsEnabled: $('cfg-tts-enabled'),
        cfgTestResult: $('cfg-test-result'),
        btnTestConfig: $('btn-test-config'),
        btnSaveConfig: $('btn-save-config')
      };
    }

    _initSubsystems() {
      this.scene = null;
      this.voice = null;

      // 3D Scene (with automatic progressive WebGL + 2D Tactical Map fallback)
      try {
        if (typeof global.RoomTwinScene !== 'function') {
          throw new Error('RoomTwinScene script not loaded.');
        }
        this.scene = new global.RoomTwinScene(this.el.canvas, {
          onCameraModeChange: (mode) => this._highlightCameraPreset(mode),
          onPlaceLaptop: (pose) => this._persistLaptopPlacement(pose),
          onAvatarPoseChange: (pose) => {
            if (pose && Array.isArray(pose.position) && this.el.teleAvatarPose) {
              this.el.teleAvatarPose.textContent =
                pose.position[0].toFixed(2) + ', ' + pose.position[2].toFixed(2) + 'm';
            }
          },
          onObjectClick: (obj) => {
            if (obj && (obj.name || obj.label)) {
              const name = obj.name || obj.label;
              if (this.scene) this.scene.highlightObject(obj.id || name, obj);
              this.toast('Selected ' + name + ' — ask agent to walk & inspect it.');
            }
          }
        });

        if (this.scene && typeof this.scene.setRenderMode === 'function') {
          this.scene.setRenderMode(this.renderMode);
        }

        if (this.scene && this.scene.webglAvailable === false) {
          this.toast('2D Tactical Map active (WebGL unavailable in this browser)');
          this._appendFeed('VIEWPORT', '2D Tactical Map active (WebGL unavailable in this browser).', 'system');
        }
      } catch (err) {
        console.warn('[RoomTwin] Scene init failed:', err);
        this.scene = null;
        this.toast('Viewport initialization degraded: ' + (err && err.message ? err.message : err), 'amber');
        this._appendFeed('VIEWPORT WARN', 'Scene renderer unavailable: ' + (err && err.message ? err.message : err), 'error');
      }

      // Voice PTT + TTS + Lip-Sync
      try {
        if (typeof global.RoomTwinVoice !== 'function') {
          throw new Error('RoomTwinVoice script not loaded.');
        }
        this.voice = new global.RoomTwinVoice({
          onTranscript: (text, isFinal) => {
            this.el.promptInput.value = text;
            this._showSubtitle('YOU (VOICE)', text, true, { autoFade: !this._isListening });
            if (isFinal && text.trim()) {
              this.sendChat(text.trim());
            }
          },
          onListeningChange: (listening) => {
            this._isListening = Boolean(listening);
            this.el.btnPtt.classList.toggle('listening', listening);
            if (this.el.pttLabel) {
              this.el.pttLabel.textContent = listening ? 'LISTENING' : 'PTT';
            }
            if (listening) {
              this._showSubtitle('MIC LIVE', 'Listening... speak your command', true, { autoFade: false });
            } else if (!this._isSpeaking) {
              this._scheduleSubtitleFade();
            }
          },
          onSpeakingChange: (speaking) => {
            this._isSpeaking = Boolean(speaking);
            this.el.subtitleVoiceBars.classList.toggle('active', speaking);
            this.el.btnStopTts.classList.toggle('hidden', !speaking);
            if (speaking) {
              this._clearSubtitleTimers();
              this.el.subtitleBar.classList.remove('fading');
            } else if (!this._isListening) {
              this._scheduleSubtitleFade();
            }
          },
          onAmplitude: (amp) => {
            if (this.scene) this.scene.setMouthAmplitude(amp);
          },
          onVoicesChanged: (voices) => this._populateVoicePicker(voices),
          onError: (msg) => this.toast(msg, 'amber')
        });

        const savedEnabled = localStorage.getItem(VOICE_ENABLED_KEY);
        if (savedEnabled !== null) {
          const enabled = savedEnabled === 'true';
          this.voice.setEnabled(enabled);
          this.el.cfgTtsEnabled.checked = enabled;
        }
        const savedVoice = localStorage.getItem(VOICE_PREF_KEY);
        if (savedVoice) {
          this.voice.setVoiceURI(savedVoice);
        }
      } catch (err) {
        console.warn('[RoomTwin] Voice init failed:', err);
        this.voice = null;
        this._appendFeed('VOICE WARN', 'Voice subsystem unavailable: ' + (err && err.message ? err.message : err), 'error');
      }
    }

    _bindUI() {
      // Top bar 3 compact controls + status dots
      this.el.btnToggleTools.addEventListener('click', () => this._toggleToolsDrawer());
      this.el.btnCloseTools.addEventListener('click', () => this._closeToolsDrawer());
      this.el.toolsBackdrop.addEventListener('click', () => this._closeToolsDrawer());

      this.el.btnCleanView.addEventListener('click', () => this._setCleanView(true));
      this.el.btnExitCleanView.addEventListener('click', () => this._setCleanView(false));

      this.el.btnOpenSettings.addEventListener('click', () => this._openSettings());
      this.el.btnCloseSettings.addEventListener('click', () => this._closeSettings());
      this.el.settingsBackdrop.addEventListener('click', () => this._closeSettings());

      this.el.d435iPill.addEventListener('click', () => {
        this._openToolsDrawer();
        this._fetchScannerStatus(true);
      });
      this.el.llmPill.addEventListener('click', () => this._openSettings());

      if (this.el.drawerD435iBtn) {
        this.el.drawerD435iBtn.addEventListener('click', () => this._fetchScannerStatus(true));
      }
      if (this.el.drawerLlmBtn) {
        this.el.drawerLlmBtn.addEventListener('click', () => {
          this._closeToolsDrawer();
          this._openSettings();
        });
      }

      // 3D Render Mode Segmented Control
      if (this.el.renderModeGroup) {
        this.el.renderModeGroup.querySelectorAll('.seg-btn').forEach((btn) => {
          btn.addEventListener('click', () => {
            const mode = btn.getAttribute('data-render-mode');
            if (mode) this._setRenderMode(mode);
          });
        });
      }

      // Room & Scan controls inside Tools Drawer
      this.el.btnScanRoom.addEventListener('click', () => this._triggerRealSenseScan());
      this.el.btnSampleRoom.addEventListener('click', () => this._triggerSampleRoom());
      if (this.el.btnRedetectObjects) {
        this.el.btnRedetectObjects.addEventListener('click', () => this._redetectRoomObjects());
      }
      this.el.btnBannerSample.addEventListener('click', () => this._triggerSampleRoom());
      this.el.btnBannerSettings.addEventListener('click', () => this._openSettings());
      this.el.btnBannerDemo.addEventListener('click', () => this._enableDemoModeQuick());

      this.el.savedScansSelect.addEventListener('change', (e) => {
        const id = e.target.value;
        if (id) this._activateScan(id);
      });

      if (this.el.btnUploadRoom && this.el.roomFileInput) {
        this.el.btnUploadRoom.addEventListener('click', () => {
          this.el.roomFileInput.value = '';
          this.el.roomFileInput.click();
        });
        this.el.roomFileInput.addEventListener('change', (e) => {
          const file = e.target.files && e.target.files[0];
          if (file) this._uploadRoomFile(file);
        });
      }

      this.el.btnPlaceLaptop.addEventListener('click', () => {
        const next = !(this.scene && this.scene.placementMode);
        this._setPlaceLaptop(next);
        if (next) this._closeToolsDrawer();
      });
      this.el.btnCancelPlaceLaptop.addEventListener('click', () => this._setPlaceLaptop(false));

      this.el.btnToggleGrid.addEventListener('click', () => {
        if (!this.scene) return;
        const next = !this.scene.gridVisible;
        this.scene.setGridOverlayVisible(next);
        this.el.btnToggleGrid.classList.toggle('active', next);
      });

      this.el.btnClearFeed.addEventListener('click', () => {
        this.el.actionFeed.innerHTML = '';
      });

      // Dismiss alert banners
      document.querySelectorAll('.banner-dismiss').forEach((btn) => {
        btn.addEventListener('click', () => {
          const targetId = btn.getAttribute('data-dismiss');
          const el = targetId && document.getElementById(targetId);
          if (el) el.classList.add('hidden');
        });
      });

      // Camera Preset Bar
      this.el.cameraBar.querySelectorAll('.preset-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
          const mode = btn.getAttribute('data-camera');
          if (this.scene) this.scene.setCameraMode(mode);
        });
      });

      // Laptop Browser Overlay
      this.el.laptopDockPill.addEventListener('click', () => this._setLaptopOverlayExpanded(true));
      this.el.btnCollapseLaptop.addEventListener('click', () => this._setLaptopOverlayExpanded(false));
      this.el.btnCloseLaptop.addEventListener('click', () => {
        this.el.laptopOverlay.classList.add('hidden');
        this.el.laptopDockPill.classList.remove('hidden');
        this.laptopState.expanded = false;
      });
      this.el.btnLaptopZoom3d.addEventListener('click', () => {
        if (this.scene) {
          this.scene.openLaptop(true);
          this.scene.setCameraMode('laptop');
        }
      });
      this.el.btnSwitchSummary.addEventListener('click', () => this._switchLaptopTab('summary'));

      document.querySelectorAll('.laptop-tab').forEach((tab) => {
        tab.addEventListener('click', () => {
          this._switchLaptopTab(tab.getAttribute('data-laptop-tab'));
        });
      });

      this.el.laptopBrowseForm.addEventListener('submit', (e) => {
        e.preventDefault();
        const q = this.el.laptopUrlInput.value.trim();
        if (!q) return;
        this.sendChat('Open the laptop and browse ' + q);
      });

      // Persona Chip & Floating Popover
      if (this.el.btnPersonaCycle) {
        this.el.btnPersonaCycle.addEventListener('click', (e) => {
          e.stopPropagation();
          this._togglePersonaPopover();
        });
      }

      if (this.el.personaSwitcher) {
        this.el.personaSwitcher.querySelectorAll('.persona-pill').forEach((btn) => {
          btn.addEventListener('click', (e) => {
            e.stopPropagation();
            const personaId = btn.getAttribute('data-persona');
            if (personaId) this._selectPersona(personaId);
            this._setPersonaPopoverOpen(false);
          });
        });
      }

      // Close persona popover on outside click
      document.addEventListener('click', (e) => {
        if (
          this.el.personaSwitcher &&
          !this.el.personaSwitcher.classList.contains('hidden') &&
          !this.el.personaSwitcher.contains(e.target) &&
          this.el.btnPersonaCycle &&
          !this.el.btnPersonaCycle.contains(e.target)
        ) {
          this._setPersonaPopoverOpen(false);
        }
      });

      // Prompt & PTT
      this.el.promptForm.addEventListener('submit', (e) => {
        e.preventDefault();
        const text = this.el.promptInput.value.trim();
        if (!text) return;
        this.el.promptInput.value = '';
        this._setPersonaPopoverOpen(false);
        this.sendChat(text);
      });

      this.el.btnPtt.addEventListener('click', () => {
        if (this.voice) {
          this.voice.toggleListening();
        } else {
          this.toast('Voice recognition is unavailable in this browser.', 'amber');
        }
      });

      this.el.btnStopTts.addEventListener('click', () => {
        if (this.voice) this.voice.stopSpeaking();
      });

      // Keyboard shortcuts
      window.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
          if (this.cleanView) {
            this._setCleanView(false);
            return;
          }
          if (this.scene && this.scene.placementMode) this._setPlaceLaptop(false);
          if (this.el.settingsDrawer.classList.contains('open')) this._closeSettings();
          if (this.el.toolsDrawer.classList.contains('open')) this._closeToolsDrawer();
          if (this.el.personaSwitcher && !this.el.personaSwitcher.classList.contains('hidden')) {
            this._setPersonaPopoverOpen(false);
          }
          return;
        }
        const tag = (e.target && e.target.tagName || '').toLowerCase();
        const isTyping = tag === 'input' || tag === 'textarea' || tag === 'select' || (e.target && e.target.isContentEditable);
        if (e.code === 'Space' && !isTyping && !e.repeat && !this.spaceHoldActive) {
          e.preventDefault();
          this.spaceHoldActive = true;
          if (this.voice) this.voice.startListening();
        }
      });

      window.addEventListener('keyup', (e) => {
        if (e.code === 'Space' && this.spaceHoldActive) {
          e.preventDefault();
          this.spaceHoldActive = false;
          if (this.voice) this.voice.stopListening();
        }
      });

      // 1-Tap BYOK Provider Presets & Fetch Models
      if (this.el.providerPresetGrid) {
        this.el.providerPresetGrid.querySelectorAll('.provider-preset-btn').forEach((btn) => {
          btn.addEventListener('click', () => {
            const presetId = btn.getAttribute('data-provider');
            if (presetId) this._selectProviderPreset(presetId, { applyFields: true });
          });
        });
      }

      if (this.el.btnFetchModels) {
        this.el.btnFetchModels.addEventListener('click', () => this._fetchRemoteModels());
      }

      if (this.el.cfgModelName) {
        this.el.cfgModelName.addEventListener('input', () => this._checkNonChatModelWarning());
        this.el.cfgModelName.addEventListener('change', () => this._checkNonChatModelWarning());
      }

      if (this.el.btnFixNonchatModel) {
        this.el.btnFixNonchatModel.addEventListener('click', () => {
          const rec = this._getRecommendedChatModel();
          this.el.cfgModelName.value = rec;
          this._checkNonChatModelWarning();
          this.toast('Switched model to ' + rec + '.', 'ok');
        });
      }

      if (this.el.cfgMode) {
        this.el.cfgMode.addEventListener('change', () => {
          if (this.el.cfgMode.value !== 'openai_compatible') {
            this._selectProviderPreset('custom', { applyFields: false });
          }
          this._updateAdvancedPreview();
        });
      }

      if (this.el.cfgBaseUrl) {
        this.el.cfgBaseUrl.addEventListener('input', () => {
          this._updateAdvancedPreview();
        });
        this.el.cfgBaseUrl.addEventListener('change', () => {
          const matched = this._matchProviderPresetByUrl(this.el.cfgBaseUrl.value.trim());
          const nextPreset = (this.el.cfgMode && this.el.cfgMode.value !== 'openai_compatible')
            ? 'custom'
            : (matched || 'custom');
          if (nextPreset !== this.selectedProviderPreset) {
            this._selectProviderPreset(nextPreset, { applyFields: false });
          }
          this._updateAdvancedPreview();
        });
      }

      // Settings Drawer form actions
      this.el.btnTestConfig.addEventListener('click', () => this._testConfigConnection());
      this.el.btnClearKey.addEventListener('click', () => this._clearApiKey());
      this.el.settingsForm.addEventListener('submit', (e) => {
        e.preventDefault();
        this._saveConfig();
      });

      this.el.cfgTtsVoice.addEventListener('change', () => {
        const uri = this.el.cfgTtsVoice.value;
        if (this.voice) this.voice.setVoiceURI(uri);
        localStorage.setItem(VOICE_PREF_KEY, uri);
      });
      this.el.cfgTtsEnabled.addEventListener('change', () => {
        const en = this.el.cfgTtsEnabled.checked;
        if (this.voice) this.voice.setEnabled(en);
        localStorage.setItem(VOICE_ENABLED_KEY, String(en));
      });
    }

    async _boot() {
      this._connectWebSocket();
      this._applyPersonaUI(this.activePersona);
      this._setRenderMode(this.renderMode, { silent: true });
      this._selectProviderPreset(this.selectedProviderPreset, { applyFields: false });

      await Promise.all([
        this._fetchPresets(),
        this._fetchHealth(),
        this._fetchScannerStatus(false),
        this._fetchConfig(),
        this._fetchScans(),
        this._fetchCurrentScene()
      ]);

      if (this.config && !this.config.demo_mode) {
        this._probeLlmStatus();
      }
    }

    // ---- Drawers, Clean View, Render Mode & Persona Popover ----

    _setCleanView(enabled) {
      this.cleanView = Boolean(enabled);
      if (this.cleanView) {
        this._closeToolsDrawer();
        this._closeSettings();
        this._setPersonaPopoverOpen(false);
      }
      document.body.classList.toggle('clean-view', this.cleanView);
    }

    _openToolsDrawer() {
      this._closeSettings();
      this._setPersonaPopoverOpen(false);
      this.el.toolsBackdrop.classList.remove('hidden');
      this.el.toolsDrawer.classList.add('open');
      this.el.toolsDrawer.setAttribute('aria-hidden', 'false');
      this.el.btnToggleTools.classList.add('active');
      this.el.btnToggleTools.setAttribute('aria-expanded', 'true');
    }

    _closeToolsDrawer() {
      this.el.toolsBackdrop.classList.add('hidden');
      this.el.toolsDrawer.classList.remove('open');
      this.el.toolsDrawer.setAttribute('aria-hidden', 'true');
      this.el.btnToggleTools.classList.remove('active');
      this.el.btnToggleTools.setAttribute('aria-expanded', 'false');
    }

    _toggleToolsDrawer() {
      if (this.el.toolsDrawer.classList.contains('open')) {
        this._closeToolsDrawer();
      } else {
        this._openToolsDrawer();
      }
    }

    _setRenderMode(mode, options) {
      const valid = ['architectural', 'hybrid', 'points'];
      const clean = valid.includes(mode) ? mode : 'architectural';
      this.renderMode = clean;

      if (this.el.renderModeGroup) {
        this.el.renderModeGroup.querySelectorAll('.seg-btn').forEach((btn) => {
          const isMatch = btn.getAttribute('data-render-mode') === clean;
          btn.classList.toggle('active', isMatch);
          btn.setAttribute('aria-pressed', isMatch ? 'true' : 'false');
        });
      }

      if (this.scene && typeof this.scene.setRenderMode === 'function') {
        this.scene.setRenderMode(clean);
      }

      if (!options || !options.silent) {
        const labels = { architectural: '3D Room', hybrid: 'Hybrid', points: 'Raw Points' };
        this.toast('View Mode: ' + (labels[clean] || clean));
      }
    }

    _setPersonaPopoverOpen(open) {
      if (!this.el.personaSwitcher || !this.el.btnPersonaCycle) return;
      const isOpen = Boolean(open);
      this.el.personaSwitcher.classList.toggle('hidden', !isOpen);
      this.el.btnPersonaCycle.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
    }

    _togglePersonaPopover() {
      if (!this.el.personaSwitcher) return;
      const currentlyHidden = this.el.personaSwitcher.classList.contains('hidden');
      this._setPersonaPopoverOpen(currentlyHidden);
    }

    // ---- HTTP Helpers ----

    async _api(path, options) {
      const opts = Object.assign({ headers: { 'Content-Type': 'application/json' } }, options || {});
      const resp = await fetch(path, opts);
      let data = null;
      try {
        data = await resp.json();
      } catch (_e) {
        data = { ok: false, error: 'HTTP ' + resp.status };
      }
      return { status: resp.status, ok: resp.ok, data: data };
    }

    async _fetchPresets() {
      try {
        const res = await this._api('/api/presets', { method: 'GET' });
        const d = res.data;
        if (!res.ok || !d || typeof d !== 'object') return;

        if (d.providers) {
          const mergedProviders = cloneCatalog(DEFAULT_PROVIDERS);
          if (Array.isArray(d.providers)) {
            d.providers.forEach((item) => {
              if (item && item.id) mergedProviders[item.id] = Object.assign({}, mergedProviders[item.id] || {}, item);
            });
          } else if (typeof d.providers === 'object') {
            Object.keys(d.providers).forEach((id) => {
              const item = d.providers[id];
              if (item && typeof item === 'object') {
                mergedProviders[id] = Object.assign({ id: id }, mergedProviders[id] || {}, item);
              }
            });
          }
          this.presets.providers = mergedProviders;
        }

        if (d.personas) {
          const mergedPersonas = cloneCatalog(DEFAULT_PERSONAS);
          if (Array.isArray(d.personas)) {
            d.personas.forEach((item) => {
              if (item && item.id) mergedPersonas[item.id] = Object.assign({}, mergedPersonas[item.id] || {}, item);
            });
          } else if (typeof d.personas === 'object') {
            Object.keys(d.personas).forEach((id) => {
              const item = d.personas[id];
              if (item && typeof item === 'object') {
                mergedPersonas[id] = Object.assign({ id: id }, mergedPersonas[id] || {}, item);
              }
            });
          }
          this.presets.personas = mergedPersonas;
        }

        this._applyPersonaUI(this.activePersona);
        this._selectProviderPreset(this.selectedProviderPreset, { applyFields: false });
      } catch (_e) {}
    }

    _getPersonaMeta(personaId) {
      const id = String(personaId || this.activePersona || 'swarm').toLowerCase();
      return (
        (this.presets && this.presets.personas && this.presets.personas[id]) ||
        DEFAULT_PERSONAS[id] ||
        DEFAULT_PERSONAS.swarm
      );
    }

    _getPersonaSpeakerLabel(personaId) {
      const meta = this._getPersonaMeta(personaId);
      return String(meta.name || 'RoomTwin Swarm').toUpperCase();
    }

    _applyPersonaUI(personaId) {
      const meta = this._getPersonaMeta(personaId);
      const id = String(meta.id || personaId || 'swarm').toLowerCase();
      this.activePersona = id;

      if (this.el.personaSwitcher) {
        this.el.personaSwitcher.querySelectorAll('.persona-pill').forEach((btn) => {
          const isMatch = btn.getAttribute('data-persona') === id;
          btn.classList.toggle('active', isMatch);
          btn.setAttribute('aria-pressed', isMatch ? 'true' : 'false');
          btn.setAttribute('aria-checked', isMatch ? 'true' : 'false');
        });
      }

      if (this.el.personaChipName) {
        this.el.personaChipName.textContent = meta.short || meta.name || 'Swarm';
      }

      if (this.el.personaTagline) {
        this.el.personaTagline.textContent = meta.tagline || meta.name || '';
      }

      if (this.el.promptInput) {
        this.el.promptInput.placeholder = 'Ask ' + (meta.short || 'Swarm') + '...';
      }

      const color = meta.color || '#00f0ff';
      if (document.documentElement && document.documentElement.style) {
        document.documentElement.style.setProperty('--persona-accent', color);
      }

      if (this.el.subtitleRole) {
        const curRole = String(this.el.subtitleRole.textContent || '').trim().toUpperCase();
        if (curRole !== 'YOU' && curRole !== 'YOU (VOICE)' && curRole !== 'MIC LIVE') {
          this.el.subtitleRole.textContent = this._getPersonaSpeakerLabel(id);
        }
      }

      if (this.scene && typeof this.scene.setPersonaColor === 'function') {
        this.scene.setPersonaColor(color);
      }
      if (this.scene && typeof this.scene.setPersonaLabel === 'function') {
        this.scene.setPersonaLabel(meta.name || meta.short || 'RoomTwin Swarm');
      }
    }

    async _selectPersona(personaId) {
      const meta = this._getPersonaMeta(personaId);
      const id = String(meta.id || personaId || 'swarm').toLowerCase();
      this._applyPersonaUI(id);
      if (this.el.subtitleRole) {
        this.el.subtitleRole.textContent = this._getPersonaSpeakerLabel(id);
      }
      this.toast('Active Agent: ' + meta.name, 'ok');

      try {
        const res = await this._api('/api/config', {
          method: 'POST',
          body: JSON.stringify({ persona: id })
        });
        if (res.ok && res.data) {
          this.config = Object.assign({}, this.config || {}, res.data.config || res.data, { persona: id });
        }
      } catch (_e) {
        this.toast('Could not persist persona selection.', 'amber');
      }
    }

    // ---- BYOK Provider Presets & Smart Non-Chat Model Guard ----

    _getProviderPreset(presetId) {
      const id = String(presetId || 'gemini').toLowerCase();
      return (
        (this.presets && this.presets.providers && this.presets.providers[id]) ||
        DEFAULT_PROVIDERS[id] ||
        DEFAULT_PROVIDERS.custom
      );
    }

    _getRecommendedChatModel() {
      const preset = this._getProviderPreset(this.selectedProviderPreset);
      if (preset && preset.default_model && !NON_CHAT_MODEL_RE.test(preset.default_model)) {
        return preset.default_model;
      }
      return 'gemini-2.5-flash';
    }

    _checkNonChatModelWarning() {
      if (!this.el.cfgModelName || !this.el.cfgModelWarning) return false;
      const val = this.el.cfgModelName.value.trim();
      const isNonChat = Boolean(val) && NON_CHAT_MODEL_RE.test(val);
      if (!isNonChat) {
        this.el.cfgModelWarning.classList.add('hidden');
        return false;
      }
      const rec = this._getRecommendedChatModel();
      if (this.el.cfgModelWarningText) {
        this.el.cfgModelWarningText.textContent =
          '"' + val + '" looks like a TTS/media model and won\'t work for agent chat — click to switch to ' + rec + '.';
      }
      if (this.el.btnFixNonchatModel) {
        this.el.btnFixNonchatModel.textContent = 'Switch to ' + rec;
      }
      this.el.cfgModelWarning.classList.remove('hidden');
      return true;
    }

    _matchProviderPresetByUrl(baseUrl) {
      const url = String(baseUrl || '').toLowerCase().trim();
      if (!url) return '';
      if (url.includes('generativelanguage.googleapis.com')) return 'gemini';
      if (url.includes('openrouter.ai')) return 'openrouter';
      if (url.includes('api.groq.com')) return 'groq';
      if (url.includes('api.openai.com')) return 'openai';
      if (url.includes('127.0.0.1:11434') || url.includes('localhost:11434')) return 'ollama';
      return '';
    }

    _inferProviderPresetFromConfig(cfg) {
      if (!cfg) return 'gemini';
      if (cfg.mode && cfg.mode !== 'openai_compatible') {
        return 'custom';
      }
      const urlMatch = this._matchProviderPresetByUrl(cfg.base_url);
      const declared = String(cfg.provider_preset || '').toLowerCase().trim();
      if (urlMatch) {
        if (declared === 'custom') return 'custom';
        return urlMatch;
      }
      if (declared && (this.presets.providers[declared] || DEFAULT_PROVIDERS[declared])) {
        return declared;
      }
      return 'custom';
    }

    _selectProviderPreset(presetId, options) {
      const opts = options || {};
      const preset = this._getProviderPreset(presetId);
      const id = String(preset.id || presetId || 'custom').toLowerCase();
      this.selectedProviderPreset = id;

      if (this.el.providerPresetGrid) {
        this.el.providerPresetGrid.querySelectorAll('.provider-preset-btn').forEach((btn) => {
          const isMatch = btn.getAttribute('data-provider') === id;
          btn.classList.toggle('active', isMatch);
          btn.setAttribute('aria-pressed', isMatch ? 'true' : 'false');
        });
      }

      if (this.el.cfgPresetBadge) {
        this.el.cfgPresetBadge.textContent = preset.label || id;
      }

      const keyHint = preset.key_hint || 'Enter your provider API key';
      if (this.el.cfgApiKey) {
        this.el.cfgApiKey.placeholder = keyHint;
      }
      if (this.el.cfgApiKeyHint) {
        const suffix = preset.requires_key === false
          ? ' • Optional for local/custom endpoints.'
          : ' • Stored server-side only; leave blank to keep existing key.';
        this.el.cfgApiKeyHint.textContent = keyHint + suffix;
      }

      if (opts.applyFields) {
        if (this.el.cfgMode) {
          this.el.cfgMode.value = preset.mode || 'openai_compatible';
        }
        if (this.el.cfgBaseUrl) {
          if (id === 'custom') {
            if (!this.el.cfgBaseUrl.value.trim()) {
              this.el.cfgBaseUrl.value = preset.base_url || '';
            }
          } else if (preset.base_url) {
            this.el.cfgBaseUrl.value = preset.base_url;
          }
        }
        if (this.el.cfgModelName) {
          this.el.cfgModelName.placeholder = preset.default_model || 'model-name';
          if (preset.default_model) {
            this.el.cfgModelName.value = preset.default_model;
          }
        }
        if (this.el.cfgAdvancedDetails) {
          if (id === 'custom' || (preset.mode && preset.mode !== 'openai_compatible')) {
            this.el.cfgAdvancedDetails.open = true;
          }
        }
        if (this.el.cfgTestResult) {
          this.el.cfgTestResult.classList.add('hidden');
        }
        if (preset.requires_key && this.el.cfgApiKey && !(this.config && this.config.api_key_set)) {
          this.el.cfgApiKey.focus();
        }
      } else if (this.el.cfgModelName && preset.default_model) {
        this.el.cfgModelName.placeholder = preset.default_model;
      }

      const fetched = this._fetchedModelsByProvider[id] || [];
      const combinedModels = this._mergeModelLists(preset.models || [], fetched);
      this._populateModelSuggestions(
        combinedModels,
        fetched.length > 0
          ? (combinedModels.length + ' chat models available')
          : (combinedModels.length > 0 ? (combinedModels.length + ' popular models') : 'Enter any model ID or click Fetch Models')
      );
      this._updateAdvancedPreview();
      this._checkNonChatModelWarning();
    }

    _mergeModelLists(primary, secondary) {
      const seen = new Set();
      const merged = [];
      [primary || [], secondary || []].forEach((arr) => {
        arr.forEach((m) => {
          const val = typeof m === 'string' ? m.trim() : (m && (m.id || m.name) ? String(m.id || m.name).trim() : '');
          if (val && !seen.has(val)) {
            seen.add(val);
            merged.push(val);
          }
        });
      });
      return merged;
    }

    _populateModelSuggestions(models, hintText) {
      if (this.el.cfgModelSuggestions) {
        this.el.cfgModelSuggestions.innerHTML = '';
        (models || []).forEach((modelId) => {
          const opt = document.createElement('option');
          opt.value = modelId;
          this.el.cfgModelSuggestions.appendChild(opt);
        });
      }
      if (this.el.cfgModelHint && hintText !== undefined) {
        this.el.cfgModelHint.textContent = hintText;
      }
    }

    _updateAdvancedPreview() {
      if (!this.el.cfgAdvancedPreview) return;
      const mode = (this.el.cfgMode && this.el.cfgMode.value) || 'openai_compatible';
      const url = (this.el.cfgBaseUrl && this.el.cfgBaseUrl.value.trim()) || '';
      if (!url) {
        this.el.cfgAdvancedPreview.textContent = mode;
        return;
      }
      const shortUrl = url.replace(/^https?:\/\//i, '');
      this.el.cfgAdvancedPreview.textContent = mode === 'openai_compatible' ? shortUrl : (mode + ' • ' + shortUrl);
    }

    async _fetchRemoteModels() {
      if (!this.el.btnFetchModels) return;
      const btn = this.el.btnFetchModels;
      const prevLabel = btn.textContent;
      btn.disabled = true;
      btn.textContent = 'Fetching...';
      if (this.el.cfgModelHint) {
        this.el.cfgModelHint.textContent = 'Querying provider models...';
      }

      try {
        const payload = {
          mode: this.el.cfgMode.value,
          base_url: this.el.cfgBaseUrl.value.trim(),
          provider_preset: this.selectedProviderPreset
        };
        const enteredKey = this.el.cfgApiKey.value.trim();
        if (enteredKey) {
          payload.api_key = enteredKey;
        }

        const res = await this._api('/api/config/models', {
          method: 'POST',
          body: JSON.stringify(payload)
        });
        const d = res.data || {};
        const rawList = Array.isArray(d.models) ? d.models : (Array.isArray(d.data) ? d.data : []);
        const fetchedIds = this._mergeModelLists(rawList, []).filter((m) => !NON_CHAT_MODEL_RE.test(m));

        if (res.ok && d.ok !== false && fetchedIds.length > 0) {
          const preset = this._getProviderPreset(this.selectedProviderPreset);
          this._fetchedModelsByProvider[this.selectedProviderPreset] = fetchedIds;
          const combined = this._mergeModelLists(fetchedIds, preset.models || []);
          this._populateModelSuggestions(combined, 'Fetched ' + fetchedIds.length + ' chat models');
          if (!this.el.cfgModelName.value.trim() || NON_CHAT_MODEL_RE.test(this.el.cfgModelName.value.trim())) {
            this.el.cfgModelName.value = fetchedIds[0];
            this._checkNonChatModelWarning();
          }
          this.toast('Loaded ' + fetchedIds.length + ' chat models from ' + (preset.label || 'provider') + '.', 'ok');
        } else {
          const errMsg = d.message || d.detail || d.error || 'No chat models returned by provider.';
          if (this.el.cfgModelHint) {
            this.el.cfgModelHint.textContent = errMsg;
          }
          this.toast('Fetch Models: ' + errMsg, 'amber');
        }
      } catch (err) {
        if (this.el.cfgModelHint) {
          this.el.cfgModelHint.textContent = 'Fetch failed: ' + err.message;
        }
        this.toast('Fetch Models error: ' + err.message, 'danger');
      } finally {
        btn.disabled = false;
        btn.textContent = prevLabel;
      }
    }

    async _fetchHealth() {
      try {
        await this._api('/api/health', { method: 'GET' });
      } catch (_e) {
        this.toast('Backend server unreachable.', 'danger');
      }
    }

    async _fetchScannerStatus(showToast) {
      try {
        const res = await this._api('/api/scanner/status', { method: 'GET' });
        const st = res.data || {};
        this.scannerStatus = st;
        const connected = Boolean(st.d435i_connected);
        this._syncCameraStatusUI();
        if (showToast) {
          const activeSource = this._getActiveScanSource();
          if (connected) {
            this.toast('Intel RealSense D435i detected.', 'ok');
          } else if (activeSource === 'android_d435i') {
            this.toast('Android D435i scan active.', 'ok');
          } else if (this._isRealScanSource(activeSource)) {
            this.toast('3D room scan active.', 'ok');
          } else {
            this.toast(st.detail || 'D435i not detected.', 'amber');
          }
        }
      } catch (_e) {
        this._setD435iStatus('err', 'Error');
      }
    }

    _setD435iStatus(state, label) {
      this.el.d435iPill.classList.remove('status-ok', 'status-warn', 'status-err', 'status-unknown');
      this.el.d435iPill.classList.add('status-' + state);
      this.el.d435iText.textContent = label;
      this.el.d435iPill.title = 'D435i: ' + label + ' (tap for Room & Tools)';
      if (this.el.drawerD435iStatus) {
        this.el.drawerD435iStatus.textContent = label;
      }
    }

    _getActiveScanSource() {
      const sc = this.currentScene;
      if (!sc) return '';
      return String(sc.source || (sc.meta && sc.meta.source) || '').toLowerCase().trim();
    }

    _isRealScanSource(source) {
      const s = String(source || '').toLowerCase().trim();
      return s === 'android_d435i' || s === 'realsense_d435i' || (Boolean(s) && s !== 'sample_room' && s !== 'unknown');
    }

    _syncCameraStatusUI() {
      const st = this.scannerStatus || {};
      const connected = Boolean(st.d435i_connected);
      const activeSource = this._getActiveScanSource();

      if (!this.scannerStatus && !this._isRealScanSource(activeSource)) {
        return;
      }

      if (connected) {
        this._setD435iStatus('ok', st.device_name || 'Connected');
        this.el.bannerNoCamera.classList.add('hidden');
      } else if (activeSource === 'android_d435i') {
        this._setD435iStatus('ok', 'Android Scan');
        this.el.bannerNoCamera.classList.add('hidden');
      } else if (this._isRealScanSource(activeSource)) {
        this._setD435iStatus('ok', '3D Scan Active');
        this.el.bannerNoCamera.classList.add('hidden');
      } else if (activeSource === 'sample_room') {
        this._setD435iStatus('warn', 'Sample Active');
        this.el.bannerNoCamera.classList.add('hidden');
      } else {
        this._setD435iStatus('warn', 'Not Detected');
        this.el.bannerNoCameraMsg.textContent = 'No USB D435i detected — load a saved scan or Sample Room.';
        this.el.bannerNoCamera.classList.remove('hidden');
      }
    }

    async _fetchConfig() {
      try {
        const res = await this._api('/api/config', { method: 'GET' });
        if (res.data) {
          this._applyConfigToUI(res.data);
        }
      } catch (_e) {}
    }

    _applyConfigToUI(cfg) {
      this.config = cfg;
      this.el.cfgMode.value = cfg.mode || 'openai_compatible';
      this.el.cfgBaseUrl.value = cfg.base_url || '';
      this.el.cfgApiKey.value = '';
      if (cfg.api_key_set) {
        this.el.cfgApiKeyStatus.textContent = 'Set (' + (cfg.api_key_masked || '••••') + ')';
        this.el.cfgApiKeyStatus.classList.add('is-set');
      } else {
        this.el.cfgApiKeyStatus.textContent = 'Not set';
        this.el.cfgApiKeyStatus.classList.remove('is-set');
      }
      this.el.cfgModelName.value = cfg.model_name || '';
      this.el.cfgMaxSteps.value = cfg.max_steps || 6;
      this.el.cfgSystemPrompt.value = cfg.system_prompt || '';
      this.el.cfgAutoZoom.checked = cfg.auto_zoom_laptop !== false;
      this.el.cfgDemoMode.checked = Boolean(cfg.demo_mode);

      const inferredPreset = this._inferProviderPresetFromConfig(cfg);
      this._selectProviderPreset(inferredPreset, { applyFields: false });
      if (this.el.cfgAdvancedDetails && (cfg.mode && cfg.mode !== 'openai_compatible')) {
        this.el.cfgAdvancedDetails.open = true;
      }
      this._updateAdvancedPreview();
      this._checkNonChatModelWarning();

      if (cfg.persona) {
        this._applyPersonaUI(cfg.persona);
      }

      this.el.demoBadge.classList.toggle('hidden', !cfg.demo_mode);
      if (cfg.demo_mode) {
        this._setLlmPill('warn', 'DEMO');
        this.el.bannerLlmError.classList.add('hidden');
      } else {
        this._setLlmPill('unknown', cfg.model_name || cfg.mode || 'Configured');
      }
    }

    async _probeLlmStatus() {
      try {
        const res = await this._api('/api/config/test', { method: 'POST', body: '{}' });
        const d = res.data || {};
        if (d.ok) {
          this._setLlmPill('ok', (this.config && this.config.model_name) || 'Online');
          this.el.bannerLlmError.classList.add('hidden');
        } else {
          this._setLlmPill('err', 'Unreachable');
          this._showLlmErrorBanner(d.message || d.detail || d.error || 'LLM unreachable.');
        }
      } catch (_e) {
        this._setLlmPill('err', 'Unreachable');
      }
    }

    _setLlmPill(state, text) {
      this.el.llmPill.classList.remove('status-ok', 'status-warn', 'status-err', 'status-unknown');
      this.el.llmPill.classList.add('status-' + state);
      this.el.llmText.textContent = text;
      this.el.llmPill.title = 'LLM: ' + text + ' (tap for Settings)';
      if (this.el.drawerLlmStatus) {
        this.el.drawerLlmStatus.textContent = text;
      }
    }

    _showLlmErrorBanner(msg) {
      this.el.bannerLlmErrorMsg.textContent = String(msg || 'LLM endpoint unreachable.');
      this.el.bannerLlmError.classList.remove('hidden');
    }

    async _fetchScans() {
      try {
        const res = await this._api('/api/scans', { method: 'GET' });
        const list = Array.isArray(res.data) ? res.data : (res.data && Array.isArray(res.data.scans) ? res.data.scans : []);
        const activeId = (res.data && res.data.active_scan_id) || (this.currentScene && this.currentScene.scan_id) || '';
        this.scans = list;
        this._renderScansDropdown(list, activeId);
      } catch (_e) {}
    }

    _renderScansDropdown(list, activeId) {
      const sel = this.el.savedScansSelect;
      sel.innerHTML = '';
      if (!list || list.length === 0) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = 'Saved Scans (none)';
        sel.appendChild(opt);
        return;
      }
      list.forEach((s) => {
        const id = typeof s === 'string' ? s : (s.scan_id || s.id || s.name);
        const label = typeof s === 'string' ? s : (s.name || s.scan_id || s.id);
        const opt = document.createElement('option');
        opt.value = id;
        opt.textContent = label + (s.source ? ' [' + s.source + ']' : '');
        if ((activeId && id === activeId) || (s && s.active)) opt.selected = true;
        sel.appendChild(opt);
      });
    }

    async _fetchCurrentScene() {
      try {
        const res = await this._api('/api/scene/current', { method: 'GET' });
        const payload = res.data;
        if (!payload || payload.ok === false || (!payload.scene && !payload.points && !payload.objects && !payload.scan_id)) {
          this.el.sceneMetaBadge.textContent = 'No Scan';
          return;
        }
        const sceneObj = payload.scene
          ? Object.assign({}, payload.scene, payload.avatar_pose ? { avatar_pose: payload.avatar_pose } : {})
          : payload;
        this._applyLoadedScene(sceneObj);
      } catch (_e) {}
    }

    _applyLoadedScene(sceneObj) {
      this.currentScene = sceneObj;
      if (this.scene) {
        this.scene.loadScene(sceneObj);
        if (typeof this.scene.setRenderMode === 'function') {
          this.scene.setRenderMode(this.renderMode);
        }
        const meta = this._getPersonaMeta(this.activePersona);
        if (typeof this.scene.setPersonaColor === 'function') {
          this.scene.setPersonaColor(meta.color || '#00f0ff');
        }
        if (typeof this.scene.setPersonaLabel === 'function') {
          this.scene.setPersonaLabel(meta.name || 'RoomTwin Swarm');
        }
      }

      const scanName = sceneObj.scan_id || sceneObj.name || 'Active Scan';
      this.el.sceneMetaBadge.textContent = scanName;

      if (sceneObj.scan_id) {
        this.el.savedScansSelect.value = sceneObj.scan_id;
      }

      const objectsList =
        (sceneObj.objects && Array.isArray(sceneObj.objects.objects) && sceneObj.objects.objects) ||
        (Array.isArray(sceneObj.objects) ? sceneObj.objects : []) ||
        (sceneObj.scene_objects && Array.isArray(sceneObj.scene_objects.objects) ? sceneObj.scene_objects.objects : []);

      this.el.teleObjectCount.textContent = String(objectsList.length);
      this._renderRoomObjectChips(objectsList);
      this._syncCameraStatusUI();

      // Show subtle laptop dock pill once a scene is loaded
      this.el.laptopDockPill.classList.remove('hidden');
    }

    _renderRoomObjectChips(objects) {
      const wrap = this.el.roomObjectsChips;
      wrap.innerHTML = '';

      if (!objects || objects.length === 0) {
        wrap.innerHTML = '<div class="empty-hint">No semantic objects detected in this scan.</div>';
        return;
      }

      const isLaptopObject = (obj) => {
        if (!obj) return false;
        const normName = String(obj.name || '').toLowerCase().trim();
        const normLabel = String(obj.label || '').toLowerCase().trim();
        const normId = String(obj.id || '').toLowerCase().trim();
        return (
          normName === 'laptop' ||
          normName === 'virtual laptop' ||
          normLabel === 'laptop' ||
          normLabel === 'virtual laptop' ||
          normId === 'laptop' ||
          normId === 'obj_laptop'
        );
      };

      const matchedLaptopObj = objects.find(isLaptopObject);

      const lapChip = document.createElement('button');
      lapChip.type = 'button';
      lapChip.className = 'obj-chip obj-chip-laptop';
      lapChip.dataset.objectId = matchedLaptopObj
        ? String(matchedLaptopObj.id || matchedLaptopObj.name || 'laptop').toLowerCase()
        : 'laptop';
      lapChip.innerHTML = '<span>Virtual Laptop</span><span class="obj-chip-dist">Browse</span>';
      lapChip.addEventListener('click', () => {
        this._closeToolsDrawer();
        this.sendChat('Walk to the laptop, open it, and search Intel RealSense D435i spatial AI');
      });
      wrap.appendChild(lapChip);

      objects.forEach((obj) => {
        if (isLaptopObject(obj)) return;
        const name = obj.name || obj.label || obj.id || 'object';
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'obj-chip';
        btn.dataset.objectId = String(obj.id || name).toLowerCase();

        const distText = typeof obj.distance_m === 'number' ? obj.distance_m.toFixed(1) + 'm' : '';
        btn.innerHTML =
          '<span>' + escapeHtml(name) + '</span>' +
          (distText ? '<span class="obj-chip-dist">' + escapeHtml(distText) + '</span>' : '');

        btn.addEventListener('click', () => {
          this._closeToolsDrawer();
          this.sendChat('Walk to ' + name + ' and inspect it');
        });
        wrap.appendChild(btn);
      });
    }

    // ---- Scanner, AI Vision Re-detect & Laptop Actions ----

    async _triggerRealSenseScan() {
      this.el.btnScanRoom.disabled = true;
      this.toast('Starting Intel RealSense D435i capture...', 'ok');
      this._appendFeed('SCANNER', 'Initiating Intel RealSense D435i RGB-D scan...', 'tool');
      try {
        const res = await this._api('/api/scanner/scan', {
          method: 'POST',
          body: JSON.stringify({ scan_name: 'd435i_room_' + Date.now().toString().slice(-4) })
        });
        const d = res.data || {};
        if (!res.ok || d.ok === false) {
          const msg = d.message || d.detail || d.error || 'RealSense D435i camera not detected.';
          this.toast(msg, 'amber');
          this._appendFeed('SCANNER ERROR', msg, 'error');
          this.el.bannerNoCameraMsg.textContent = msg;
          this.el.bannerNoCamera.classList.remove('hidden');
          this._fetchScannerStatus(false);
          return;
        }
        this.toast('D435i 3D room scan complete!', 'ok');
        this._appendFeed('SCANNER', '3D scan saved: ' + (d.scan_id || 'active'), 'path');
        await Promise.all([this._fetchScans(), this._fetchCurrentScene()]);
        this._closeToolsDrawer();
      } catch (err) {
        this.toast('Scan request failed: ' + err.message, 'danger');
      } finally {
        this.el.btnScanRoom.disabled = false;
      }
    }

    async _triggerSampleRoom() {
      this.el.btnSampleRoom.disabled = true;
      try {
        const res = await this._api('/api/scanner/sample', {
          method: 'POST',
          body: JSON.stringify({ scan_name: 'sample_studio' })
        });
        const d = res.data || {};
        if (!res.ok || d.ok === false) {
          this.toast(d.error || d.detail || 'Failed to load sample room.', 'danger');
          return;
        }
        this.toast('Loaded 3D Sample Studio Room!', 'ok');
        this._appendFeed('SCENE', 'Loaded 3D Sample Studio Room with walls, furniture & A* grid.', 'path');
        await Promise.all([this._fetchScans(), this._fetchCurrentScene()]);
        this._closeToolsDrawer();
      } catch (err) {
        this.toast('Sample room failed: ' + err.message, 'danger');
      } finally {
        this.el.btnSampleRoom.disabled = false;
      }
    }

    async _redetectRoomObjects() {
      const btn = this.el.btnRedetectObjects;
      if (!btn) return;
      const span = btn.querySelector('span');
      const prevText = span ? span.textContent : btn.textContent;
      btn.disabled = true;
      if (span) span.textContent = 'Detecting...';
      this.toast('Running AI Vision & 3D furniture detection...');
      this._appendFeed('VISION', 'Analyzing active 3D scan for walls & furniture...', 'tool');

      try {
        const body = { use_vision: true };
        if (this.currentScene && this.currentScene.scan_id) {
          body.scan_id = this.currentScene.scan_id;
        }
        const res = await this._api('/api/scanner/redetect', {
          method: 'POST',
          body: JSON.stringify(body)
        });
        const d = res.data || {};
        if (!res.ok || d.ok === false) {
          const msg = d.message || d.detail || d.error || 'Object detection failed.';
          this.toast(msg, 'amber');
          this._appendFeed('VISION WARN', msg, 'error');
          return;
        }

        const methodLabel = d.method === 'ai_vision' ? 'AI Vision' : '3D Geometric';
        const summary =
          methodLabel + ' detected ' +
          (d.object_count != null ? d.object_count : '?') + ' objects' +
          (d.wall_count != null ? (' & ' + d.wall_count + ' walls') : '') + '.';
        this.toast(summary, 'ok');
        this._appendFeed('VISION', summary, 'path');
        await Promise.all([this._fetchScans(), this._fetchCurrentScene()]);
        this._closeToolsDrawer();
      } catch (err) {
        this.toast('Detect objects error: ' + err.message, 'danger');
        this._appendFeed('VISION ERROR', err.message, 'error');
      } finally {
        btn.disabled = false;
        if (span) span.textContent = prevText;
      }
    }

    async _uploadRoomFile(file) {
      if (!file) return;
      const filename = String(file.name || 'room.ply');
      const lower = filename.toLowerCase();
      if (!lower.endsWith('.ply') && !lower.endsWith('.glb')) {
        this.toast('Please select a .ply or .glb 3D room file.', 'amber');
        return;
      }

      const scanName = filename
        .replace(/\.(ply|glb)$/i, '')
        .replace(/[^a-zA-Z0-9_-]+/g, '_')
        .replace(/^_+|_+$/g, '')
        .slice(0, 48) || ('upload_' + Date.now().toString().slice(-4));

      if (this.el.btnUploadRoom) this.el.btnUploadRoom.disabled = true;
      this.toast('Uploading ' + filename + '...');
      this._appendFeed('UPLOAD', 'Reading and uploading ' + filename + '...', 'tool');

      try {
        const b64 = await new Promise((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => {
            const raw = String(reader.result || '');
            const commaIdx = raw.indexOf(',');
            resolve(commaIdx >= 0 ? raw.slice(commaIdx + 1) : raw);
          };
          reader.onerror = () => reject(new Error('Could not read file from device.'));
          reader.readAsDataURL(file);
        });

        const res = await this._api('/api/scanner/upload', {
          method: 'POST',
          body: JSON.stringify({
            filename: filename,
            content_b64: b64,
            scan_name: scanName
          })
        });
        const d = res.data || {};
        if (!res.ok || d.ok === false) {
          const msg = d.message || d.detail || d.error || ('Upload failed (HTTP ' + res.status + ')');
          this.toast(msg, 'danger');
          this._appendFeed('UPLOAD ERROR', msg, 'error');
          return;
        }

        const loadedId = d.scan_id || scanName;
        this.toast('Loaded room file: ' + loadedId, 'ok');
        this._appendFeed('SCENE', 'Uploaded & activated room file "' + filename + '" (' + loadedId + ').', 'path');
        await Promise.all([this._fetchScans(), this._fetchCurrentScene()]);
        this._closeToolsDrawer();
      } catch (err) {
        this.toast('Upload failed: ' + err.message, 'danger');
        this._appendFeed('UPLOAD ERROR', err.message, 'error');
      } finally {
        if (this.el.btnUploadRoom) this.el.btnUploadRoom.disabled = false;
        if (this.el.roomFileInput) this.el.roomFileInput.value = '';
      }
    }

    async _activateScan(scanId) {
      try {
        const res = await this._api('/api/scans/' + encodeURIComponent(scanId) + '/activate', { method: 'POST' });
        if (res.ok && res.data && res.data.ok !== false) {
          this.toast('Switched to scan: ' + scanId, 'ok');
          await this._fetchCurrentScene();
          this._closeToolsDrawer();
        } else {
          this.toast('Failed to activate scan: ' + scanId, 'danger');
        }
      } catch (err) {
        this.toast('Activate scan error: ' + err.message, 'danger');
      }
    }

    _setPlaceLaptop(active) {
      if (this.scene) this.scene.setPlacementMode(active);
      this.el.btnPlaceLaptop.classList.toggle('active', Boolean(active));
      this.el.bannerPlaceLaptop.classList.toggle('hidden', !active);
    }

    async _persistLaptopPlacement(pose) {
      this._setPlaceLaptop(false);
      try {
        const res = await this._api('/api/scene/laptop', {
          method: 'POST',
          body: JSON.stringify({
            position: pose.position,
            yaw: pose.yaw,
            placed_on: pose.placed_on || 'manual'
          })
        });
        if (res.ok && res.data && res.data.ok !== false) {
          this.toast('Virtual Laptop placed on ' + (pose.placed_on || 'room surface') + '.', 'ok');
          this._appendFeed(
            'LAPTOP MOVED',
            'Positioned at [' + pose.position.map((v) => v.toFixed(2)).join(', ') + '] on ' + (pose.placed_on || 'manual'),
            'tool'
          );
        } else {
          this.toast((res.data && (res.data.detail || res.data.error)) || 'Failed to save laptop position.', 'amber');
        }
      } catch (err) {
        this.toast('Laptop placement error: ' + err.message, 'danger');
      }
    }

    // ---- Chat & Realtime Transport (WebSocket + SSE Fallback) ----

    _setWsPill(state, text) {
      if (!this.el.wsPill || !this.el.wsText) return;
      this.el.wsPill.classList.remove('ws-open', 'ws-sse', 'ws-connecting', 'ws-closed');
      this.el.wsPill.classList.add('ws-' + state);
      this.el.wsText.textContent = text;
    }

    _connectWebSocket() {
      if (this._ws && (this._ws.readyState === WebSocket.OPEN || this._ws.readyState === WebSocket.CONNECTING)) {
        return;
      }
      const proto = global.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const url = proto + '//' + global.location.host + '/ws?session_id=' + encodeURIComponent(this.sessionId);
      this._setWsPill('connecting', 'SYNC');

      try {
        const ws = new WebSocket(url);
        this._ws = ws;

        ws.onopen = () => {
          this._wsRetryMs = 1000;
          this._stopSSEFallback();
          this._setWsPill('open', 'WS');
        };

        ws.onmessage = (evt) => {
          try {
            const msg = JSON.parse(evt.data);
            this._handleRealtimeEvent(msg);
          } catch (_e) {}
        };

        ws.onerror = () => {
          this._startSSEFallback();
        };

        ws.onclose = () => {
          this._ws = null;
          this._startSSEFallback();
          if (this._wsReconnectTimer) clearTimeout(this._wsReconnectTimer);
          this._wsReconnectTimer = setTimeout(() => {
            this._wsRetryMs = Math.min(10000, this._wsRetryMs * 1.5);
            this._connectWebSocket();
          }, this._wsRetryMs);
        };
      } catch (_e) {
        this._startSSEFallback();
      }
    }

    _startSSEFallback() {
      if (this._sse || typeof global.EventSource !== 'function') {
        if (!this._ws) this._setWsPill('closed', 'OFF');
        return;
      }
      try {
        const url = '/api/events?session_id=' + encodeURIComponent(this.sessionId);
        const es = new EventSource(url);
        this._sse = es;

        es.onopen = () => {
          if (!this._ws || this._ws.readyState !== WebSocket.OPEN) {
            this._setWsPill('sse', 'SSE');
          }
        };

        es.onmessage = (evt) => {
          try {
            const msg = JSON.parse(evt.data);
            this._handleRealtimeEvent(msg);
          } catch (_e) {}
        };

        es.onerror = () => {
          if (!this._ws || this._ws.readyState !== WebSocket.OPEN) {
            this._setWsPill('closed', 'RETRY');
          }
        };
      } catch (_e) {}
    }

    _stopSSEFallback() {
      if (this._sse) {
        try { this._sse.close(); } catch (_e) {}
        this._sse = null;
      }
    }

    async sendChat(message) {
      const clean = String(message || '').trim();
      if (!clean) return;

      this._appendFeed('YOU', clean, 'user');
      this._showSubtitle('YOU', clean, false, { autoFade: true });
      this.el.btnSend.disabled = true;

      if (this._ws && this._ws.readyState === WebSocket.OPEN) {
        try {
          this._ws.send(JSON.stringify({
            type: 'chat',
            session_id: this.sessionId,
            message: clean
          }));
          setTimeout(() => { this.el.btnSend.disabled = false; }, 350);
          return;
        } catch (_e) {}
      }

      try {
        const res = await this._api('/api/chat', {
          method: 'POST',
          body: JSON.stringify({
            session_id: this.sessionId,
            message: clean
          })
        });
        const d = res.data || {};
        if (!res.ok || d.ok === false) {
          this._handleRealtimeEvent({
            type: 'error',
            code: d.code || 'chat_error',
            message: d.message || d.detail || d.error || 'Agent request failed.'
          });
        } else if (d.reply && !this._sse) {
          this._handleRealtimeEvent({ type: 'assistant_reply', text: d.reply });
        }
      } catch (err) {
        this._appendFeed('ERROR', err.message, 'error');
      } finally {
        this.el.btnSend.disabled = false;
      }
    }

    _handleRealtimeEvent(ev) {
      if (!ev || !ev.type) return;
      const type = ev.type;

      if (type === 'pong' || type === 'ping' || type === 'heartbeat') return;

      if (type === 'state') {
        const stateName = String(ev.state || ev.value || 'idle').toLowerCase();
        this._setAgentStateUI(stateName);
        if (this.scene) this.scene.setAgentState(stateName);
        return;
      }

      if (type === 'path_planned') {
        const wps = ev.waypoints || [];
        const dist = typeof ev.distance_m === 'number' ? ev.distance_m.toFixed(2) + 'm' : (wps.length + ' pts');
        this.el.teleLastPath.textContent = dist;
        if (this.scene) this.scene.walkAlongPath(wps, ev.yaw);
        this._appendFeed(
          'A* PATH',
          'Planned route to ' + (ev.target || 'destination') + ' (' + dist + ', ' + wps.length + ' waypoints)',
          'path'
        );
        return;
      }

      if (type === 'avatar_move') {
        if (Array.isArray(ev.position) && this.scene) {
          this.scene.setAvatarPose(ev.position, ev.yaw, false);
        }
        return;
      }

      if (type === 'object_highlight') {
        const idOrName = ev.object_id || ev.name || ev.target || '';
        if (this.scene) this.scene.highlightObject(idOrName, ev);
        this._highlightChip(idOrName);

        let dimStr = '';
        if (Array.isArray(ev.dimensions) && ev.dimensions.length >= 3) {
          dimStr = ev.dimensions.map((v) => Number(v).toFixed(2)).join(' × ') + ' m';
        } else if (ev.dimensions && typeof ev.dimensions === 'object') {
          const d = ev.dimensions;
          dimStr = [d.width || d.w, d.height || d.h, d.depth || d.d]
            .filter((v) => v !== undefined)
            .map((v) => Number(v).toFixed(2))
            .join(' × ') + ' m';
        }
        const distStr = typeof ev.distance_m === 'number' ? ' • dist ' + ev.distance_m.toFixed(2) + 'm' : '';
        this._appendFeed(
          'INSPECT',
          (ev.name || idOrName) + (dimStr ? ' — ' + dimStr : '') + distStr,
          'inspect'
        );
        return;
      }

      if (type === 'laptop_screen') {
        this._handleLaptopScreenEvent(ev);
        return;
      }

      if (type === 'speak') {
        const text = ev.text || ev.message || '';
        if (text) {
          this._lastSpeakTimestamp = Date.now();
          const willSpeak = Boolean(this.voice && this.voice.enabled);
          this._showSubtitle(this._getPersonaSpeakerLabel(), text, willSpeak, { autoFade: !willSpeak });
          if (this.voice) {
            this.voice.speak(text, ev.audio_url || (this.config && this.config.tts_audio_url) || '');
          }
        }
        return;
      }

      if (type === 'tool_start') {
        const argsStr = ev.arguments ? JSON.stringify(ev.arguments) : '';
        this._appendFeed('TOOL ▶ ' + (ev.tool || ev.name || 'action'), argsStr, 'tool');
        return;
      }

      if (type === 'tool_result') {
        const summary = typeof ev.result === 'string'
          ? ev.result
          : (ev.summary || (ev.result && (ev.result.message || ev.result.summary)) || JSON.stringify(ev.result || {}).slice(0, 180));
        this._appendFeed('RESULT ✓ ' + (ev.tool || ev.name || 'tool'), summary, 'tool');
        return;
      }

      if (type === 'assistant_reply') {
        const reply = ev.text || ev.reply || ev.content || '';
        if (reply) {
          const speaker = this._getPersonaSpeakerLabel();
          this._appendFeed(speaker, reply, 'assistant');
          const willSpeak = Date.now() - this._lastSpeakTimestamp > 2000 && Boolean(this.voice && this.voice.enabled);
          this._showSubtitle(speaker, reply, willSpeak, { autoFade: !willSpeak });
          if (willSpeak) {
            this.voice.speak(reply, (this.config && this.config.tts_audio_url) || '');
          }
        }
        this.el.btnSend.disabled = false;
        return;
      }

      if (type === 'scene_updated') {
        this._handleSceneUpdated(ev);
        return;
      }

      if (type === 'laptop_moved') {
        if (Array.isArray(ev.position) && this.scene) {
          this.scene.setLaptopPose(ev.position, ev.yaw);
        }
        return;
      }

      if (type === 'error') {
        const msg = ev.message || ev.detail || ev.error || 'Unknown agent error';
        this._appendFeed('ERROR (' + (ev.code || 'err') + ')', msg, 'error');
        this.toast(msg, 'danger');
        if (ev.code === 'llm_unreachable' || String(ev.code || '').includes('llm')) {
          this._setLlmPill('err', 'Unreachable');
          this._showLlmErrorBanner(msg);
        }
        this.el.btnSend.disabled = false;
      }
    }

    _handleSceneUpdated(ev) {
      const scanId = (ev && ev.scan_id) || '';
      this._sceneUpdateChain = (this._sceneUpdateChain || Promise.resolve()).then(async () => {
        await this._fetchScans();
        await this._fetchCurrentScene();
        const resolvedId = scanId || (this.currentScene && this.currentScene.scan_id) || 'active';
        this._appendFeed('SCENE', 'Loaded 3D scan (' + resolvedId + ')', 'path');
        this.toast('Loaded 3D scan (' + resolvedId + ')', 'ok');
      }).catch(() => {});
      return this._sceneUpdateChain;
    }

    _handleLaptopScreenEvent(ev) {
      if (this.scene) {
        this.scene.openLaptop(true);
        this.scene.updateLaptopScreen(ev);
      }

      this.laptopState.open = true;
      if (ev.query !== undefined) this.laptopState.query = ev.query;
      if (ev.url !== undefined) this.laptopState.url = ev.url;
      if (ev.title !== undefined) this.laptopState.title = ev.title;
      if (ev.summary !== undefined) this.laptopState.summary = ev.summary;
      if (Array.isArray(ev.results)) this.laptopState.results = ev.results;
      if (typeof ev.embeddable_hint === 'boolean') {
        this.laptopState.embeddable_hint = ev.embeddable_hint;
      }

      this._renderLaptopOverlay();

      const action = ev.action || 'browse';
      if (action === 'browse' || ev.url || (Array.isArray(ev.results) && ev.results.length > 0)) {
        this._setLaptopOverlayExpanded(true);
        const shouldZoom = ev.auto_zoom !== undefined
          ? Boolean(ev.auto_zoom)
          : (this.config ? this.config.auto_zoom_laptop !== false : true);
        if (shouldZoom && this.scene) {
          this.scene.setCameraMode('laptop');
        }
      } else {
        this.el.laptopDockPill.classList.remove('hidden');
      }
    }

    _renderLaptopOverlay() {
      const st = this.laptopState;
      const title = st.title || st.query || st.url || 'Virtual Laptop Display';
      this.el.laptopWindowTitle.textContent = title;
      this.el.laptopDockLabel.textContent = String(title).slice(0, 22);
      this.el.laptopUrlInput.value = st.url || st.query || '';

      if (isSafeHttpUrl(st.url)) {
        this.el.laptopExternalLink.href = st.url;
        this.el.laptopExternalLink.classList.remove('hidden');
        this.el.iframeFallbackLink.href = st.url;
      } else {
        this.el.laptopExternalLink.classList.add('hidden');
      }

      const results = Array.isArray(st.results) ? st.results : [];
      this.el.laptopResultsCount.textContent = String(results.length);
      this.el.laptopResultsList.innerHTML = '';

      if (results.length === 0) {
        this.el.laptopResultsList.innerHTML =
          '<div class="empty-hint">No search result list for this view. Check Live Embed or Summary.</div>';
      } else {
        results.forEach((item) => {
          const card = document.createElement('div');
          card.className = 'result-card';
          const itemUrl = item.url || '';
          card.innerHTML =
            '<div class="result-card-title">' + escapeHtml(item.title || itemUrl || 'Untitled') + '</div>' +
            '<div class="result-card-url">' + escapeHtml(itemUrl) + '</div>' +
            '<div class="result-card-snippet">' + escapeHtml(item.snippet || '') + '</div>';

          if (isSafeHttpUrl(itemUrl)) {
            const actions = document.createElement('div');
            actions.className = 'result-card-actions';

            const loadBtn = document.createElement('button');
            loadBtn.type = 'button';
            loadBtn.className = 'mini-hud-btn btn-cyan';
            loadBtn.textContent = 'Load on Laptop';
            loadBtn.addEventListener('click', (e) => {
              e.stopPropagation();
              this.sendChat('Open the laptop and browse ' + itemUrl);
            });

            const ext = document.createElement('a');
            ext.href = itemUrl;
            ext.target = '_blank';
            ext.rel = 'noopener noreferrer';
            ext.className = 'mini-hud-btn btn-external';
            ext.textContent = 'Open in Browser ↗';
            ext.addEventListener('click', (e) => e.stopPropagation());

            actions.appendChild(loadBtn);
            actions.appendChild(ext);
            card.appendChild(actions);

            card.addEventListener('click', () => {
              this.sendChat('Open the laptop and browse ' + itemUrl);
            });
          }

          this.el.laptopResultsList.appendChild(card);
        });
      }

      if (isSafeHttpUrl(st.url)) {
        this.el.laptopIframePlaceholder.classList.add('hidden');
        if (st.embeddable_hint === false) {
          this.el.iframeBlockedNotice.classList.remove('hidden');
          this.el.laptopIframe.src = 'about:blank';
        } else {
          this.el.iframeBlockedNotice.classList.add('hidden');
          this.el.laptopIframe.src = st.url;
        }
      } else {
        this.el.iframeBlockedNotice.classList.add('hidden');
        this.el.laptopIframePlaceholder.classList.remove('hidden');
        this.el.laptopIframe.src = 'about:blank';
      }

      this.el.laptopSummaryMeta.textContent = (st.title ? st.title + ' — ' : '') + (st.url || st.query || '');
      this.el.laptopSummaryText.textContent =
        st.summary || (results.length ? 'Select a result or check the Results tab.' : 'No webpage summary extracted yet.');

      if (isSafeHttpUrl(st.url)) {
        this._switchLaptopTab(st.embeddable_hint === false ? 'summary' : 'iframe');
      } else if (results.length > 0) {
        this._switchLaptopTab('results');
      } else if (st.summary) {
        this._switchLaptopTab('summary');
      }
    }

    _setLaptopOverlayExpanded(expanded) {
      this.laptopState.expanded = Boolean(expanded);
      this.el.laptopOverlay.classList.toggle('hidden', !expanded);
      this.el.laptopDockPill.classList.toggle('hidden', expanded);
    }

    _switchLaptopTab(tabName) {
      document.querySelectorAll('.laptop-tab').forEach((t) => {
        t.classList.toggle('active', t.getAttribute('data-laptop-tab') === tabName);
      });
      ['results', 'iframe', 'summary'].forEach((name) => {
        const pane = document.getElementById('laptop-pane-' + name);
        if (pane) pane.classList.toggle('active', name === tabName);
      });
    }

    // ---- Settings Drawer ----

    _openSettings() {
      this._closeToolsDrawer();
      this._setPersonaPopoverOpen(false);
      this._fetchConfig();
      this.el.cfgTestResult.classList.add('hidden');
      this.el.settingsBackdrop.classList.remove('hidden');
      this.el.settingsDrawer.classList.add('open');
      this.el.settingsDrawer.setAttribute('aria-hidden', 'false');
      this.el.btnOpenSettings.setAttribute('aria-expanded', 'true');
      if (this.el.settingsForm) {
        this.el.settingsForm.scrollTop = 0;
      }
    }

    _closeSettings() {
      this.el.settingsBackdrop.classList.add('hidden');
      this.el.settingsDrawer.classList.remove('open');
      this.el.settingsDrawer.setAttribute('aria-hidden', 'true');
      this.el.btnOpenSettings.setAttribute('aria-expanded', 'false');
    }

    _buildConfigPatch(extra) {
      const patch = {
        provider_preset: this.selectedProviderPreset,
        persona: this.activePersona,
        mode: this.el.cfgMode.value,
        base_url: this.el.cfgBaseUrl.value.trim(),
        model_name: this.el.cfgModelName.value.trim(),
        max_steps: Math.max(1, Math.min(15, parseInt(this.el.cfgMaxSteps.value, 10) || 6)),
        system_prompt: this.el.cfgSystemPrompt.value,
        auto_zoom_laptop: this.el.cfgAutoZoom.checked,
        demo_mode: this.el.cfgDemoMode.checked
      };
      const enteredKey = this.el.cfgApiKey.value.trim();
      if (enteredKey) {
        patch.api_key = enteredKey;
      }
      return Object.assign(patch, extra || {});
    }

    async _saveConfig() {
      this.el.btnSaveConfig.disabled = true;
      try {
        const res = await this._api('/api/config', {
          method: 'POST',
          body: JSON.stringify(this._buildConfigPatch())
        });
        if (res.ok && res.data) {
          this._applyConfigToUI(res.data.config || res.data);
          this.toast('Settings saved.', 'ok');
          this._closeSettings();
          if (!this.el.cfgDemoMode.checked) {
            this._probeLlmStatus();
          }
        } else {
          this.toast((res.data && (res.data.detail || res.data.error)) || 'Failed to save settings.', 'danger');
        }
      } catch (err) {
        this.toast('Save failed: ' + err.message, 'danger');
      } finally {
        this.el.btnSaveConfig.disabled = false;
      }
    }

    async _clearApiKey() {
      try {
        const res = await this._api('/api/config', {
          method: 'POST',
          body: JSON.stringify({ clear_api_key: true })
        });
        if (res.ok && res.data) {
          this._applyConfigToUI(res.data.config || res.data);
          this.toast('Stored API key cleared.', 'amber');
        }
      } catch (err) {
        this.toast('Clear key failed: ' + err.message, 'danger');
      }
    }

    async _enableDemoModeQuick() {
      try {
        const res = await this._api('/api/config', {
          method: 'POST',
          body: JSON.stringify({ demo_mode: true })
        });
        if (res.ok && res.data) {
          this._applyConfigToUI(res.data.config || res.data);
          this.el.bannerLlmError.classList.add('hidden');
          this.toast('Demo Mode enabled — local 3D tools active offline!', 'ok');
        }
      } catch (err) {
        this.toast('Could not enable Demo Mode: ' + err.message, 'danger');
      }
    }

    async _testConfigConnection() {
      this.el.btnTestConfig.disabled = true;
      this.el.cfgTestResult.classList.remove('hidden', 'ok', 'err');
      this.el.cfgTestResult.textContent = 'Testing connection...';
      try {
        const res = await this._api('/api/config/test', {
          method: 'POST',
          body: JSON.stringify(this._buildConfigPatch())
        });
        const d = res.data || {};
        if (d.ok) {
          this.el.cfgTestResult.classList.add('ok');
          this.el.cfgTestResult.textContent = '✓ Connected: ' + (d.message || d.detail || 'Endpoint healthy');
          this._setLlmPill('ok', this.el.cfgModelName.value.trim() || 'Online');
          this.el.bannerLlmError.classList.add('hidden');
        } else {
          this.el.cfgTestResult.classList.add('err');
          const msg = d.message || d.detail || d.error || 'Connection failed';
          this.el.cfgTestResult.textContent = '✕ ' + msg;
          this._setLlmPill('err', 'Unreachable');
        }
      } catch (err) {
        this.el.cfgTestResult.classList.add('err');
        this.el.cfgTestResult.textContent = '✕ ' + err.message;
      } finally {
        this.el.btnTestConfig.disabled = false;
      }
    }

    // ---- UI Helpers & Auto-Fading Ephemeral Subtitle ----

    _setAgentStateUI(stateName) {
      const clean = String(stateName || 'idle').toLowerCase();
      this.el.stateText.textContent = clean.toUpperCase();
      this.el.statePill.className = 'state-pill state-' + clean;
    }

    _highlightCameraPreset(mode) {
      this.el.cameraBar.querySelectorAll('.preset-btn').forEach((btn) => {
        btn.classList.toggle('active', btn.getAttribute('data-camera') === mode);
      });
    }

    _highlightChip(idOrName) {
      const target = String(idOrName || '').toLowerCase();
      this.el.roomObjectsChips.querySelectorAll('.obj-chip').forEach((chip) => {
        const cid = chip.dataset.objectId || '';
        const txt = chip.textContent.toLowerCase();
        chip.classList.toggle('highlighted', Boolean(target) && (cid === target || txt.includes(target)));
      });
    }

    _clearSubtitleTimers() {
      if (this._subtitleFadeTimer) {
        clearTimeout(this._subtitleFadeTimer);
        this._subtitleFadeTimer = null;
      }
      if (this._subtitleHideTimer) {
        clearTimeout(this._subtitleHideTimer);
        this._subtitleHideTimer = null;
      }
    }

    _scheduleSubtitleFade() {
      this._clearSubtitleTimers();
      this._subtitleFadeTimer = setTimeout(() => {
        if (this._isSpeaking || this._isListening) return;
        this.el.subtitleBar.classList.add('fading');
        this._subtitleHideTimer = setTimeout(() => {
          if (this._isSpeaking || this._isListening) return;
          this.el.subtitleBar.classList.add('hidden');
          this.el.subtitleBar.classList.remove('fading');
        }, 460);
      }, SUBTITLE_AUTOFADE_MS);
    }

    _showSubtitle(role, text, animateBars, options) {
      const opts = options || {};
      this._clearSubtitleTimers();
      this.el.subtitleRole.textContent = role;
      this.el.subtitleText.textContent = text;
      this.el.subtitleBar.classList.remove('hidden', 'fading');
      this.el.subtitleVoiceBars.classList.toggle('active', Boolean(animateBars));
      if (opts.autoFade !== false && !animateBars && !this._isSpeaking && !this._isListening) {
        this._scheduleSubtitleFade();
      }
    }

    _appendFeed(tag, text, kind) {
      const item = document.createElement('div');
      item.className = 'feed-item feed-' + (kind || 'system');
      item.innerHTML =
        '<div class="feed-meta"><span>' + escapeHtml(tag) + '</span><span>' + nowStamp() + '</span></div>' +
        '<div class="feed-text">' + escapeHtml(text) + '</div>';
      this.el.actionFeed.appendChild(item);
      this.el.actionFeed.scrollTop = this.el.actionFeed.scrollHeight;
    }

    _populateVoicePicker(voices) {
      const sel = this.el.cfgTtsVoice;
      const current = (this.voice && this.voice.selectedVoiceURI) || localStorage.getItem(VOICE_PREF_KEY) || '';
      sel.innerHTML = '<option value="">System Default Voice</option>';
      (voices || []).forEach((v) => {
        const opt = document.createElement('option');
        opt.value = v.voiceURI || v.name;
        opt.textContent = v.name + (v.lang ? ' (' + v.lang + ')' : '');
        if (opt.value === current) opt.selected = true;
        sel.appendChild(opt);
      });
    }

    toast(message, variant) {
      const div = document.createElement('div');
      div.className = 'toast' + (variant ? ' toast-' + variant : '');
      div.textContent = message;
      this.el.toastContainer.appendChild(div);
      setTimeout(() => {
        div.remove();
      }, 3800);
    }
  }

  document.addEventListener('DOMContentLoaded', () => {
    global.roomTwinApp = new RoomTwinApp();
  });
})(window);
