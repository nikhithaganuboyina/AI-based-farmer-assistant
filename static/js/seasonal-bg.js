/* =========================================================
   SMART FARMING ASSISTANT — SEASONAL BACKGROUND ENGINE
   Single-canvas particle renderer + weather auto-detection
   + calendar-season fallback so animations work immediately
   + optional Web Audio API rain ambience (muted by default).
   ========================================================= */

(function () {
    "use strict";

    if (window.SFASeasonalBG) return;

    const STORAGE_PREF_KEY = "sfa_season_pref";
    const STORAGE_CITY_KEY = "sfa_last_city";
    const SESSION_WEATHER_KEY = "sfa_cached_weather";
    const WEATHER_TTL_MS = 15 * 60 * 1000;

    const VALID_MODES = ["auto", "rainy", "winter", "summer", "autumn", "spring", "default"];

    const SEASON_META = {
        auto:    { icon: "🔄", label: "Auto" },
        rainy:   { icon: "🌧️", label: "Rainy" },
        winter:  { icon: "❄️", label: "Winter" },
        summer:  { icon: "☀️", label: "Summer" },
        autumn:  { icon: "🍂", label: "Autumn" },
        spring:  { icon: "🌸", label: "Spring" },
        default: { icon: "🌿", label: "Off" }
    };

    const AUTUMN_COLORS = [
        "#ff8c1a", "#e66a17", "#ffcf33", "#e8a317",
        "#d93829", "#b82d1f", "#a0522d", "#c85a17"
    ];

    const SPRING_COLORS = [
        "#ffb3c6", "#ffc8da", "#ff8fab", "#fff0f6",
        "#f7cbe4", "#95e8bc", "#b6f2cd"
    ];

    const state = {
        mode: "auto",
        activeSeason: "default",
        weatherSourceLabel: "",
        reducedMotion: false,
        rainSoundEnabled: false,
        particles: [],
        splashes: [],
        bolt: null,
        snowLevel: 0,
        snowProfile: [],
        rafId: null,
        lightningTimer: null,
        statusTimer: null,
        lastFrameTs: 0,
        width: 0,
        height: 0,
        dpr: 1,
        audioCtx: null,
        audioGain: null,
        audioNodes: []
    };

    let rootEl = null;
    let canvasEl = null;
    let ctx = null;
    let flashEl = null;
    let controlEl = null;
    let statusEl = null;
    let audioBtnEl = null;
    let modeButtons = {};

    /* ---------- Storage Helpers ---------- */
    function readLocal(key) {
        try { return localStorage.getItem(key); } catch (_) { return null; }
    }
    function writeLocal(key, val) {
        try { localStorage.setItem(key, val); } catch (_) {}
    }
    function readSession(key) {
        try {
            const raw = sessionStorage.getItem(key);
            return raw ? JSON.parse(raw) : null;
        } catch (_) { return null; }
    }
    function writeSession(key, obj) {
        try { sessionStorage.setItem(key, JSON.stringify(obj)); } catch (_) {}
    }

    /* ---------- Helpers ---------- */
    function rand(min, max) {
        return min + Math.random() * (max - min);
    }

    function getCalendarSeason() {
        const month = new Date().getMonth(); // 0=Jan..11=Dec
        if (month === 11 || month === 0 || month === 1) return "winter";
        if (month >= 2 && month <= 4) return "spring";
        if (month >= 5 && month <= 8) return "rainy";
        return "autumn"; // Sep-Nov
    }

    function getDensityScale() {
        const w = window.innerWidth;
        if (w < 640) return 0.55;
        if (w < 1024) return 0.82;
        return 1.05;
    }

    function getTargetCount(season) {
        const scale = getDensityScale();
        switch (season) {
            case "rainy":  return Math.round(165 * scale);
            case "winter": return Math.round(115 * scale);
            case "summer": return Math.round(42 * scale);
            case "autumn": return Math.round(52 * scale);
            case "spring": return Math.round(58 * scale);
            default:       return 0;
        }
    }

    /* ---------- Weather-to-Season Mapping ---------- */
    function mapWeatherToSeason(conditionText, tempC, weatherCode, rainMm) {
        const desc = String(conditionText || "").toLowerCase();
        const code = typeof weatherCode === "number" ? weatherCode : null;
        const temp = typeof tempC === "number" && !isNaN(tempC) ? tempC : null;
        const hasRain = typeof rainMm === "number" && rainMm > 0;

        if (
            hasRain ||
            (code !== null && code >= 200 && code < 600) ||
            /(rain|drizzle|thunder|storm|shower|monsoon|squall)/.test(desc)
        ) {
            return "rainy";
        }

        if (
            (code !== null && code >= 600 && code < 700) ||
            /(snow|sleet|blizzard|freezing|frost|hail)/.test(desc) ||
            (temp !== null && temp <= 14)
        ) {
            return "winter";
        }

        if (
            temp !== null && temp >= 28 &&
            /(clear|sun|fair|hot|warm|haze|smoke|dust|cloud)/.test(desc)
        ) {
            return "summer";
        }

        if (/(clear|sunny)/.test(desc) && (temp === null || temp >= 25)) {
            return "summer";
        }

        if (/(mist|fog|haze|smoke|overcast)/.test(desc) && temp !== null && temp <= 22) {
            return "autumn";
        }

        return getCalendarSeason();
    }

    function normalizeWeatherPayload(data) {
        if (!data || typeof data !== "object") return null;

        // OpenWeatherMap format (from weather.html)
        if (data.main && data.weather && data.weather[0]) {
            return {
                city: data.name || "",
                temp: typeof data.main.temp === "number" ? data.main.temp : parseFloat(data.main.temp),
                condition: data.weather[0].description || data.weather[0].main || "",
                weatherCode: typeof data.weather[0].id === "number" ? data.weather[0].id : null,
                rainMm: data.rain && typeof data.rain["1h"] === "number" ? data.rain["1h"] : 0
            };
        }

        // Flask /get-weather endpoint format
        if (typeof data.condition === "string" && typeof data.temp !== "undefined") {
            return {
                city: data.city || "",
                temp: typeof data.temp === "number" ? data.temp : parseFloat(data.temp),
                condition: data.condition,
                weatherCode: null,
                rainMm: 0
            };
        }

        return null;
    }

    function showStatusToast(msg) {
        if (!statusEl) return;
        statusEl.textContent = msg;
        statusEl.classList.add("sfa-show");
        if (state.statusTimer) window.clearTimeout(state.statusTimer);
        state.statusTimer = window.setTimeout(function () {
            statusEl.classList.remove("sfa-show");
        }, 3200);
    }

    function applyWeatherData(rawData, persistCity) {
        const info = normalizeWeatherPayload(rawData);
        if (!info) return;

        const detected = mapWeatherToSeason(
            info.condition,
            info.temp,
            info.weatherCode,
            info.rainMm
        );

        const tempStr = typeof info.temp === "number" && !isNaN(info.temp)
            ? " " + Math.round(info.temp) + "°C"
            : "";
        const placeStr = info.city ? info.city + ":" : "Live weather:";
        const label = placeStr + tempStr + " " + (info.condition || detected) + " → " + SEASON_META[detected].label;

        writeSession(SESSION_WEATHER_KEY, {
            ts: Date.now(),
            season: detected,
            label: label
        });

        if (persistCity && info.city) {
            writeLocal(STORAGE_CITY_KEY, info.city);
        }

        state.weatherSourceLabel = label;

        if (state.mode === "auto") {
            setActiveSeason(detected);
            showStatusToast(label);
        }
    }

    function tryAutoWeatherDetection() {
        const cached = readSession(SESSION_WEATHER_KEY);
        if (cached && cached.season && (Date.now() - cached.ts) < WEATHER_TTL_MS) {
            state.weatherSourceLabel = cached.label || ("Detected: " + SEASON_META[cached.season].label);
            if (state.mode === "auto") {
                setActiveSeason(cached.season);
                showStatusToast(state.weatherSourceLabel);
            }
            return;
        }

        const lastCity = readLocal(STORAGE_CITY_KEY);
        if (!lastCity) {
            // Immediately display the real current calendar season so the user sees effects right away
            const calSeason = getCalendarSeason();
            state.weatherSourceLabel = "Current season: " + SEASON_META[calSeason].label + " (search city on Weather page for live sync)";
            if (state.mode === "auto") {
                setActiveSeason(calSeason);
                showStatusToast(state.weatherSourceLabel);
            }
            return;
        }

        fetch("/get-weather?city=" + encodeURIComponent(lastCity))
            .then(function (res) { return res.ok ? res.json() : null; })
            .then(function (data) {
                if (data && !data.error) {
                    applyWeatherData(data, false);
                } else {
                    const calSeason = getCalendarSeason();
                    state.weatherSourceLabel = "Weather unavailable • " + SEASON_META[calSeason].label + " mode";
                    if (state.mode === "auto") {
                        setActiveSeason(calSeason);
                    }
                }
            })
            .catch(function () {
                const calSeason = getCalendarSeason();
                state.weatherSourceLabel = "Weather unavailable • " + SEASON_META[calSeason].label + " mode";
                if (state.mode === "auto") {
                    setActiveSeason(calSeason);
                }
            });
    }

    /* ---------- Optional Web Audio Rain Ambience (Never Autoplays) ---------- */
    function startRainAudio() {
        try {
            const AudioCtx = window.AudioContext || window.webkitAudioContext;
            if (!AudioCtx) return false;

            if (!state.audioCtx) {
                const actx = new AudioCtx();
                const bufferSize = actx.sampleRate * 3;
                const noiseBuffer = actx.createBuffer(1, bufferSize, actx.sampleRate);
                const output = noiseBuffer.getChannelData(0);

                let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
                for (let i = 0; i < bufferSize; i++) {
                    const white = Math.random() * 2 - 1;
                    b0 = 0.99886 * b0 + white * 0.0555179;
                    b1 = 0.99332 * b1 + white * 0.0750759;
                    b2 = 0.96900 * b2 + white * 0.1538520;
                    b3 = 0.86650 * b3 + white * 0.3104856;
                    b4 = 0.55000 * b4 + white * 0.5329522;
                    b5 = -0.7616 * b5 - white * 0.0168980;
                    output[i] = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.045;
                    b6 = white * 0.115926;
                }

                const source = actx.createBufferSource();
                source.buffer = noiseBuffer;
                source.loop = true;

                const lowpass = actx.createBiquadFilter();
                lowpass.type = "lowpass";
                lowpass.frequency.value = 1350;

                const highpass = actx.createBiquadFilter();
                highpass.type = "highpass";
                highpass.frequency.value = 260;

                const gain = actx.createGain();
                gain.gain.value = 0.0001;

                source.connect(highpass);
                highpass.connect(lowpass);
                lowpass.connect(gain);
                gain.connect(actx.destination);
                source.start(0);

                state.audioCtx = actx;
                state.audioGain = gain;
                state.audioNodes = [source, highpass, lowpass, gain];
            }

            if (state.audioCtx.state === "suspended") {
                state.audioCtx.resume();
            }

            const now = state.audioCtx.currentTime;
            state.audioGain.gain.cancelScheduledValues(now);
            state.audioGain.gain.setValueAtTime(Math.max(state.audioGain.gain.value, 0.0001), now);
            state.audioGain.gain.exponentialRampToValueAtTime(0.32, now + 0.8);
            state.rainSoundEnabled = true;
            updateControlUI();
            return true;
        } catch (_) {
            state.rainSoundEnabled = false;
            updateControlUI();
            return false;
        }
    }

    function stopRainAudio() {
        state.rainSoundEnabled = false;
        if (state.audioCtx && state.audioGain) {
            try {
                const now = state.audioCtx.currentTime;
                state.audioGain.gain.cancelScheduledValues(now);
                state.audioGain.gain.setValueAtTime(Math.max(state.audioGain.gain.value, 0.0001), now);
                state.audioGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.35);
                const actx = state.audioCtx;
                window.setTimeout(function () {
                    if (!state.rainSoundEnabled && actx.state === "running") {
                        actx.suspend().catch(function () {});
                    }
                }, 420);
            } catch (_) {}
        }
        updateControlUI();
    }

    function toggleRainAudio() {
        if (state.activeSeason !== "rainy") return;
        if (state.rainSoundEnabled) stopRainAudio();
        else startRainAudio();
    }

    /* ---------- DOM Creation ---------- */
    function buildDOM() {
        rootEl = document.createElement("div");
        rootEl.id = "season-fx-root";
        rootEl.setAttribute("aria-hidden", "true");
        rootEl.setAttribute("data-season", "default");

        rootEl.innerHTML = [
            '<div class="sfa-layer sfa-layer-rainy">',
            '  <div class="sfa-cloud-bank sfa-cloud-bank-a"></div>',
            '  <div class="sfa-cloud-bank sfa-cloud-bank-b"></div>',
            '  <div class="sfa-lightning-flash"></div>',
            '</div>',
            '<div class="sfa-layer sfa-layer-winter">',
            '  <div class="sfa-winter-mist"></div>',
            '</div>',
            '<div class="sfa-layer sfa-layer-summer">',
            '  <div class="sfa-sun-orb"></div>',
            '  <div class="sfa-sun-rays"></div>',
            '  <div class="sfa-sun-rays-corner"></div>',
            '  <div class="sfa-heat-shimmer"></div>',
            '</div>',
            '<div class="sfa-layer sfa-layer-autumn"></div>',
            '<div class="sfa-layer sfa-layer-spring"></div>',
            '<canvas id="season-fx-canvas"></canvas>'
        ].join("\n");

        document.body.appendChild(rootEl);
        canvasEl = rootEl.querySelector("#season-fx-canvas");
        flashEl = rootEl.querySelector(".sfa-lightning-flash");
        ctx = canvasEl ? canvasEl.getContext("2d") : null;

        buildControlDock();
    }

    function buildControlDock() {
        controlEl = document.createElement("div");
        controlEl.id = "sfa-season-control";
        controlEl.setAttribute("role", "group");
        controlEl.setAttribute("aria-label", "Background season switcher");

        VALID_MODES.forEach(function (modeKey) {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "sfa-dock-btn";
            btn.setAttribute("data-mode", modeKey);
            btn.setAttribute("title", "Switch to " + SEASON_META[modeKey].label + " background");

            const iconSpan = document.createElement("span");
            iconSpan.textContent = SEASON_META[modeKey].icon;

            const labelSpan = document.createElement("span");
            labelSpan.className = "sfa-btn-label";
            labelSpan.textContent = SEASON_META[modeKey].label;

            btn.appendChild(iconSpan);
            btn.appendChild(labelSpan);

            btn.addEventListener("click", function () {
                setMode(modeKey);
            });

            controlEl.appendChild(btn);
            modeButtons[modeKey] = btn;
        });

        const divider = document.createElement("span");
        divider.className = "sfa-dock-divider";
        divider.hidden = true;
        controlEl.appendChild(divider);

        audioBtnEl = document.createElement("button");
        audioBtnEl.type = "button";
        audioBtnEl.className = "sfa-audio-btn";
        audioBtnEl.hidden = true;
        audioBtnEl.setAttribute("aria-label", "Toggle gentle rain ambience");
        audioBtnEl.setAttribute("title", "Toggle gentle rain sound (muted by default)");
        audioBtnEl.textContent = "🔇 Rain Sound";
        audioBtnEl.addEventListener("click", function () {
            toggleRainAudio();
        });
        controlEl.appendChild(audioBtnEl);
        controlEl._divider = divider;

        statusEl = document.createElement("div");
        statusEl.id = "sfa-season-status";
        statusEl.setAttribute("aria-live", "polite");

        document.body.appendChild(statusEl);
        document.body.appendChild(controlEl);
    }

    function updateControlUI() {
        if (!controlEl) return;

        VALID_MODES.forEach(function (k) {
            const btn = modeButtons[k];
            if (!btn) return;
            const selected = state.mode === k;
            btn.classList.toggle("sfa-selected", selected);
            btn.setAttribute("aria-pressed", String(selected));
        });

        if (audioBtnEl) {
            const showAudio = state.activeSeason === "rainy";
            audioBtnEl.hidden = !showAudio;
            if (controlEl._divider) controlEl._divider.hidden = !showAudio;
            audioBtnEl.classList.toggle("sfa-sound-on", showAudio && state.rainSoundEnabled);
            audioBtnEl.textContent = state.rainSoundEnabled ? "🔊 Sound On" : "🔇 Rain Sound";
            audioBtnEl.setAttribute("aria-pressed", String(state.rainSoundEnabled));
        }
    }

    /* ---------- Canvas Sizing ---------- */
    function resizeCanvas() {
        if (!canvasEl || !ctx) return;
        state.dpr = Math.min(window.devicePixelRatio || 1, 2);
        state.width = window.innerWidth;
        state.height = window.innerHeight;
        canvasEl.width = Math.round(state.width * state.dpr);
        canvasEl.height = Math.round(state.height * state.dpr);
        ctx.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);

        initSnowProfile();
        if (state.activeSeason !== "default") {
            const target = getTargetCount(state.activeSeason);
            if (Math.abs(state.particles.length - target) > 8) {
                spawnParticles(state.activeSeason);
            }
        }
    }

    function initSnowProfile() {
        const bins = 24;
        state.snowProfile = [];
        for (let i = 0; i <= bins; i++) {
            const wave =
                Math.sin((i / bins) * Math.PI * 2.2) * 0.25 +
                Math.cos((i / bins) * Math.PI * 4.5 + 0.9) * 0.14;
            state.snowProfile.push(0.88 + wave);
        }
    }

    /* ---------- Particle Factories ---------- */
    function createRaindrop(randomY) {
        const depth = Math.random();
        return {
            x: rand(-state.width * 0.15, state.width * 1.15),
            y: randomY ? rand(-state.height, state.height) : rand(-90, -10),
            len: 14 + depth * 26,
            speed: 480 + depth * 520,
            drift: 52 + depth * 60,
            width: 0.9 + depth * 1.35,
            alpha: 0.34 + depth * 0.50
        };
    }

    function createSnowflake(randomY) {
        const depth = Math.random();
        const isCrystal = depth > 0.72;
        return {
            x: rand(0, state.width),
            y: randomY ? rand(-20, state.height) : rand(-30, -6),
            r: isCrystal ? rand(4.5, 7.5) : rand(1.6, 4.4),
            speed: 28 + depth * 58,
            swayAmp: rand(14, 38),
            swayFreq: rand(0.5, 1.4),
            phase: rand(0, Math.PI * 2),
            rot: rand(0, Math.PI * 2),
            rotSpeed: rand(-0.7, 0.7),
            alpha: 0.52 + depth * 0.44,
            isCrystal: isCrystal
        };
    }

    function createSunMote(randomY) {
        return {
            x: rand(0, state.width),
            y: randomY ? rand(0, state.height) : state.height + rand(6, 30),
            r: rand(1.8, 4.4),
            vx: rand(6, 20),
            vy: rand(-20, -8),
            phase: rand(0, Math.PI * 2),
            alpha: rand(0.28, 0.62)
        };
    }

    function createAutumnLeaf(randomY) {
        const depth = Math.random();
        return {
            x: rand(-20, state.width + 20),
            y: randomY ? rand(-40, state.height) : rand(-60, -12),
            size: rand(11, 21) * (0.78 + depth * 0.48),
            speed: 44 + depth * 54,
            vx: rand(16, 38),
            swayAmp: rand(24, 58),
            swayFreq: rand(0.7, 1.5),
            phase: rand(0, Math.PI * 2),
            rot: rand(0, Math.PI * 2),
            rotSpeed: rand(-2.0, 2.0),
            flip: rand(0, Math.PI * 2),
            flipSpeed: rand(1.3, 2.9),
            color: AUTUMN_COLORS[Math.floor(Math.random() * AUTUMN_COLORS.length)],
            shape: Math.random() > 0.42 ? "maple" : "oval",
            alpha: 0.78 + depth * 0.22
        };
    }

    function createSpringPetal(randomY) {
        const depth = Math.random();
        return {
            x: rand(-40, state.width + 20),
            y: randomY ? rand(-20, state.height) : rand(-40, -10),
            size: rand(7.5, 14) * (0.8 + depth * 0.48),
            speed: 24 + depth * 36,
            vx: rand(18, 44),
            swayAmp: rand(20, 46),
            swayFreq: rand(0.6, 1.3),
            phase: rand(0, Math.PI * 2),
            rot: rand(0, Math.PI * 2),
            rotSpeed: rand(-1.4, 1.4),
            flip: rand(0, Math.PI * 2),
            flipSpeed: rand(1.0, 2.2),
            color: SPRING_COLORS[Math.floor(Math.random() * SPRING_COLORS.length)],
            alpha: 0.68 + depth * 0.30
        };
    }

    function spawnParticles(season) {
        state.particles = [];
        state.splashes = [];
        const count = getTargetCount(season);
        for (let i = 0; i < count; i++) {
            if (season === "rainy") state.particles.push(createRaindrop(true));
            else if (season === "winter") state.particles.push(createSnowflake(true));
            else if (season === "summer") state.particles.push(createSunMote(true));
            else if (season === "autumn") state.particles.push(createAutumnLeaf(true));
            else if (season === "spring") state.particles.push(createSpringPetal(true));
        }
    }

    /* ---------- Lightning Scheduler (Rainy Only) ---------- */
    function clearLightningTimer() {
        if (state.lightningTimer) {
            window.clearTimeout(state.lightningTimer);
            state.lightningTimer = null;
        }
        state.bolt = null;
        if (flashEl) {
            flashEl.classList.remove("sfa-flash-on", "sfa-flash-soft");
        }
    }

    function generateBoltPath() {
        const startX = rand(state.width * 0.16, state.width * 0.84);
        const segments = [{ x: startX, y: 0 }];
        const branches = [];
        let cx = startX;
        let cy = 0;
        const maxH = state.height * rand(0.36, 0.56);

        while (cy < maxH) {
            cx += rand(-32, 32);
            cy += rand(24, 46);
            segments.push({ x: cx, y: cy });

            if (Math.random() < 0.32 && segments.length > 2) {
                const bPts = [{ x: cx, y: cy }];
                let bx = cx;
                let by = cy;
                const dir = Math.random() < 0.5 ? -1 : 1;
                for (let s = 0; s < 3; s++) {
                    bx += dir * rand(14, 30);
                    by += rand(16, 32);
                    bPts.push({ x: bx, y: by });
                }
                branches.push(bPts);
            }
        }
        return { main: segments, branches: branches, alpha: 0.95 };
    }

    function triggerLightning() {
        if (state.activeSeason !== "rainy" || state.reducedMotion || document.hidden) return;
        if (!flashEl) return;

        state.bolt = generateBoltPath();
        flashEl.classList.add("sfa-flash-on");

        window.setTimeout(function () {
            flashEl.classList.remove("sfa-flash-on");
            if (state.bolt) state.bolt.alpha = 0.28;
        }, 100);

        window.setTimeout(function () {
            if (state.activeSeason !== "rainy") return;
            flashEl.classList.add("sfa-flash-soft");
            if (state.bolt) state.bolt.alpha = 0.72;
        }, 180);

        window.setTimeout(function () {
            flashEl.classList.remove("sfa-flash-soft");
            state.bolt = null;
        }, 350);

        scheduleLightning();
    }

    function scheduleLightning(initialFast) {
        clearLightningTimer();
        if (state.activeSeason !== "rainy" || state.reducedMotion) return;
        const delay = initialFast ? rand(2200, 3800) : rand(6500, 13000);
        state.lightningTimer = window.setTimeout(triggerLightning, delay);
    }

    /* ---------- Drawing Helpers ---------- */
    function drawBolt() {
        if (!state.bolt || !ctx) return;
        ctx.save();
        ctx.strokeStyle = "rgba(236, 246, 255, " + state.bolt.alpha.toFixed(2) + ")";
        ctx.shadowColor = "rgba(182, 222, 255, 0.95)";
        ctx.shadowBlur = 18;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";

        ctx.lineWidth = 2.6;
        ctx.beginPath();
        state.bolt.main.forEach(function (pt, idx) {
            if (idx === 0) ctx.moveTo(pt.x, pt.y);
            else ctx.lineTo(pt.x, pt.y);
        });
        ctx.stroke();

        ctx.lineWidth = 1.3;
        state.bolt.branches.forEach(function (branch) {
            ctx.beginPath();
            branch.forEach(function (pt, idx) {
                if (idx === 0) ctx.moveTo(pt.x, pt.y);
                else ctx.lineTo(pt.x, pt.y);
            });
            ctx.stroke();
        });
        ctx.restore();
    }

    function drawSnowflakeCrystal(r) {
        ctx.beginPath();
        for (let i = 0; i < 6; i++) {
            const angle = (i * Math.PI) / 3;
            const x = Math.cos(angle) * r;
            const y = Math.sin(angle) * r;
            ctx.moveTo(0, 0);
            ctx.lineTo(x, y);

            const bx = Math.cos(angle) * r * 0.58;
            const by = Math.sin(angle) * r * 0.58;
            ctx.moveTo(bx, by);
            ctx.lineTo(bx + Math.cos(angle - 0.55) * r * 0.34, by + Math.sin(angle - 0.55) * r * 0.34);
            ctx.moveTo(bx, by);
            ctx.lineTo(bx + Math.cos(angle + 0.55) * r * 0.34, by + Math.sin(angle + 0.55) * r * 0.34);
        }
        ctx.stroke();
    }

    function drawSnowAccumulation() {
        if (!ctx || state.snowLevel <= 0.1 || state.snowProfile.length === 0) return;
        const bins = state.snowProfile.length - 1;
        const stepX = state.width / bins;
        const h = state.height;

        ctx.save();
        ctx.beginPath();
        ctx.moveTo(0, h);
        for (let i = 0; i <= bins; i++) {
            const x = i * stepX;
            const y = h - state.snowLevel * state.snowProfile[i];
            if (i === 0) {
                ctx.lineTo(x, y);
            } else {
                const prevX = (i - 1) * stepX;
                const prevY = h - state.snowLevel * state.snowProfile[i - 1];
                const midX = (prevX + x) * 0.5;
                ctx.quadraticCurveTo(prevX, prevY, midX, (prevY + y) * 0.5);
            }
        }
        ctx.lineTo(state.width, h - state.snowLevel * state.snowProfile[bins]);
        ctx.lineTo(state.width, h);
        ctx.closePath();

        const grad = ctx.createLinearGradient(0, h - state.snowLevel * 1.4, 0, h);
        grad.addColorStop(0, "rgba(250, 253, 255, 0.90)");
        grad.addColorStop(0.55, "rgba(226, 240, 252, 0.82)");
        grad.addColorStop(1, "rgba(196, 224, 248, 0.85)");
        ctx.fillStyle = grad;
        ctx.fill();
        ctx.restore();
    }

    function drawLeafShape(p) {
        const s = p.size;
        ctx.fillStyle = p.color;
        ctx.beginPath();

        if (p.shape === "maple") {
            ctx.moveTo(0, s * 0.72);
            ctx.quadraticCurveTo(-s * 0.25, s * 0.25, -s * 0.92, s * 0.16);
            ctx.quadraticCurveTo(-s * 0.55, -s * 0.1, -s * 0.78, -s * 0.46);
            ctx.quadraticCurveTo(-s * 0.28, -s * 0.35, -s * 0.2, -s * 0.88);
            ctx.quadraticCurveTo(0, -s * 1.0, 0, -s * 1.08);
            ctx.quadraticCurveTo(0, -s * 1.0, s * 0.2, -s * 0.88);
            ctx.quadraticCurveTo(s * 0.28, -s * 0.35, s * 0.78, -s * 0.46);
            ctx.quadraticCurveTo(s * 0.55, -s * 0.1, s * 0.92, s * 0.16);
            ctx.quadraticCurveTo(s * 0.25, s * 0.25, 0, s * 0.72);
        } else {
            ctx.moveTo(0, s * 0.92);
            ctx.bezierCurveTo(-s * 0.78, s * 0.26, -s * 0.68, -s * 0.56, 0, -s * 0.96);
            ctx.bezierCurveTo(s * 0.68, -s * 0.56, s * 0.78, s * 0.26, 0, s * 0.92);
        }
        ctx.closePath();
        ctx.fill();

        ctx.strokeStyle = "rgba(62, 24, 6, 0.42)";
        ctx.lineWidth = Math.max(0.8, s * 0.06);
        ctx.beginPath();
        ctx.moveTo(0, s * 0.94);
        ctx.lineTo(0, -s * 0.62);
        ctx.stroke();
    }

    function drawPetalShape(p) {
        const s = p.size;
        ctx.fillStyle = p.color;
        ctx.beginPath();
        ctx.moveTo(0, s * 0.78);
        ctx.bezierCurveTo(-s * 0.98, s * 0.25, -s * 0.88, -s * 0.82, -s * 0.22, -s * 0.80);
        ctx.quadraticCurveTo(0, -s * 0.48, s * 0.22, -s * 0.80);
        ctx.bezierCurveTo(s * 0.88, -s * 0.82, s * 0.98, s * 0.25, 0, s * 0.78);
        ctx.closePath();
        ctx.fill();
    }

    /* ---------- Frame Renderer ---------- */
    function renderFrame(ts) {
        if (!ctx) return;

        const dt = state.lastFrameTs
            ? Math.min((ts - state.lastFrameTs) / 1000, 0.05)
            : 0.016;
        state.lastFrameTs = ts;
        const t = ts * 0.001;

        ctx.clearRect(0, 0, state.width, state.height);

        const season = state.activeSeason;

        if (season === "rainy") {
            drawBolt();

            ctx.lineCap = "round";
            for (let i = 0; i < state.particles.length; i++) {
                const p = state.particles[i];
                ctx.strokeStyle = "rgba(210, 234, 255, " + p.alpha.toFixed(2) + ")";
                ctx.lineWidth = p.width;
                const dx = (p.drift / p.speed) * p.len;
                ctx.beginPath();
                ctx.moveTo(p.x, p.y);
                ctx.lineTo(p.x + dx, p.y + p.len);
                ctx.stroke();

                p.x += p.drift * dt;
                p.y += p.speed * dt;

                if (p.y > state.height - 6) {
                    if (state.splashes.length < 34 && Math.random() < 0.28) {
                        state.splashes.push({
                            x: p.x,
                            y: state.height - rand(2, 12),
                            r: 1.2,
                            maxR: rand(6, 13),
                            alpha: 0.58
                        });
                    }
                    state.particles[i] = createRaindrop(false);
                }
            }

            for (let s = state.splashes.length - 1; s >= 0; s--) {
                const sp = state.splashes[s];
                ctx.strokeStyle = "rgba(218, 238, 255, " + sp.alpha.toFixed(2) + ")";
                ctx.lineWidth = 1.0;
                ctx.beginPath();
                ctx.ellipse(sp.x, sp.y, sp.r * 1.9, sp.r * 0.6, 0, 0, Math.PI * 2);
                ctx.stroke();

                sp.r += 28 * dt;
                sp.alpha -= 1.4 * dt;
                if (sp.alpha <= 0 || sp.r >= sp.maxR) {
                    state.splashes.splice(s, 1);
                }
            }
        } else if (season === "winter") {
            const maxSnow = state.width < 640 ? 22 : 34;
            if (state.snowLevel < maxSnow) {
                state.snowLevel = Math.min(maxSnow, state.snowLevel + dt * 0.95);
            }

            for (let i = 0; i < state.particles.length; i++) {
                const p = state.particles[i];
                const sway = Math.sin(t * p.swayFreq + p.phase) * p.swayAmp;
                const drawX = p.x + sway;

                if (p.isCrystal) {
                    ctx.save();
                    ctx.translate(drawX, p.y);
                    ctx.rotate(p.rot);
                    ctx.strokeStyle = "rgba(248, 252, 255, " + p.alpha.toFixed(2) + ")";
                    ctx.lineWidth = 1.15;
                    drawSnowflakeCrystal(p.r);
                    ctx.restore();
                    p.rot += p.rotSpeed * dt;
                } else {
                    ctx.beginPath();
                    ctx.arc(drawX, p.y, p.r, 0, Math.PI * 2);
                    ctx.fillStyle = "rgba(248, 252, 255, " + p.alpha.toFixed(2) + ")";
                    ctx.fill();
                }

                p.y += p.speed * dt;
                if (p.y > state.height + 10) {
                    state.particles[i] = createSnowflake(false);
                }
            }

            drawSnowAccumulation();
        } else if (season === "summer") {
            for (let i = 0; i < state.particles.length; i++) {
                const p = state.particles[i];
                const pulse = 0.65 + 0.35 * Math.sin(t * 2.0 + p.phase);
                ctx.beginPath();
                ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
                ctx.fillStyle = "rgba(255, 236, 158, " + (p.alpha * pulse).toFixed(2) + ")";
                ctx.fill();

                p.x += p.vx * dt;
                p.y += p.vy * dt;

                if (p.y < -20 || p.x > state.width + 20) {
                    state.particles[i] = createSunMote(false);
                }
            }
        } else if (season === "autumn") {
            for (let i = 0; i < state.particles.length; i++) {
                const p = state.particles[i];
                const sway = Math.sin(t * p.swayFreq + p.phase) * p.swayAmp;

                ctx.save();
                ctx.globalAlpha = p.alpha;
                ctx.translate(p.x + sway, p.y);
                ctx.rotate(p.rot);
                ctx.scale(Math.max(0.28, Math.abs(Math.cos(p.flip))), 1);
                drawLeafShape(p);
                ctx.restore();

                p.x += p.vx * dt;
                p.y += p.speed * dt;
                p.rot += p.rotSpeed * dt;
                p.flip += p.flipSpeed * dt;

                if (p.x > state.width + 55) p.x = -38;
                if (p.y > state.height + 34) {
                    state.particles[i] = createAutumnLeaf(false);
                }
            }
        } else if (season === "spring") {
            for (let i = 0; i < state.particles.length; i++) {
                const p = state.particles[i];
                const sway = Math.sin(t * p.swayFreq + p.phase) * p.swayAmp;

                ctx.save();
                ctx.globalAlpha = p.alpha;
                ctx.translate(p.x + sway, p.y);
                ctx.rotate(p.rot);
                ctx.scale(Math.max(0.32, Math.abs(Math.cos(p.flip))), 1);
                drawPetalShape(p);
                ctx.restore();

                p.x += p.vx * dt;
                p.y += p.speed * dt;
                p.rot += p.rotSpeed * dt;
                p.flip += p.flipSpeed * dt;

                if (p.x > state.width + 44) p.x = -32;
                if (p.y > state.height + 28) {
                    state.particles[i] = createSpringPetal(false);
                }
            }
        }

        if (state.activeSeason !== "default" && !state.reducedMotion && !document.hidden) {
            state.rafId = window.requestAnimationFrame(renderFrame);
        } else {
            state.rafId = null;
        }
    }

    function startLoop() {
        stopLoop();
        if (state.activeSeason === "default") {
            if (ctx) ctx.clearRect(0, 0, state.width, state.height);
            return;
        }

        if (state.reducedMotion) {
            if (ctx) {
                ctx.clearRect(0, 0, state.width, state.height);
                if (state.activeSeason === "winter") {
                    state.snowLevel = state.width < 640 ? 14 : 20;
                    drawSnowAccumulation();
                }
            }
            return;
        }

        if (document.hidden) return;
        state.lastFrameTs = 0;
        state.rafId = window.requestAnimationFrame(renderFrame);
    }

    function stopLoop() {
        if (state.rafId) {
            window.cancelAnimationFrame(state.rafId);
            state.rafId = null;
        }
    }

    /* ---------- Season Switching ---------- */
    function setActiveSeason(season) {
        const next = SEASON_META[season] && season !== "auto" ? season : "default";
        const changed = next !== state.activeSeason;
        state.activeSeason = next;

        if (rootEl) {
            rootEl.setAttribute("data-season", next);
            rootEl.classList.toggle("sfa-active", next !== "default");
        }

        if (next !== "rainy") {
            clearLightningTimer();
            if (state.rainSoundEnabled) {
                stopRainAudio();
            }
        }

        if (changed) {
            state.snowLevel = next === "winter" ? 12 : 0;
            if (next !== "default") {
                spawnParticles(next);
            } else {
                state.particles = [];
                state.splashes = [];
            }
        }

        if (next === "rainy") {
            scheduleLightning(true);
        }

        startLoop();
        updateControlUI();
    }

    function setMode(mode) {
        const valid = VALID_MODES.indexOf(mode) !== -1 ? mode : "auto";
        state.mode = valid;
        writeLocal(STORAGE_PREF_KEY, valid);

        if (valid === "auto") {
            tryAutoWeatherDetection();
        } else {
            setActiveSeason(valid);
            if (valid === "default") {
                showStatusToast("Default background (animations off)");
            } else {
                showStatusToast(SEASON_META[valid].icon + " " + SEASON_META[valid].label + " season active");
            }
        }
        updateControlUI();
    }

    /* ---------- Initialization ---------- */
    function init() {
        const mq = window.matchMedia
            ? window.matchMedia("(prefers-reduced-motion: reduce)")
            : null;
        state.reducedMotion = mq ? mq.matches : false;

        buildDOM();
        resizeCanvas();

        window.addEventListener("resize", resizeCanvas, { passive: true });
        document.addEventListener("visibilitychange", function () {
            if (document.hidden) {
                stopLoop();
                clearLightningTimer();
            } else if (state.activeSeason !== "default") {
                startLoop();
                if (state.activeSeason === "rainy") scheduleLightning(false);
            }
        });

        if (mq) {
            const onMotionChange = function (e) {
                state.reducedMotion = e.matches;
                if (state.reducedMotion) {
                    clearLightningTimer();
                } else if (state.activeSeason === "rainy") {
                    scheduleLightning(false);
                }
                startLoop();
            };
            if (mq.addEventListener) mq.addEventListener("change", onMotionChange);
            else if (mq.addListener) mq.addListener(onMotionChange);
        }

        window.addEventListener("sfa:weather-update", function (e) {
            if (e && e.detail) {
                applyWeatherData(e.detail, true);
            }
        });

        const savedPref = readLocal(STORAGE_PREF_KEY);
        state.mode = savedPref && VALID_MODES.indexOf(savedPref) !== -1 ? savedPref : "auto";

        if (state.mode === "auto") {
            tryAutoWeatherDetection();
        } else {
            setActiveSeason(state.mode);
        }
        updateControlUI();
    }

    window.SFASeasonalBG = {
        setMode: setMode,
        applyWeatherData: function (data) { applyWeatherData(data, true); },
        getState: function () {
            return {
                mode: state.mode,
                activeSeason: state.activeSeason,
                reducedMotion: state.reducedMotion,
                rainSoundEnabled: state.rainSoundEnabled,
                weatherSourceLabel: state.weatherSourceLabel,
                particleCount: state.particles.length
            };
        }
    };

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", init);
    } else {
        init();
    }
})();
