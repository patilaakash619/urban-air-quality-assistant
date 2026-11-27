(function () {
  "use strict";

  const form = document.getElementById("advisory-form");
  const cityInput = document.getElementById("city-input");
  const cityError = document.getElementById("city-error");
  const quickButtons = Array.from(document.querySelectorAll(".chip-btn"));
  const submitAdviseBtn = document.getElementById("submit-advise-btn");
  const checkAqiBtn = document.getElementById("check-aqi-btn");
  const errorBanner = document.getElementById("error-banner");
  const statusAnnouncer = document.getElementById("status-announcer");

  const measurementSection = document.getElementById("measurement-section");
  const locationSubtitle = document.getElementById("location-subtitle");
  const cacheBadge = document.getElementById("cache-badge");
  const aqiHero = document.getElementById("aqi-hero");
  const aqiValue = document.getElementById("aqi-value");
  const aqiLevelPill = document.getElementById("aqi-level-pill");
  const aqiSummary = document.getElementById("aqi-summary");
  const pm25Value = document.getElementById("pm25-value");
  const pm10Value = document.getElementById("pm10-value");
  const measuredAtValue = document.getElementById("measured-at-value");
  const aqiScale = document.getElementById("aqi-scale");
  const scaleSteps = Array.from(document.querySelectorAll(".scale-step"));

  const advisorySection = document.getElementById("advisory-section");
  const advisoryNotice = document.getElementById("advisory-notice");
  const verdictText = document.getElementById("verdict-text");
  const tablist = document.getElementById("advisory-tablist");
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));
  const toggleAllBtn = document.getElementById("toggle-all-btn");

  const listMap = {
    morning_actions: document.getElementById("list-morning"),
    afternoon_actions: document.getElementById("list-afternoon"),
    evening_actions: document.getElementById("list-evening"),
    indoor_tips: document.getElementById("list-indoor"),
    sustainable_alternatives: document.getElementById("list-sustainable"),
  };

  let showAllMode = false;

  const IMPACT_LABELS = {
    health: "Health Impact",
    emission: "Emission Impact",
    both: "Health & Emission Impact",
  };

  const LEVEL_ICONS = {
    1: "[Good]",
    2: "[Moderate]",
    3: "[Sensitive Risk]",
    4: "[Unhealthy]",
    5: "[Very Unhealthy]",
    6: "[Hazardous]",
  };

  const REQUEST_TIMEOUT_MS = 30000;
  const DEFAULT_ADVISE_LABEL = "Get Personalized Advisory";
  const DEFAULT_AQI_LABEL = "Check Live AQI Only";

  function announce(message) {
    statusAnnouncer.textContent = "";
    window.setTimeout(() => {
      statusAnnouncer.textContent = message;
    }, 50);
  }

  function clearErrors() {
    cityInput.setAttribute("aria-invalid", "false");
    cityError.textContent = "";
    cityError.hidden = true;
    errorBanner.textContent = "";
    errorBanner.hidden = true;
    advisoryNotice.textContent = "";
    advisoryNotice.hidden = true;
  }

  function showCityError(message) {
    cityInput.setAttribute("aria-invalid", "true");
    cityError.textContent = message;
    cityError.hidden = false;
    cityInput.focus();
  }

  function showBannerError(message) {
    errorBanner.textContent = message;
    errorBanner.hidden = false;
    announce("Error: " + message);
  }

  function showNotice(message) {
    advisoryNotice.textContent = message;
    advisoryNotice.hidden = false;
    announce(message);
  }

  function setLoading(isLoading, activeButton) {
    submitAdviseBtn.disabled = isLoading;
    checkAqiBtn.disabled = isLoading;
    if (isLoading && activeButton) {
      activeButton.textContent = "Loading...";
    } else {
      submitAdviseBtn.textContent = DEFAULT_ADVISE_LABEL;
      checkAqiBtn.textContent = DEFAULT_AQI_LABEL;
    }
  }

  async function fetchWithTimeout(url, options, timeoutMs) {
    const controller = new AbortController();
    const timeoutId = window.setTimeout(() => controller.abort(), timeoutMs);
    try {
      const fetchOptions = Object.assign({}, options || {}, { signal: controller.signal });
      return await fetch(url, fetchOptions);
    } finally {
      window.clearTimeout(timeoutId);
    }
  }

  function readFormPayload() {
    const city = cityInput.value.trim();
    if (city.length < 2) {
      showCityError("Please enter an Indian city name (at least 2 characters).");
      return null;
    }
    return {
      city: city,
      profile: {
        kids: document.getElementById("kids-checkbox").checked,
        seniors: document.getElementById("seniors-checkbox").checked,
        respiratory_condition: document.getElementById("respiratory-checkbox").checked,
        commute_mode: document.getElementById("commute-select").value,
        purifier: document.getElementById("purifier-checkbox").checked,
      },
    };
  }

  function renderMeasurements(location, aq, cache) {
    const stateStr = location.state ? ", " + location.state : "";
    locationSubtitle.textContent =
      location.city +
      stateStr +
      " (" +
      location.latitude.toFixed(3) +
      "° N, " +
      location.longitude.toFixed(3) +
      "° E)";

    cacheBadge.textContent = cache.cached
      ? "Cached AQI (expires in " + cache.expires_in_seconds + "s)"
      : "Live AQI (cached for " + Math.round(cache.ttl_seconds / 60) + " min)";

    aqiHero.setAttribute("data-level", String(aq.aqi_level_number));
    aqiValue.textContent = String(aq.aqi);
    const iconTag = LEVEL_ICONS[aq.aqi_level_number] || "";
    aqiLevelPill.textContent =
      "Level " + aq.aqi_level_number + " — " + aq.aqi_level_label + " " + iconTag;
    aqiSummary.textContent = aq.aqi_level_summary;

    pm25Value.textContent = aq.pm2_5 + " " + aq.pm2_5_unit;
    pm10Value.textContent = aq.pm10 + " " + aq.pm10_unit;
    measuredAtValue.textContent = aq.measured_at + " (" + location.timezone + ")";

    aqiScale.setAttribute(
      "aria-label",
      "US AQI Level " + aq.aqi_level_number + " of 6: " + aq.aqi_level_label
    );
    scaleSteps.forEach((step) => {
      const isCurrent = Number(step.dataset.level) === aq.aqi_level_number;
      step.classList.toggle("active", isCurrent);
      if (isCurrent) {
        step.setAttribute("aria-current", "step");
      } else {
        step.removeAttribute("aria-current");
      }
    });

    measurementSection.hidden = false;
  }

  function renderActionList(ulElement, items) {
    ulElement.innerHTML = "";
    items.forEach((item) => {
      const li = document.createElement("li");
      li.className = "action-card";

      const header = document.createElement("div");
      header.className = "action-header";

      const title = document.createElement("p");
      title.className = "action-title";
      title.textContent = item.action;

      const badge = document.createElement("span");
      badge.className = "impact-badge";
      badge.textContent = IMPACT_LABELS[item.impact_type] || item.impact_type;

      header.appendChild(title);
      header.appendChild(badge);

      const why = document.createElement("p");
      why.className = "action-why";
      const strong = document.createElement("strong");
      strong.textContent = "Why: ";
      why.appendChild(strong);
      why.appendChild(document.createTextNode(item.why));

      li.appendChild(header);
      li.appendChild(why);
      ulElement.appendChild(li);
    });
  }

  function renderAdvisory(advisory, notice) {
    if (notice) {
      advisoryNotice.textContent = notice;
      advisoryNotice.hidden = false;
    } else {
      advisoryNotice.textContent = "";
      advisoryNotice.hidden = true;
    }
    verdictText.textContent = advisory.verdict;
    renderActionList(listMap.morning_actions, advisory.morning_actions);
    renderActionList(listMap.afternoon_actions, advisory.afternoon_actions);
    renderActionList(listMap.evening_actions, advisory.evening_actions);
    renderActionList(listMap.indoor_tips, advisory.indoor_tips);
    renderActionList(listMap.sustainable_alternatives, advisory.sustainable_alternatives);
    advisorySection.hidden = false;
  }

  function activateTab(targetTab, moveFocus) {
    tabs.forEach((tab) => {
      const selected = tab === targetTab;
      tab.setAttribute("aria-selected", selected ? "true" : "false");
      tab.setAttribute("tabindex", selected ? "0" : "-1");
      const panel = document.getElementById(tab.getAttribute("aria-controls"));
      if (panel && !showAllMode) {
        panel.hidden = !selected;
      }
    });
    if (moveFocus) {
      targetTab.focus();
    }
  }

  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => {
      if (showAllMode) {
        showAllMode = false;
        toggleAllBtn.setAttribute("aria-pressed", "false");
        toggleAllBtn.textContent = "Show All Sections";
        tablist.hidden = false;
      }
      activateTab(tab, false);
    });

    tab.addEventListener("keydown", (event) => {
      let nextIndex = null;
      if (event.key === "ArrowRight") {
        nextIndex = (index + 1) % tabs.length;
      } else if (event.key === "ArrowLeft") {
        nextIndex = (index - 1 + tabs.length) % tabs.length;
      } else if (event.key === "Home") {
        nextIndex = 0;
      } else if (event.key === "End") {
        nextIndex = tabs.length - 1;
      }
      if (nextIndex !== null) {
        event.preventDefault();
        activateTab(tabs[nextIndex], true);
      }
    });
  });

  toggleAllBtn.addEventListener("click", () => {
    showAllMode = !showAllMode;
    toggleAllBtn.setAttribute("aria-pressed", showAllMode ? "true" : "false");
    toggleAllBtn.textContent = showAllMode ? "Use Tabbed View" : "Show All Sections";
    tablist.hidden = showAllMode;

    if (showAllMode) {
      panels.forEach((panel) => {
        panel.hidden = false;
      });
    } else {
      const active = tabs.find((t) => t.getAttribute("aria-selected") === "true") || tabs[0];
      activateTab(active, false);
    }
  });

  quickButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const chosen = btn.dataset.city || "";
      cityInput.value = chosen;
      quickButtons.forEach((other) => {
        other.setAttribute("aria-pressed", other === btn ? "true" : "false");
      });
      clearErrors();
      cityInput.focus();
    });
  });

  cityInput.addEventListener("input", () => {
    const val = cityInput.value.trim().toLowerCase();
    quickButtons.forEach((btn) => {
      btn.setAttribute("aria-pressed", (btn.dataset.city || "").toLowerCase() === val ? "true" : "false");
    });
  });

  async function extractErrorDetail(response) {
    try {
      const data = await response.json();
      if (typeof data.detail === "string") {
        return data.detail;
      }
      if (Array.isArray(data.detail) && data.detail.length > 0) {
        return data.detail.map((item) => item.msg || JSON.stringify(item)).join("; ");
      }
    } catch (_) {
      // ignore non-JSON body
    }
    return "Request failed with HTTP " + response.status + ".";
  }

  checkAqiBtn.addEventListener("click", async () => {
    clearErrors();
    const payload = readFormPayload();
    if (!payload) {
      return;
    }
    setLoading(true, checkAqiBtn);
    announce("Fetching live air quality measurements for " + payload.city + ".");

    try {
      const response = await fetchWithTimeout(
        "/api/air-quality?city=" + encodeURIComponent(payload.city),
        {},
        REQUEST_TIMEOUT_MS
      );
      if (!response.ok) {
        const detail = await extractErrorDetail(response);
        showBannerError(detail);
        return;
      }
      const data = await response.json();
      renderMeasurements(data.location, data.air_quality, data.cache);
      advisorySection.hidden = true;
      announce(
        "Loaded measured air quality for " +
          data.location.city +
          ": US AQI " +
          data.air_quality.aqi +
          ", " +
          data.air_quality.aqi_level_label +
          "."
      );
    } catch (err) {
      if (err && err.name === "AbortError") {
        showNotice("The air quality request timed out after 30 seconds. Please try again.");
      } else {
        showNotice("Network error while contacting the Urban Air Quality Assistant. Please try again.");
      }
    } finally {
      setLoading(false);
    }
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    clearErrors();
    const payload = readFormPayload();
    if (!payload) {
      return;
    }

    setLoading(true, submitAdviseBtn);
    announce("Fetching live AQI and generating personalized advisory for " + payload.city + ".");

    try {
      const response = await fetchWithTimeout(
        "/api/advise",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        },
        REQUEST_TIMEOUT_MS
      );
      if (!response.ok) {
        const detail = await extractErrorDetail(response);
        showBannerError(detail);
        return;
      }
      const data = await response.json();
      renderMeasurements(data.location, data.air_quality, data.cache);
      renderAdvisory(data.advisory, data.notice);
      const noticeSuffix = data.notice ? " " + data.notice + "." : "";
      announce(
        "Advisory ready for " +
          data.location.city +
          ". US AQI is " +
          data.air_quality.aqi +
          ", " +
          data.air_quality.aqi_level_label +
          "." +
          noticeSuffix
      );
    } catch (err) {
      if (err && err.name === "AbortError") {
        showNotice("The advisory request timed out after 30 seconds. Please try again.");
      } else {
        showNotice("Network error while generating your air quality advisory. Please try again.");
      }
    } finally {
      setLoading(false);
    }
  });
})();
