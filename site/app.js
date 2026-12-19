/* MiBot & ATIC Static Portal — Live Status, Theme Toggle, Copy & Docs Search */

(function () {
  "use strict";

  var API_BASE = "https://mibot-atic-server.onrender.com";
  var THEME_KEY = "mibot-portal-theme";

  function initTheme() {
    var root = document.documentElement;
    var saved = localStorage.getItem(THEME_KEY);
    if (saved === "light" || saved === "dark") {
      root.setAttribute("data-theme", saved);
    }

    var toggle = document.getElementById("theme-toggle");
    if (!toggle) return;

    function updateLabel() {
      var current = root.getAttribute("data-theme");
      var isDark = current === "dark" || (!current && window.matchMedia("(prefers-color-scheme: dark)").matches);
      toggle.setAttribute("aria-label", isDark ? "Switch to light theme" : "Switch to dark theme");
      toggle.setAttribute("title", isDark ? "Switch to light theme" : "Switch to dark theme");
    }

    updateLabel();
    toggle.addEventListener("click", function () {
      var current = root.getAttribute("data-theme");
      var isDark = current === "dark" || (!current && window.matchMedia("(prefers-color-scheme: dark)").matches);
      var next = isDark ? "light" : "dark";
      root.setAttribute("data-theme", next);
      localStorage.setItem(THEME_KEY, next);
      updateLabel();
    });
  }

  function initMobileNav() {
    var btn = document.getElementById("menu-toggle");
    var nav = document.getElementById("primary-nav");
    if (!btn || !nav) return;

    btn.addEventListener("click", function () {
      var open = nav.classList.toggle("open");
      btn.setAttribute("aria-expanded", String(open));
    });
  }

  function initCopyButtons() {
    var buttons = document.querySelectorAll(".copy-btn");
    buttons.forEach(function (btn) {
      btn.addEventListener("click", function () {
        var targetId = btn.getAttribute("data-copy-target");
        var codeEl = targetId ? document.getElementById(targetId) : null;
        if (!codeEl || !navigator.clipboard) return;
        navigator.clipboard.writeText(codeEl.textContent || "").then(function () {
          var original = btn.textContent;
          btn.textContent = "Copied";
          window.setTimeout(function () {
            btn.textContent = original;
          }, 1600);
        });
      });
    });
  }

  function initDocsSearch() {
    var input = document.getElementById("docs-search");
    if (!input) return;

    var sections = Array.prototype.slice.call(document.querySelectorAll(".doc-section"));
    var emptyNotice = document.getElementById("docs-empty");

    input.addEventListener("input", function () {
      var q = input.value.trim().toLowerCase();
      var visible = 0;
      sections.forEach(function (sec) {
        var match = !q || (sec.textContent || "").toLowerCase().indexOf(q) !== -1;
        sec.classList.toggle("hidden", !match);
        if (match) visible += 1;
      });
      if (emptyNotice) {
        emptyNotice.classList.toggle("hidden", visible > 0);
      }
    });
  }

  function initLiveApiStatus() {
    var badge = document.getElementById("api-status-badge");
    var label = document.getElementById("api-status-text");
    var tradersEl = document.getElementById("metric-traders");
    var recordsEl = document.getElementById("metric-records");
    if (!badge || !label) return;

    var wakeTimer = window.setTimeout(function () {
      badge.className = "status-badge status-waking";
      label.textContent = "Waking API (cold start ~30-50s)...";
    }, 3500);

    var controller = new AbortController();
    var abortTimer = window.setTimeout(function () {
      controller.abort();
    }, 55000);

    fetch(API_BASE + "/health", { signal: controller.signal })
      .then(function (resp) {
        if (!resp.ok) throw new Error("HTTP " + resp.status);
        return resp.json();
      })
      .then(function (health) {
        window.clearTimeout(wakeTimer);
        if (health && health.status === "ok") {
          badge.className = "status-badge status-online";
          label.textContent = "Ingestion API Online";
          return fetch(API_BASE + "/v1/stats", { signal: controller.signal });
        }
        throw new Error("Unhealthy status");
      })
      .then(function (resp) {
        if (!resp || !resp.ok) return null;
        return resp.json();
      })
      .then(function (stats) {
        if (!stats) return;
        if (tradersEl) {
          tradersEl.textContent = String(stats.active_traders || 0);
        }
        if (recordsEl) {
          var byType = stats.by_record_type || {};
          var total = Object.keys(byType).reduce(function (sum, k) {
            return sum + Number(byType[k] || 0);
          }, 0);
          recordsEl.textContent = String(total);
        }
      })
      .catch(function () {
        window.clearTimeout(wakeTimer);
        badge.className = "status-badge status-offline";
        label.textContent = "API Sleeping / Unreachable";
      })
      .finally(function () {
        window.clearTimeout(abortTimer);
      });
  }

  document.addEventListener("DOMContentLoaded", function () {
    initTheme();
    initMobileNav();
    initCopyButtons();
    initDocsSearch();
    initLiveApiStatus();
  });
})();
