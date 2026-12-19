/* ==========================================================================
   PoultryDetect — Frontend Interactivity & Motion Controller
   Zero external dependencies; respects prefers-reduced-motion.
   ========================================================================== */

(function () {
  "use strict";

  const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp", "image/bmp"];
  const MAX_BYTES = 10 * 1024 * 1024;
  const RING_CIRCUMFERENCE = 2 * Math.PI * 38;

  /* ---------- Utilities ---------- */
  function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str == null ? "" : String(str);
    return div.innerHTML;
  }

  function formatDate(iso) {
    if (!iso) return "—";
    try {
      const d = new Date(iso);
      return d.toLocaleString(undefined, {
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
      });
    } catch {
      return iso;
    }
  }

  /* ---------- Toast Notifications ---------- */
  function showToast(message, type) {
    const container = document.getElementById("toast-container");
    if (!container) return;

    const toast = document.createElement("div");
    toast.className = "toast" + (type ? " " + type : "");
    toast.setAttribute("role", "status");
    toast.textContent = message;
    container.appendChild(toast);

    requestAnimationFrame(() => toast.classList.add("show"));
    setTimeout(() => {
      toast.classList.remove("show");
      setTimeout(() => toast.remove(), 320);
    }, 3600);
  }

  /* ---------- Sticky Header ---------- */
  const header = document.querySelector(".site-header");
  if (header) {
    const onScroll = () => header.classList.toggle("scrolled", window.scrollY > 8);
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  /* ---------- Mobile Menu ---------- */
  const menuBtn = document.getElementById("mobile-menu-btn");
  const mobileNav = document.getElementById("mobile-nav");
  if (menuBtn && mobileNav) {
    const closeMenu = () => {
      mobileNav.classList.remove("open");
      menuBtn.setAttribute("aria-expanded", "false");
    };
    menuBtn.addEventListener("click", () => {
      const isOpen = mobileNav.classList.toggle("open");
      menuBtn.setAttribute("aria-expanded", String(isOpen));
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeMenu();
    });
    mobileNav.querySelectorAll("a").forEach((a) => a.addEventListener("click", closeMenu));
  }

  /* ---------- Scroll Reveal Animations ---------- */
  const reveals = document.querySelectorAll(".reveal");
  if (reveals.length) {
    if (prefersReducedMotion || !("IntersectionObserver" in window)) {
      reveals.forEach((el) => el.classList.add("in-view"));
    } else {
      const observer = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting) {
              entry.target.classList.add("in-view");
              observer.unobserve(entry.target);
            }
          });
        },
        { threshold: 0.12, rootMargin: "0px 0px -30px 0px" }
      );
      reveals.forEach((el) => observer.observe(el));
    }
  }

  /* ---------- Animated Counters ---------- */
  function animateCounter(el) {
    const target = parseFloat(el.dataset.countTo);
    if (Number.isNaN(target)) return;
    const suffix = el.dataset.suffix || "";
    const decimals = parseInt(el.dataset.decimals || "0", 10);

    if (prefersReducedMotion) {
      el.textContent = target.toFixed(decimals) + suffix;
      return;
    }

    const duration = 900;
    const start = performance.now();
    function tick(now) {
      const p = Math.min((now - start) / duration, 1);
      const eased = 1 - Math.pow(1 - p, 3);
      el.textContent = (target * eased).toFixed(decimals) + suffix;
      if (p < 1) requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }

  const counters = document.querySelectorAll("[data-count-to]");
  if (counters.length) {
    if ("IntersectionObserver" in window && !prefersReducedMotion) {
      const cObserver = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting) {
              animateCounter(entry.target);
              cObserver.unobserve(entry.target);
            }
          });
        },
        { threshold: 0.35 }
      );
      counters.forEach((c) => cObserver.observe(c));
    } else {
      counters.forEach(animateCounter);
    }
  }

  /* ---------- Image Zoom Modal ---------- */
  const modal = document.getElementById("image-modal");
  const modalImg = document.getElementById("modal-img");
  const modalTitle = document.getElementById("modal-title");
  const modalClose = document.getElementById("modal-close");

  function openModal(src, title) {
    if (!modal || !modalImg) return;
    modalImg.src = src;
    if (modalTitle) modalTitle.textContent = title || "Sample Preview";
    modal.classList.add("open");
    modal.setAttribute("aria-hidden", "false");
  }

  function closeModal() {
    if (!modal) return;
    modal.classList.remove("open");
    modal.setAttribute("aria-hidden", "true");
  }

  if (modal && modalClose) {
    modalClose.addEventListener("click", closeModal);
    modal.addEventListener("click", (e) => {
      if (e.target === modal) closeModal();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && modal.classList.contains("open")) closeModal();
    });
  }

  /* ---------- Smooth Accordions ---------- */
  document.querySelectorAll(".accordion-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const item = btn.closest(".accordion-item");
      const panel = item && item.querySelector(".accordion-panel");
      if (!item || !panel) return;
      const isOpen = item.classList.toggle("open");
      btn.setAttribute("aria-expanded", String(isOpen));
      panel.style.maxHeight = isOpen ? panel.scrollHeight + "px" : "0px";
    });
  });

  /* ---------- Disease Guide Filter ---------- */
  const guideSearch = document.getElementById("guide-search");
  const guideFilter = document.getElementById("guide-filter");
  if (guideSearch || guideFilter) {
    const cards = Array.from(document.querySelectorAll("[data-disease-card]"));
    const applyGuideFilter = () => {
      const q = (guideSearch ? guideSearch.value : "").trim().toLowerCase();
      const sev = (guideFilter ? guideFilter.value : "all").toLowerCase();
      let visible = 0;
      cards.forEach((card) => {
        const text = card.textContent.toLowerCase();
        const level = (card.dataset.severityLevel || "").toLowerCase();
        const matchQ = !q || text.includes(q);
        const matchSev = sev === "all" || level === sev;
        const show = matchQ && matchSev;
        card.style.display = show ? "" : "none";
        if (show) visible += 1;
      });
      const empty = document.getElementById("guide-empty");
      if (empty) empty.style.display = visible === 0 ? "block" : "none";
    };
    if (guideSearch) guideSearch.addEventListener("input", applyGuideFilter);
    if (guideFilter) guideFilter.addEventListener("change", applyGuideFilter);
  }

  /* ---------- Classifier Workspace ---------- */
  const predictForm = document.getElementById("predict-form");
  if (predictForm) {
    const fileInput = document.getElementById("file-input");
    const sampleInput = document.getElementById("sample-file-input");
    const dropzone = document.getElementById("dropzone");
    const previewWrap = document.getElementById("preview-wrap");
    const previewImg = document.getElementById("preview-img");
    const previewName = document.getElementById("preview-name");
    const zoomBtn = document.getElementById("preview-zoom-btn");
    const clearBtn = document.getElementById("preview-clear-btn");
    const analyzeBtn = document.getElementById("analyze-btn");
    const resetBtn = document.getElementById("reset-btn");
    const emptyState = document.getElementById("result-empty");
    const skeletonWrap = document.getElementById("result-skeleton");
    const resultPanel = document.getElementById("result-panel");
    const resultError = document.getElementById("result-error");
    const sampleTiles = document.querySelectorAll(".sample-tile");

    let currentResult = window.__INITIAL_RESULT__ || null;
    let currentPreviewUrl = "";

    function showError(msg) {
      if (resultError) {
        resultError.style.display = msg ? "flex" : "none";
        const text = resultError.querySelector(".alert-text");
        if (text) text.textContent = msg || "";
      }
    }

    function clearSelection() {
      if (fileInput) fileInput.value = "";
      if (sampleInput) sampleInput.value = "";
      if (previewWrap) previewWrap.classList.remove("visible", "scanning");
      if (previewImg) previewImg.src = "";
      currentPreviewUrl = "";
      sampleTiles.forEach((t) => t.classList.remove("selected"));
      showError("");
    }

    function setPreview(url, name) {
      currentPreviewUrl = url;
      if (previewImg) previewImg.src = url;
      if (previewName) previewName.textContent = name || "Selected image";
      if (previewWrap) previewWrap.classList.add("visible");
      showError("");
    }

    function validateFile(file) {
      if (!file) return "Please choose an image file.";
      if (file.size > MAX_BYTES) return "File exceeds the 10 MB upload limit.";
      const extOk = /\.(jpe?g|png|webp|bmp)$/i.test(file.name);
      if (!ALLOWED_TYPES.includes(file.type) && !extOk) {
        return "Unsupported file format. Please upload JPG, PNG, WebP, or BMP.";
      }
      return null;
    }

    function handleSelectedFile(file) {
      const err = validateFile(file);
      if (err) {
        showError(err);
        showToast(err, "error");
        clearSelection();
        return;
      }
      if (sampleInput) sampleInput.value = "";
      sampleTiles.forEach((t) => t.classList.remove("selected"));
      const reader = new FileReader();
      reader.onload = (e) => setPreview(e.target.result, file.name);
      reader.readAsDataURL(file);
    }

    if (dropzone && fileInput) {
      dropzone.addEventListener("click", () => fileInput.click());
      dropzone.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          fileInput.click();
        }
      });

      ["dragenter", "dragover"].forEach((evt) => {
        dropzone.addEventListener(evt, (e) => {
          e.preventDefault();
          dropzone.classList.add("dragover");
        });
      });

      ["dragleave", "drop"].forEach((evt) => {
        dropzone.addEventListener(evt, (e) => {
          e.preventDefault();
          dropzone.classList.remove("dragover");
        });
      });

      dropzone.addEventListener("drop", (e) => {
        const files = e.dataTransfer && e.dataTransfer.files;
        if (files && files.length > 0) {
          const dt = new DataTransfer();
          dt.items.add(files[0]);
          fileInput.files = dt.files;
          handleSelectedFile(files[0]);
        }
      });

      fileInput.addEventListener("change", () => {
        if (fileInput.files && fileInput.files[0]) {
          handleSelectedFile(fileInput.files[0]);
        }
      });
    }

    sampleTiles.forEach((tile) => {
      tile.addEventListener("click", () => {
        const fname = tile.dataset.filename;
        const url = tile.dataset.url;
        const title = tile.dataset.title || fname;
        if (!fname || !url) return;
        if (fileInput) fileInput.value = "";
        if (sampleInput) sampleInput.value = fname;
        sampleTiles.forEach((t) => t.classList.remove("selected"));
        tile.classList.add("selected");
        setPreview(url, title + " (" + fname + ")");
        showToast("Sample loaded. Click Analyze Image to run.", "success");
      });
    });

    if (zoomBtn) {
      zoomBtn.addEventListener("click", () => {
        if (currentPreviewUrl) {
          openModal(currentPreviewUrl, previewName ? previewName.textContent : "Image Preview");
        }
      });
    }
    if (clearBtn) clearBtn.addEventListener("click", clearSelection);
    if (resetBtn) {
      resetBtn.addEventListener("click", () => {
        clearSelection();
        if (resultPanel) resultPanel.classList.remove("visible");
        if (emptyState) emptyState.style.display = "block";
        currentResult = null;
      });
    }

    function renderResult(data) {
      currentResult = data;
      if (emptyState) emptyState.style.display = "none";
      if (skeletonWrap) skeletonWrap.classList.remove("visible");
      if (!resultPanel) return;

      const level = data.severity_level || "success";
      const badgeEl = document.getElementById("res-badge");
      if (badgeEl) {
        badgeEl.className = "badge badge-" + level;
        badgeEl.textContent = data.severity || "Result";
      }

      const diseaseEl = document.getElementById("res-disease");
      if (diseaseEl) diseaseEl.textContent = data.predicted_class;

      const titleEl = document.getElementById("res-subtitle");
      if (titleEl) titleEl.textContent = data.short_title || "";

      const treatmentEl = document.getElementById("res-treatment");
      if (treatmentEl) treatmentEl.textContent = data.treatment || "";

      const latencyEl = document.getElementById("res-meta");
      if (latencyEl) {
        const msText = data.inference_ms != null ? `${data.inference_ms} ms` : "—";
        latencyEl.textContent = `Inference: ${msText} · ${data.filename || "sample"}`;
      }

      // Animate SVG ring
      const ringEl = document.getElementById("res-ring");
      const ringPct = document.getElementById("res-ring-pct");
      const pct = Math.max(0, Math.min(100, Number(data.confidence) || 0));
      if (ringEl) {
        ringEl.setAttribute("class", "ring-progress " + level);
        ringEl.style.strokeDasharray = String(RING_CIRCUMFERENCE);
        ringEl.style.strokeDashoffset = String(RING_CIRCUMFERENCE);
        requestAnimationFrame(() => {
          const offset = RING_CIRCUMFERENCE - (pct / 100) * RING_CIRCUMFERENCE;
          ringEl.style.strokeDashoffset = String(offset);
        });
      }
      if (ringPct) ringPct.textContent = pct.toFixed(1) + "%";

      // Probability bars
      const probList = document.getElementById("res-probs");
      if (probList && Array.isArray(data.probabilities)) {
        probList.innerHTML = data.probabilities
          .map(
            (p) => `
            <div class="prob-item ${p.is_top ? "is-top" : ""}">
              <div class="prob-item-head">
                <span>${escapeHtml(p.label)}</span>
                <span>${Number(p.probability).toFixed(2)}%</span>
              </div>
              <div class="prob-track">
                <div class="prob-fill ${escapeHtml(p.severity_level || "")}" data-target="${Number(p.probability)}"></div>
              </div>
            </div>`
          )
          .join("");
        requestAnimationFrame(() => {
          probList.querySelectorAll(".prob-fill").forEach((bar, idx) => {
            setTimeout(() => {
              bar.style.width = (bar.dataset.target || 0) + "%";
            }, prefersReducedMotion ? 0 : idx * 65);
          });
        });
      }

      // Immediate actions list
      const actionsEl = document.getElementById("res-actions");
      if (actionsEl && Array.isArray(data.immediate_actions)) {
        actionsEl.innerHTML = data.immediate_actions.map((a) => `<li>${escapeHtml(a)}</li>`).join("");
      }

      resultPanel.classList.add("visible");
    }

    // Animate initial server-rendered result if present
    if (currentResult) {
      renderResult(currentResult);
    }

    // Download JSON report button
    const downloadBtn = document.getElementById("download-report-btn");
    if (downloadBtn) {
      downloadBtn.addEventListener("click", () => {
        if (!currentResult) {
          showToast("Run a prediction first to export a report.", "warning");
          return;
        }
        const blob = new Blob([JSON.stringify(currentResult, null, 2)], {
          type: "application/json",
        });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `poultrydetect-${(currentResult.predicted_class || "report").toLowerCase()}-${currentResult.id || "scan"}.json`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
        showToast("Diagnostic JSON report downloaded.", "success");
      });
    }

    // Print button
    const printBtn = document.getElementById("print-report-btn");
    if (printBtn) {
      printBtn.addEventListener("click", () => window.print());
    }

    // Submit handler (async API with clean loading state)
    predictForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const hasFile = fileInput && fileInput.files && fileInput.files.length > 0;
      const hasSample = sampleInput && sampleInput.value.trim().length > 0;

      if (!hasFile && !hasSample) {
        const msg = "Please upload an image or pick one of the sample images below.";
        showError(msg);
        showToast(msg, "warning");
        return;
      }

      const formData = new FormData();
      if (hasSample && !hasFile) {
        formData.append("sample_file", sampleInput.value.trim());
      } else if (hasFile) {
        formData.append("file", fileInput.files[0]);
      }

      showError("");
      if (analyzeBtn) analyzeBtn.disabled = true;
      if (emptyState) emptyState.style.display = "none";
      if (resultPanel) resultPanel.classList.remove("visible");
      if (skeletonWrap) skeletonWrap.classList.add("visible");
      if (previewWrap) previewWrap.classList.add("scanning");

      try {
        const resp = await fetch("/api/predict", {
          method: "POST",
          body: formData,
        });
        const payload = await resp.json().catch(() => ({ ok: false, error: "Unexpected server response." }));

        if (!resp.ok || !payload.ok) {
          const errMsg = payload.error || "Prediction failed. Please try again.";
          if (skeletonWrap) skeletonWrap.classList.remove("visible");
          if (emptyState) emptyState.style.display = "block";
          showError(errMsg);
          showToast(errMsg, "error");
          return;
        }

        renderResult(payload.result);
        showToast(`Classified as ${payload.result.predicted_class} (${payload.result.confidence}%)`, "success");
        loadHistory();
      } catch (err) {
        if (skeletonWrap) skeletonWrap.classList.remove("visible");
        if (emptyState) emptyState.style.display = "block";
        const msg = "Network error while contacting the server. Please confirm the app is running.";
        showError(msg);
        showToast(msg, "error");
      } finally {
        if (analyzeBtn) analyzeBtn.disabled = false;
        if (previewWrap) previewWrap.classList.remove("scanning");
      }
    });

    /* ---------- Scan History ---------- */
    const historyBody = document.getElementById("history-body");
    const historySearch = document.getElementById("history-search");
    const historyFilter = document.getElementById("history-filter");
    const historyClearBtn = document.getElementById("history-clear-btn");

    async function loadHistory() {
      if (!historyBody) return;
      const params = new URLSearchParams();
      if (historySearch && historySearch.value.trim()) params.set("q", historySearch.value.trim());
      if (historyFilter && historyFilter.value !== "all") params.set("class", historyFilter.value);

      try {
        const resp = await fetch("/api/history?" + params.toString());
        if (!resp.ok) return;
        const data = await resp.json();
        const items = data.items || [];
        if (items.length === 0) {
          historyBody.innerHTML = `<tr><td colspan="5" style="text-align:center;color:var(--ink-500);padding:26px;">No scans recorded yet. Analyze an image above to build your flock history.</td></tr>`;
          return;
        }
        historyBody.innerHTML = items
          .map(
            (item) => `
            <tr>
              <td>${escapeHtml(formatDate(item.timestamp))}</td>
              <td>${escapeHtml(item.filename)}</td>
              <td><span class="badge badge-${escapeHtml(item.severity_level || "success")}">${escapeHtml(item.predicted_class)}</span></td>
              <td><strong>${Number(item.confidence).toFixed(2)}%</strong></td>
              <td>
                <button type="button" class="btn btn-danger-ghost" data-delete-id="${escapeHtml(item.id)}" aria-label="Delete scan">Delete</button>
              </td>
            </tr>`
          )
          .join("");

        historyBody.querySelectorAll("[data-delete-id]").forEach((btn) => {
          btn.addEventListener("click", async () => {
            const id = btn.dataset.deleteId;
            const delResp = await fetch("/api/history/" + encodeURIComponent(id), { method: "DELETE" });
            if (delResp.ok) {
              showToast("Scan entry removed.", "success");
              loadHistory();
            }
          });
        });
      } catch {
        // Silent fallback when offline
      }
    }

    if (historySearch) {
      let timer;
      historySearch.addEventListener("input", () => {
        clearTimeout(timer);
        timer = setTimeout(loadHistory, 220);
      });
    }
    if (historyFilter) historyFilter.addEventListener("change", loadHistory);
    if (historyClearBtn) {
      historyClearBtn.addEventListener("click", async () => {
        const resp = await fetch("/api/history/clear", { method: "POST" });
        if (resp.ok) {
          showToast("Scan history cleared.", "success");
          loadHistory();
        }
      });
    }

    // Bind delete buttons on initial SSR rows too
    if (historyBody) {
      historyBody.querySelectorAll("[data-delete-id]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const id = btn.dataset.deleteId;
          const delResp = await fetch("/api/history/" + encodeURIComponent(id), { method: "DELETE" });
          if (delResp.ok) {
            showToast("Scan entry removed.", "success");
            loadHistory();
          }
        });
      });
    }
  }

  /* ---------- Contact Form ---------- */
  const contactForm = document.getElementById("contact-form");
  if (contactForm) {
    contactForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const statusBox = document.getElementById("contact-status");
      const submitBtn = document.getElementById("contact-submit-btn");

      const data = {
        name: (contactForm.querySelector("[name='name']")?.value || "").trim(),
        email: (contactForm.querySelector("[name='email']")?.value || "").trim(),
        phone: (contactForm.querySelector("[name='phone']")?.value || "").trim(),
        subject: (contactForm.querySelector("[name='subject']")?.value || "").trim(),
        message: (contactForm.querySelector("[name='message']")?.value || "").trim(),
      };

      // Clear previous errors
      contactForm.querySelectorAll(".form-error").forEach((el) => (el.textContent = ""));
      let hasErr = false;
      if (data.name.length < 2) {
        const el = document.getElementById("err-name");
        if (el) el.textContent = "Please enter your full name.";
        hasErr = true;
      }
      if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(data.email)) {
        const el = document.getElementById("err-email");
        if (el) el.textContent = "Please enter a valid email address.";
        hasErr = true;
      }
      if (data.message.length < 10) {
        const el = document.getElementById("err-message");
        if (el) el.textContent = "Message should be at least 10 characters.";
        hasErr = true;
      }
      if (hasErr) return;

      if (submitBtn) submitBtn.disabled = true;
      try {
        const resp = await fetch("/api/contact", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(data),
        });
        const payload = await resp.json().catch(() => ({ ok: false, error: "Server error." }));
        if (!resp.ok || !payload.ok) {
          if (statusBox) {
            statusBox.className = "alert alert-danger";
            statusBox.style.display = "flex";
            statusBox.textContent = payload.error || "Please review the highlighted fields.";
          }
          showToast(payload.error || "Could not send message.", "error");
          return;
        }
        contactForm.reset();
        if (statusBox) {
          statusBox.className = "alert alert-success";
          statusBox.style.display = "flex";
          statusBox.textContent = payload.message || "Thank you! Your message has been saved.";
        }
        showToast("Message sent successfully.", "success");
      } catch {
        showToast("Network error. Please try again.", "error");
      } finally {
        if (submitBtn) submitBtn.disabled = false;
      }
    });
  }
})();
