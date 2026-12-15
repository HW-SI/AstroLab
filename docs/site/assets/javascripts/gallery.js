function initAstroLabGallery() {
  const searchInput = document.getElementById("al-gallery-search");
  const resetBtn = document.getElementById("al-gallery-reset");
  const countEl = document.getElementById("al-gallery-count");
  const pills = document.querySelectorAll(".al-pill[data-facet-group]");
  const cards = document.querySelectorAll(".al-card");
  if (!cards.length) return;

  const active = {};
  const moreBadge = document.getElementById("al-more-filters-badge");
  const moreGroups = new Set(
    Array.from(document.querySelectorAll(".al-more-filters .al-pill[data-facet-group]")).map(
      (p) => p.getAttribute("data-facet-group")
    )
  );

  function updateMoreBadge() {
    if (!moreBadge) return;
    let n = 0;
    moreGroups.forEach((group) => {
      if (active[group] && active[group] !== "all") n += 1;
    });
    moreBadge.textContent = n ? `${n} active` : "";
    moreBadge.hidden = n === 0;
  }

  function applyFilter() {
    const query = (searchInput ? searchInput.value : "").trim().toLowerCase();
    let shown = 0;
    cards.forEach((card) => {
      const hay = (card.getAttribute("data-search") || "").toLowerCase();
      const facets = new Set((card.getAttribute("data-facets") || "").split(","));
      const matchQuery = !query || hay.includes(query);
      let matchFacets = true;
      Object.values(active).forEach((val) => {
        if (val && val !== "all" && !facets.has(val)) {
          matchFacets = false;
        }
      });
      const visible = matchQuery && matchFacets;
      card.style.display = visible ? "" : "none";
      if (visible) shown += 1;
    });
    if (countEl) {
      countEl.textContent = `Showing ${shown} / ${cards.length}`;
    }
    updateMoreBadge();
  }

  if (searchInput) {
    searchInput.addEventListener("input", applyFilter);
  }

  pills.forEach((pill) => {
    pill.addEventListener("click", () => {
      const group = pill.getAttribute("data-facet-group");
      const val = pill.getAttribute("data-filter-value") || "all";
      const wasActive = pill.classList.contains("active");
      document
        .querySelectorAll(`.al-pill[data-facet-group="${group}"]`)
        .forEach((p) => p.classList.remove("active"));
      if (wasActive && val !== "all") {
        active[group] = "all";
        const allPill = document.querySelector(
          `.al-pill[data-facet-group="${group}"][data-filter-value="all"]`
        );
        if (allPill) allPill.classList.add("active");
      } else {
        pill.classList.add("active");
        active[group] = val;
      }
      applyFilter();
    });
  });

  if (resetBtn) {
    resetBtn.addEventListener("click", () => {
      if (searchInput) searchInput.value = "";
      Object.keys(active).forEach((k) => delete active[k]);
      pills.forEach((p) => {
        p.classList.toggle("active", p.getAttribute("data-filter-value") === "all");
      });
      applyFilter();
    });
  }

  applyFilter();
}

function initAstroLabLightbox() {
  const imgs = document.querySelectorAll(".al-figure-img");
  if (!imgs.length) return;

  let overlay = document.getElementById("al-lightbox");
  if (!overlay) {
    overlay = document.createElement("div");
    overlay.id = "al-lightbox";
    overlay.className = "al-lightbox";
    overlay.hidden = true;
    overlay.innerHTML = '<img alt=""><div class="al-lightbox-caption"></div>';
    document.body.appendChild(overlay);

    overlay.addEventListener("click", () => {
      overlay.hidden = true;
    });
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && !overlay.hidden) {
        overlay.hidden = true;
      }
    });
  }

  const bigImg = overlay.querySelector("img");
  const caption = overlay.querySelector(".al-lightbox-caption");

  imgs.forEach((img) => {
    if (img.dataset.lightboxBound === "1") return;
    img.dataset.lightboxBound = "1";
    img.addEventListener("click", () => {
      bigImg.src = img.src;
      bigImg.alt = img.alt || "";
      caption.textContent = img.getAttribute("data-caption") || img.alt || "";
      overlay.hidden = false;
    });
  });
}

function initAstroLabPortal() {
  initAstroLabGallery();
  initAstroLabLightbox();
}

if (typeof document$ !== "undefined") {
  document$.subscribe(initAstroLabPortal);
} else {
  document.addEventListener("DOMContentLoaded", initAstroLabPortal);
}
