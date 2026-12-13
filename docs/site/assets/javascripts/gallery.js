function initAstroLabGallery() {
  const searchInput = document.getElementById("al-gallery-search");
  const pills = document.querySelectorAll(".al-pill[data-filter-value]");
  const cards = document.querySelectorAll(".al-card");
  if (!cards.length) return;

  let activeFilter = "all";

  function applyFilter() {
    const query = (searchInput ? searchInput.value : "").trim().toLowerCase();
    cards.forEach((card) => {
      const hay = (card.getAttribute("data-search") || "").toLowerCase();
      const facets = (card.getAttribute("data-facets") || "").split(",");
      const matchQuery = !query || hay.includes(query);
      const matchFacet = activeFilter === "all" || facets.includes(activeFilter);
      card.style.display = matchQuery && matchFacet ? "" : "none";
    });
  }

  if (searchInput) {
    searchInput.addEventListener("input", applyFilter);
  }
  pills.forEach((pill) => {
    pill.addEventListener("click", () => {
      pills.forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      activeFilter = pill.getAttribute("data-filter-value") || "all";
      applyFilter();
    });
  });
}

if (typeof document$ !== "undefined") {
  document$.subscribe(initAstroLabGallery);
} else {
  document.addEventListener("DOMContentLoaded", initAstroLabGallery);
}
