(function () {
  "use strict";

  document.querySelectorAll("[data-tex], [data-tex-inline]").forEach(function (element) {
    var display = element.hasAttribute("data-tex");
    katex.render(display ? element.dataset.tex : element.dataset.texInline, element, {
      displayMode: display,
      throwOnError: false,
      strict: "warn",
      trust: false
    });
  });
})();
