const copyBib = document.getElementById("copy-bib");
if (copyBib && navigator.clipboard?.writeText) {
  copyBib.addEventListener("click", async (event) => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    try {
      await navigator.clipboard.writeText(document.getElementById("paper-bib").content.textContent);
      document.getElementById("copy-result").textContent = "Copied!";
    } catch {
      // Show the selectable entry when clipboard access is blocked.
      window.location.assign(copyBib.href);
    }
  });
}
