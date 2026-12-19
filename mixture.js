const share = document.getElementById("share");
if (share) {
  function updateEffect() {
    const p = share.valueAsNumber / 100;
    const x = 38 + 366 * p;
    const y = 20 + 108 * p;
    document.getElementById("point").setAttribute("transform", `translate(${x} ${y})`);
    document.getElementById("guide").setAttribute("d", `M${x} ${y}V144`);
    document.getElementById("ate").value = `${Number((18 - 12 * p).toFixed(2))} pp`;
    document.getElementById("percent").value = share.value + "%";
    share.setAttribute("aria-valuetext", share.value + "% previously exposed");
  }
  share.addEventListener("input", updateEffect);
  updateEffect();
}
