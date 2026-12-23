/** Gives the visitor a picture, and a ``link`` if there is one: through the phone's own share
 *  sheet, else as a download. */
export async function keep(blob, name, link) {
  const files = [new File([blob], name, { type: blob.type })], what = link ? { files, url: link } : { files };
  if (matchMedia("(pointer: coarse)").matches && navigator.canShare?.(what))
    try {
      return await navigator.share(what);
    } catch (e) {
      if (e.name === "AbortError") return; // closed again without choosing
    }
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}
