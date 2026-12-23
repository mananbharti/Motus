/** Gives the visitor a picture: through the phone's own share sheet, else as a download. */
export async function keep(blob, name) {
  const files = [new File([blob], name, { type: blob.type })];
  if (matchMedia("(pointer: coarse)").matches && navigator.canShare?.({ files }))
    try {
      return await navigator.share({ files });
    } catch (e) {
      if (e.name === "AbortError") return; // closed again without choosing
    }
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}
