// Numbers and words as the Studio shows them.

// Whether this browser runs on the Studio's Mac: only then does Finder open
// (the Studio refuses it otherwise). Show in Finder is off elsewhere.
export const onThisMac = ["127.0.0.1", "localhost", "[::1]", "::1"].includes(location.hostname);
export const NOT_THIS_MAC = "Finder opens only for a browser on this Mac";

export function gigabytes(bytes) {
  if (bytes == null) return "";
  const value = bytes / 1e9;
  return `${value === 0 ? "0" : value >= 100 ? value.toFixed(0) : value.toFixed(1)} GB`;
}

// A file size as the CLI writes it: "1.2 GB", or "84 MB" below 0.1 GB.
export function size(bytes) {
  if (bytes == null) return "";
  return bytes >= 1e8 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(bytes / 1e6))} MB`;
}

// A small file's size: "312 bytes", "84 kB", "1.2 MB".
export function fileSize(bytes) {
  if (bytes == null) return "";
  if (bytes < 1000) return plural(bytes, "byte");
  if (bytes < 1e6) return `${Math.round(bytes / 1e3)} kB`;
  return bytes < 1e9 ? `${(bytes / 1e6).toFixed(1)} MB` : `${(bytes / 1e9).toFixed(1)} GB`;
}

// A parameter count: "421M", "0.6B", "3.1B", "27B".
export function parameters(count) {
  if (!count) return "";
  if (count < 1e9) return `${Math.round(count / 1e6)}M`;
  const billions = count / 1e9;
  return `${billions < 10 ? billions.toFixed(1).replace(/\.0$/, "") : Math.round(billions)}B`;
}

// An image size in millions of pixels: "2.1 MP", "1 MP", "0.26 MP".
export function megapixels(pixels) {
  const value = pixels / 1e6;
  return `${value >= 1 ? value.toFixed(1).replace(/\.0$/, "") : value.toFixed(2)} MP`;
}

// Where a fitted model comes from, in a few words: its base, or for an export
// (a LoRA fit whose fused weights travel with it) the fit it was exported from.
export const fittedOn = (model) => (model.export ? `exported from ${model.export.fit}` : `fitted on ${model.base}`);

export function plural(count, one, many = `${one}s`) {
  return `${count} ${count === 1 ? one : many}`;
}

// "127.0.0.1:8000" from "http://127.0.0.1:8000".
export function hostPort(address) {
  return (address || "").replace(/^https?:\/\//, "");
}

// A latency as people read it: "0.4 ms", "212 ms", "1.6 s".
export function duration(ms) {
  if (ms == null) return "";
  if (ms < 10) return `${ms.toFixed(1)} ms`;
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(ms < 10000 ? 1 : 0)} s`;
}

// A run's time of day, from its ISO time.
export const clock = (iso) =>
  iso ? new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : "";

// A word as a shell command line needs it: as it is when safe, else in single quotes.
export function shellWord(word) {
  const text = String(word);
  if (/^[A-Za-z0-9_@%+=:,./-]+$/.test(text)) return text;
  return `'${text.replace(/'/g, "'\\''")}'`;
}

// A page of the docs on GitHub (``anchor``: a section's), opened in a new tab.
export const docsLink = (page, anchor = null) =>
  `https://github.com/armbues/mlx-decision/blob/main/docs/${page}${anchor ? `#${anchor}` : ""}`;
