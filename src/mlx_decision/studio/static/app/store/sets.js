// The question sets in the workspace's sets/ folder.
import { signal } from "@preact/signals";
import { api } from "../api.js";

export const sets = signal(null); // null until loaded

export async function reloadSets() {
  let list;
  try {
    list = (await api("/sets")).sets;
  } catch {
    return; // The status field reports a lost connection; keep what is shown.
  }
  sets.value = list; // outside the try: an error of the page's own is not a lost connection
}

// Several workspace messages in a row reload the list once.
let pending = null;
export function setsChanged() {
  clearTimeout(pending);
  pending = setTimeout(reloadSets, 50);
}
