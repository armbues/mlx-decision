// A running job's Stop. A LoRA fit keeps what it has (``job.keeps``): Stop ends
// its training and the fit finishes from its best check, so after Stop it
// offers Discard, which writes nothing.
import { html } from "htm/preact";
import { stopJob } from "../store/jobs.js";

export const KEEPS_TITLE = "Ends the training; the fit keeps its best check so far and finishes";

export function StopButton({ job }) {
  if (job.keeps && job.stop_requested)
    return html`<span class="stop-keeps">
      <span class="stopping">Stopping…</span>
      <button class="btn" disabled=${job.discard_requested} title="Stops now; nothing is written"
              onClick=${() => stopJob(job.id, true)}>
        ${job.discard_requested ? "Discarding…" : "Discard"}
      </button>
    </span>`;
  return html`<button class="btn" disabled=${job.stop_requested} title=${job.keeps ? KEEPS_TITLE : undefined}
                      onClick=${() => stopJob(job.id)}>
    ${job.stop_requested ? "Stopping…" : "Stop"}
  </button>`;
}
