// A fit or an evaluation in the centre of the Training page. A fit: while it runs, the stage stepper,
// the step line with the time left (measured: the events' own estimate), the
// loss chart for the kinds that train in epochs and the log in the CLI's
// words; once done, its report (before and after on the kept-aside examples,
// the kept epoch, where it was saved, the command that does the same, Open in
// Playground). An evaluation: each model's load and scoring, then a table of
// both models per question with the differences. Stopped or failed: what
// happened, and the log.
import { html } from "htm/preact";
import { useEffect, useRef, useState } from "preact/hooks";
import { api } from "../api.js";
import { Confusion, METRICS, ticks } from "../components/charts.js";
import { NOT_THIS_MAC, onThisMac, plural } from "../format.js";
import { DATASET_DOCUMENT, chooseModel, compareOnly } from "../playground/session.js";
import { href } from "../router.js";
import { fitById, opened, openFit } from "../store/fits.js";
import { confirmDeleteRun } from "./delete.js";
import { evalFitted } from "./evaluate.js";
import { StopButton } from "../components/stop.js";
import { dataFiles } from "../store/data.js";
import { homeWord, models, tilde } from "../store/status.js";
import { toast } from "../store/ui.js";

// Which closing calibration the fit used, per question (``auto`` picks).
function calibrationNote(calibration) {
  if (!calibration) return null;
  if (calibration.choice === "none") return html`<p class="report-note">No closing calibration.</p>`;
  const used = Object.entries(calibration.questions ?? {});
  if (!used.length) return null;
  const words = used.map(([id, kind]) => `${used.length > 1 ? `${id}: ` : ""}${kind === "full" ? "temperature and a bias per option" : "temperature only"}`);
  return html`<p class="report-note">Calibration (${calibration.choice}): ${words.join("; ")}.</p>`;
}

const STEPS = [
  ["check", "Check"],
  ["before", "Score before"],
  ["train", "Train"],
  ["calibrate", "Calibrate"],
  ["after", "Score after"],
  ["write", "Write"],
];
const LABELS = { ...Object.fromEntries(STEPS), load: "Load", score: "Score" };

// "42 s", "3 min 5 s", "1 h 12 min", as the CLI writes it.
export function seconds(value) {
  const total = Math.round(value);
  if (total < 60) return `${total} s`;
  const minutes = Math.floor(total / 60);
  if (minutes < 60) return `${minutes} min ${total % 60} s`;
  return `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
}

const percent = (value) => (value == null ? "–" : `${(value * 100).toFixed(1)}%`);

// The kinds the fit runs (its check event says), and the step a stage belongs to.
function kindsOf(events) {
  return events.find((event) => event?.stage === "check" && event.metrics?.kinds)?.metrics.kinds ?? null;
}
function stepOf(stage, trainer) {
  if (stage === "features") return trainer ? "train" : "calibrate";
  return LABELS[stage] ? stage : null;
}

// ---------- while it runs ----------

function Stepper({ events, job }) {
  const kinds = kindsOf(events);
  const trainer = kinds && kinds[0] !== "calibrate" ? kinds[0] : null;
  const steps = STEPS.filter(([id]) => id !== "train" || trainer || !kinds);
  const done = job.state === "ended" && job.outcome === "done";
  let current = null;
  for (const event of events) {
    const step = event && stepOf(event.stage, trainer);
    if (step) current = step;
  }
  const at = done ? steps.length : Math.max(0, steps.findIndex(([id]) => id === current));
  const failed = job.state === "ended" && !done;
  return html`
    <ol class="stepper" aria-label="Stages">
      ${steps.map(([id, label], index) => {
        const state = index < at ? "done" : index === at ? (failed ? "stopped" : "now") : "next";
        return html`<li key=${id} class=${state} aria-current=${state === "now" ? "step" : undefined}>
          <span class="dot" aria-hidden="true"></span><span>${label}</span></li>`;
      })}
    </ol>
  `;
}

function StepLine({ events }) {
  const last = [...events].reverse().find((event) => event && event.step != null && event.total);
  if (!last) return html`<p class="step-line">Starting…</p>`;
  const fraction = Math.min(1, last.step / last.total);
  const label = last.stage === "features" ? "Reading the rows" : (LABELS[last.stage] ?? last.stage);
  const parts = [
    `${last.step.toLocaleString("en")} of ${last.total.toLocaleString("en")}`,
    `${Math.floor(fraction * 100)}%`,
  ];
  if (last.eta_s != null && last.step < last.total) parts.push(`${seconds(last.eta_s)} left`);
  return html`
    <div class="step-line">
      <span><b>${label}</b> · ${parts.join(" · ")}</span>
      <div class="bar"><i style=${`width:${(fraction * 100).toFixed(1)}%`}></i></div>
    </div>
  `;
}

// An evaluation's steps: each model's load and scoring, in turn.
function EvalStepper({ events, job }) {
  const names = [job.details?.model, job.details?.compare].filter(Boolean);
  const steps = names.flatMap((name) => [`Load ${name}`, `Score ${name}`]);
  const done = job.state === "ended" && job.outcome === "done";
  let at = 0;
  let loads = 0;
  for (const event of events) {
    if (event?.stage === "load") loads += 1;
    if (event?.stage === "load" || event?.stage === "score") at = Math.max(0, (loads - 1) * 2 + (event.stage === "score" ? 1 : 0));
  }
  if (done) at = steps.length;
  const failed = job.state === "ended" && !done;
  return html`
    <ol class="stepper" aria-label="Stages">
      ${steps.map((label, index) => {
        const state = index < at ? "done" : index === at ? (failed ? "stopped" : "now") : "next";
        return html`<li key=${label} class=${state} aria-current=${state === "now" ? "step" : undefined}>
          <span class="dot" aria-hidden="true"></span><span>${label}</span></li>`;
      })}
    </ol>
  `;
}

// ---------- the loss chart ----------

const CHART = { width: 640, height: 180, left: 44, right: 16, top: 12, bottom: 26 };

// The loss per step, the dev loss per epoch at the step its epoch ended and, for
// a LoRA fit, the dev loss at each of its checks (several an epoch) and where
// a Stop ended its training.
function lossSeries(events) {
  const steps = [];
  const epochs = [];
  const checks = [];
  let stopped = null;
  let lastStep = 0;
  for (const event of events) {
    if (!event || event.stage !== "train") continue;
    if (event.metrics?.loss != null && event.step != null) {
      steps.push([event.step, event.metrics.loss]);
      lastStep = event.step;
    } else if (event.metrics?.epoch != null) {
      epochs.push({ ...event.metrics, step: lastStep });
    } else if (event.metrics?.check != null) {
      checks.push({ ...event.metrics, step: event.metrics.checked_step });
    } else if (event.metrics?.stopped) {
      stopped = event.metrics.stopped;
    }
  }
  return { steps, epochs, checks, stopped };
}

// ``done``: the fit ended done, so the epoch with the lowest dev loss is the kept
// one (a LoRA fit: its last check that was the best so far).
function LossChart({ events, done }) {
  const { steps, epochs, checks, stopped } = lossSeries(events);
  const [hover, setHover] = useState(null); // index into steps
  if (steps.length === 0) return null;
  const byCheck = checks.length > 0;
  const dots = byCheck ? checks : epochs.filter((row) => row.dev_loss != null);
  const keptCheck = byCheck ? [...checks].reverse().find((row) => row.best) : null;
  const kept = !byCheck && done && dots.length ? dots.reduce((best, row) => (row.dev_loss < best.dev_loss ? row : best)).epoch : null;
  const isKept = (row) => (byCheck ? done && row === keptCheck : row.epoch === kept);
  const total = steps[steps.length - 1][0];
  const values = [...steps.map(([, loss]) => loss), ...dots.map((row) => row.dev_loss)].filter((v) => v != null);
  const low = Math.min(0, ...values);
  const high = Math.max(...values) * 1.05 || 1;
  const { width, height, left, right, top, bottom } = CHART;
  const x = (step) => left + ((step - 0) / Math.max(1, total)) * (width - left - right);
  const y = (value) => top + (1 - (value - low) / (high - low)) * (height - top - bottom);
  const line = steps.map(([step, loss]) => `${x(step).toFixed(1)},${y(loss).toFixed(1)}`).join(" ");
  const onMove = (event) => {
    const box = event.currentTarget.getBoundingClientRect();
    const at = ((event.clientX - box.left) / box.width) * width;
    let best = 0;
    for (let i = 1; i < steps.length; i += 1) if (Math.abs(x(steps[i][0]) - at) < Math.abs(x(steps[best][0]) - at)) best = i;
    setHover(best);
  };
  const point = hover != null ? steps[hover] : null;
  const dotAt = point ? dots.find((row) => row.step >= point[0]) : null;
  const dotName = (row) => (byCheck ? `check ${row.check}` : `epoch ${row.epoch}`);
  const checksText = keptCheck
    ? `${done ? "Kept" : "Best so far"}: check ${keptCheck.check} of ${checks.length}, at step ${keptCheck.step.toLocaleString("en")} ` +
      `(dev loss ${keptCheck.dev_loss})${stopped ? `. Stopped at step ${stopped.step.toLocaleString("en")}` : ""}.`
    : "";
  const devLabel = dots.length ? `, dev loss ${byCheck ? `at ${plural(dots.length, "check")}` : `after ${plural(dots.length, "epoch")}`}` : "";
  return html`
    <section class="gsec loss-sec"><div class="gsec-head"><h2>Loss</h2>
        <span class="legend"><span class="key line"></span>training loss, per step<span class="key dot"></span>dev loss, per ${byCheck ? "check" : "epoch"}</span></div>
      <div class="group loss-group">
        <div class="loss-chart">
          <svg viewBox=${`0 0 ${width} ${height}`} role="img"
               aria-label=${`Training loss over ${total} steps${devLabel}`}
               onPointerMove=${onMove} onPointerLeave=${() => setHover(null)}>
            ${ticks(low, high).map(
              (value) => html`<g key=${value}><line class="grid" x1=${left} x2=${width - right} y1=${y(value)} y2=${y(value)} />
                <text class="tick" x=${left - 6} y=${y(value) + 3.5} text-anchor="end">${value}</text></g>`,
            )}
            <text class="tick" x=${left} y=${height - 8}>step 0</text>
            <text class="tick" x=${width - right} y=${height - 8} text-anchor="end">${total.toLocaleString("en")}</text>
            <polyline class="loss-line" points=${line} />
            ${dots.map(
              (row) => html`<g key=${dotName(row)}>
                <circle class=${`dev-dot${byCheck ? " check" : ""}`} cx=${x(row.step)} cy=${y(row.dev_loss)} r=${byCheck ? 3.5 : 4.5} />
                ${isKept(row) && html`<text class="kept" x=${x(row.step)} y=${y(row.dev_loss) - 10} text-anchor="middle">kept</text>`}
              </g>`,
            )}
            ${point && html`<line class="cross" x1=${x(point[0])} x2=${x(point[0])} y1=${top} y2=${height - bottom} />
              <circle class="hover-dot" cx=${x(point[0])} cy=${y(point[1])} r="4" />`}
          </svg>
          ${point &&
          html`<div class="chart-tip" style=${`left:${((x(point[0]) / width) * 100).toFixed(1)}%`}>
            <div><b class="num">${point[1].toFixed(4)}</b><span><i class="key line"></i>loss at step ${point[0].toLocaleString("en")}</span></div>
            ${dotAt && html`<div><b class="num">${dotAt.dev_loss.toFixed(4)}</b><span><i class="key dot"></i>dev loss, ${dotName(dotAt)}</span></div>`}
          </div>`}
        </div>
        ${byCheck && keptCheck && html`<p class="report-note checks-note">${checksText}</p>`}
        ${epochs.length > 0 &&
        html`<table class="epochs">
          <thead><tr><th>Epoch</th><th class="r">Loss</th><th class="r">Dev loss</th><th class="r">Took</th><th></th></tr></thead>
          <tbody>${epochs.map(
            (row) => html`<tr key=${row.epoch} class=${row.epoch === kept ? "kept" : ""}>
              <td class="num">${row.epoch}</td><td class="r num">${row.loss}</td><td class="r num">${row.dev_loss ?? "–"}</td>
              <td class="r num">${row.seconds != null ? seconds(row.seconds) : ""}</td>
              <td>${row.epoch === kept ? "kept" : row.stopped ? "stopped early: dev loss rose" : row.steps != null ? `ended after ${plural(row.steps, "step")}` : ""}</td></tr>`,
          )}</tbody>
        </table>`}
      </div>
    </section>
  `;
}

// ---------- the log ----------

function planLines(metrics) {
  const lines = [
    `data: ${metrics.examples.toLocaleString("en")} examples: ${metrics.holdout.toLocaleString("en")} holdout, ` +
      `${metrics.fit.toLocaleString("en")} fit, ${metrics.dev.toLocaleString("en")} dev`,
  ];
  for (const [question, counts] of Object.entries(metrics.labels ?? {}))
    lines.push(`labels: ${question}: ${Object.entries(counts).map(([label, n]) => `${label} ${n.toLocaleString("en")}`).join(", ")}`);
  lines.push(`method: ${metrics.kinds.join(", then ")}`);
  let memory = `memory: about ${metrics.estimate.peak_gb} GB at the peak`;
  if (metrics.estimate.disk_gb) memory += `, ${metrics.estimate.disk_gb} GB on disk while it runs`;
  lines.push(memory);
  return lines;
}

function Log({ events, job }) {
  const box = useRef(null);
  const lines = [];
  for (const event of events) {
    if (!event) continue;
    if (event.message) lines.push(`${event.stage}: ${event.message}`);
    if (event.stage === "check" && event.metrics?.estimate) lines.push(...planLines(event.metrics));
  }
  if (job.state === "ended" && job.outcome !== "done" && job.message && !lines.some((line) => line.includes(job.message)))
    lines.push(job.message);
  useEffect(() => {
    if (box.current) box.current.scrollTop = box.current.scrollHeight;
  }, [lines.length]);
  return html`
    <details class="gsec log-sec" open=${job.state !== "ended" || job.outcome !== "done"}>
      <summary class="gsec-head"><h2>Log</h2><span class="tag">as ${job.kind === "eval" ? "training eval" : "training fit"} prints it</span></summary>
      <div class="group"><pre class="fit-log" ref=${box}>${lines.join("\n") || "Starting…"}</pre></div>
    </details>
  `;
}

// ---------- the report ----------

// Which dev check a LoRA fit kept and what ended its training early, as the CLI says it.
function keptText(training, epochs) {
  const kept = training.kept;
  let text = `Kept the dev check at step ${kept.step.toLocaleString("en")} (${kept.epochs}${epochs ? ` of ${epochs}` : ""} epochs)`;
  if (training.stopped) text += `; stopped at step ${training.stopped.step.toLocaleString("en")}`;
  else if (training.stopped_early) text += "; stopped early: two checks in a row were worse than the best";
  return `${text}.`;
}

const fittedBase = (name) => (models.value ?? []).find((model) => model.name === name)?.base ?? null;

// The fitted model in the Playground: on the dataset it learned from (a
// dataset folder, its rows and questions) with its base in Compare, so the
// next Run compares them; else on the open set.
function OpenFitted({ job, name, listed }) {
  const base = (models.value ?? []).find((model) => model.name === name)?.base ?? null;
  const data = job.details?.data;
  const folder = (dataFiles.value ?? []).some((item) => item.name === data && item.kind === "folder");
  const target = folder ? href("playground", `${DATASET_DOCUMENT}${data}`) : href("playground");
  const label = folder && base ? `Compare with ${base} in the Playground` : "Open in Playground";
  const open = () => {
    if (!listed) return;
    chooseModel(name);
    if (folder && base) compareOnly([base]);
  };
  return html`<a class=${`btn primary${listed ? "" : " off"}`} href=${listed ? target : undefined}
    aria-disabled=${listed ? undefined : "true"}
    title=${listed ? (folder ? `${name} on ${data}'s rows${base ? `, beside ${base}` : ""}` : `Ask ${name} in the Playground`) : `${name} is not in the list yet`}
    onClick=${open}>${label}</a>`;
}

function Change({ before, after, up }) {
  if (before == null || after == null) return html`<span></span>`;
  const delta = (after - before) * 100;
  if (Math.abs(delta) < 0.05) return html`<span class="change same">±0</span>`;
  const better = up ? delta > 0 : delta < 0;
  return html`<span class=${`change ${better ? "better" : "worse"}`}>${delta > 0 ? "+" : "−"}${Math.abs(delta).toFixed(1)} pts
    <span class="sr">${better ? "better" : "worse"}</span></span>`;
}

function QuestionReport({ id, entry, where }) {
  const keys = METRICS.filter(([key]) => entry.before[key] != null || entry.after[key] != null);
  return html`
    <div class="q-report" key=${id}>
      <h3><code>${id}</code> · ${plural(entry.before.n, "row")} ${where}</h3>
      <table class="report-table">
        <thead><tr><th></th><th class="r">Before</th><th class="r">After</th><th class="r">Change</th></tr></thead>
        <tbody>${keys.map(
          ([key, label, up]) => html`<tr key=${key}><th>${label}</th>
            <td class="r num">${key === "mae" ? entry.before[key]?.toFixed(3) : percent(entry.before[key])}</td>
            <td class="r num"><b>${key === "mae" ? entry.after[key]?.toFixed(3) : percent(entry.after[key])}</b></td>
            <td class="r num">${key === "mae" ? "" : html`<${Change} before=${entry.before[key]} after=${entry.after[key]} up=${up} />`}</td></tr>`,
        )}
        ${Boolean(entry.before.refused || entry.after.refused) &&
        html`<tr><th>Refused</th><td class="r num">${entry.before.refused}</td><td class="r num">${entry.after.refused}</td><td></td></tr>`}
        </tbody>
      </table>
    </div>
  `;
}

// A mix's report per dataset: a row per dataset and question, accuracy and
// ECE in each column (``columns``: [label, entryOf(source, question)]) and,
// with ``change`` [from, to] (column indices) and its ``label``, the change
// in accuracy, the ``to`` column in bold. ``held`` marks the held-out datasets.
function SourceTable({ rows, columns, change = null, label = "Change", held = new Set(), note }) {
  if (!rows.length) return null;
  return html`
    <div class="q-report source-report">
      <h3>Per dataset</h3>
      <table class="report-table source-table">
        <thead><tr><th>Dataset</th><th>Question</th><th class="r">Rows</th>
          ${columns.map(([label]) => html`<th class="r">${label}</th>`)}
          ${change && html`<th class="r">${label}</th>`}</tr></thead>
        <tbody>${rows.map(([source, question]) => {
          const entries = columns.map(([, entryOf]) => entryOf(source, question));
          const n = entries.find(Boolean)?.n ?? 0;
          const [from, to] = change ? [entries[change[0]], entries[change[1]]] : [];
          return html`<tr key=${`${source}/${question}`} data-source=${source}>
            <th><code>${source}</code>${held.has(source) && html` <span class="ds-q-type">Held out</span>`}</th>
            <td><code>${question}</code></td>
            <td class="r num">${n.toLocaleString("en")}</td>
            ${entries.map((entry, index) => html`<td class="r num">${change?.[1] === index ? html`<b>${percent(entry?.accuracy)}</b>` : percent(entry?.accuracy)}<small> / ${percent(entry?.ece)} ECE</small></td>`)}
            ${change && html`<td class="r num"><${Change} before=${from?.accuracy} after=${to?.accuracy} up=${true} /></td>`}
          </tr>`;
        })}</tbody>
      </table>
      ${note && html`<p class="report-note">${note}</p>`}
    </div>
  `;
}

async function revealFit(id) {
  try {
    await api(`/jobs/${encodeURIComponent(id)}/reveal`, { method: "POST" });
  } catch (error) {
    toast(`Could not show it in Finder: ${error.message}`);
  }
}

// A fit on a mix: accuracy and ECE per dataset, before and after.
function FitSources({ sources }) {
  const rows = Object.entries(sources).flatMap(([source, info]) => Object.keys(info.questions).map((question) => [source, question]));
  const held = new Set(Object.entries(sources).filter(([, info]) => info.held_out).map(([source]) => source));
  const columns = [
    ["Before", (source, question) => sources[source].questions[question].before],
    ["After", (source, question) => sources[source].questions[question].after],
  ];
  const note = held.size ? "Accuracy / ECE on each dataset's report rows. A held-out dataset was scored, not trained on: what the fit does to a question outside its data." : "Accuracy / ECE on each dataset's report rows.";
  return html`<${SourceTable} rows=${rows} columns=${columns} change=${[0, 1]} held=${held} note=${note} />`;
}

function Report({ job }) {
  const [state, setState] = useState(null); // {path, report} or {error}
  useEffect(() => {
    let live = true;
    api(`/jobs/${encodeURIComponent(job.id)}/report`).then(
      (answer) => live && setState(answer),
      (error) => live && setState({ error: error.message, code: error.code }),
    );
    return () => {
      live = false;
    };
  }, [job.id]);
  if (!state) return null;
  if (state.error)
    return html`<p class="warn-text">${state.error}</p>
      ${state.code === "model_gone" &&
      html`<div class="start-bar"><button class="btn" onClick=${() => confirmDeleteRun(job)}>Delete Entry…</button></div>`}`;
  const { report, path } = state;
  const name = job.details?.name;
  const listed = (models.value ?? []).some((model) => model.name === name);
  const validation = report.options?.validation;
  const where = validation ? `in ${String(validation).split("/").pop().replace(/\.jsonl$/, "")}` : "kept aside";
  const training = report.training ?? {};
  const command = (job.command ?? []).map(homeWord).join(" ");
  return html`
    <section class="gsec"><div class="gsec-head"><h2>Report</h2><span class="tag">scored ${where === "kept aside" ? "on the rows kept aside" : where.replace(/^in /, "on ")}, before and after the fit</span></div>
      <div class="group report-group">
        ${Object.entries(report.questions ?? {}).map(([id, entry]) => html`<${QuestionReport} id=${id} entry=${entry} where=${where} />`)}
        ${report.sources && html`<${FitSources} sources=${report.sources} />`}
        ${training.best_epoch != null &&
        html`<p class="report-note">Kept epoch ${training.best_epoch} of ${training.epochs?.length ?? "?"}${training.stopped_early ? " (stopped early: dev loss rose)" : ""}.</p>`}
        ${training.kept && html`<p class="report-note">${keptText(training, report.options?.epochs)}</p>`}
        ${calibrationNote(report.calibration)}
        ${(report.warnings ?? []).map((warning) => html`<p class="warn-text">${warning}</p>`)}
      </div>
    </section>
    <section class="gsec"><div class="gsec-head"><h2>The fitted model</h2></div>
      <div class="group"><dl>
        <div class="kv"><dt>Name</dt><dd><code>${name}</code>${report.seconds?.total != null && html`<small>Took ${seconds(report.seconds.total)}</small>`}</dd></div>
        <div class="kv"><dt>Saved in</dt><dd><code class="path" title=${path}>${tilde(path)}</code>
          <button class="btn sm" disabled=${!onThisMac} title=${onThisMac ? null : NOT_THIS_MAC} onClick=${() => revealFit(job.id)}>Show in Finder</button></dd></div>
        <div class="kv"><dt>Same in a terminal</dt><dd><code class="command">${command}</code></dd></div>
      </dl></div>
    </section>
    <div class="start-bar">
      <${OpenFitted} job=${job} name=${name} listed=${listed} />
      ${listed && fittedBase(name) &&
      html`<button class="btn" onClick=${() => evalFitted(name, fittedBase(name), job.details?.data)}
        title=${`Both models on ${job.details?.data ?? "a dataset"}'s evaluate split`}>Evaluate Against ${fittedBase(name)}…</button>`}
      <a class="btn" href=${href("models", name)}>Show in Models</a>
    </div>
  `;
}

// ---------- an evaluation's report ----------

const value = (key, entry) => (entry?.[key] == null ? "–" : key === "mae" ? entry[key].toFixed(3) : percent(entry[key]));

// An evaluation on a mix: accuracy and ECE per dataset, for each model.
function EvalSources({ first, second }) {
  const scored = second ? [first, second] : [first];
  const sources = [...new Set(scored.flatMap((model) => Object.keys(model.sources ?? {})))];
  const rows = sources.flatMap((source) => [...new Set(scored.flatMap((model) => Object.keys(model.sources?.[source] ?? {})))].map((question) => [source, question]));
  const columns = scored.map((model) => [html`<code>${model.name}</code>`, (source, question) => model.sources?.[source]?.[question]]);
  // As the tables above: the first model against the second.
  return html`<${SourceTable} rows=${rows} columns=${columns} change=${second ? [1, 0] : null} label="Difference"
    note="Accuracy / ECE on each dataset's rows." />`;
}

function EvalReport({ job }) {
  const [state, setState] = useState(null);
  useEffect(() => {
    let live = true;
    api(`/jobs/${encodeURIComponent(job.id)}/report`).then(
      (answer) => live && setState(answer),
      (error) => live && setState({ error: error.message }),
    );
    return () => {
      live = false;
    };
  }, [job.id]);
  if (!state) return null;
  if (state.error) return html`<p class="warn-text">${state.error}</p>`;
  const { data, models: scored } = state.result;
  const [first, second] = scored;
  const ids = [...new Set(scored.flatMap((model) => Object.keys(model.questions)))];
  const command = (job.command ?? []).map(homeWord).join(" ");
  return html`
    <section class="gsec"><div class="gsec-head"><h2>Report</h2><span class="tag">${plural(data.examples, "row")} in ${job.details?.data}</span></div>
      <div class="group report-group">
        ${ids.map((id) => {
          const a = first.questions[id];
          const b = second?.questions[id];
          const keys = METRICS.filter(([key]) => a?.[key] != null || b?.[key] != null);
          return html`<div class="q-report" key=${id}>
            <h3><code>${id}</code> · ${plural((a ?? b).n, "row")} labelled</h3>
            <table class="report-table eval-table">
              <thead><tr><th></th><th class="r"><code>${first.name}</code></th>${second && html`<th class="r"><code>${second.name}</code></th><th class="r">Difference</th>`}</tr></thead>
              <tbody>
                ${keys.map(
                  ([key, label, up]) => html`<tr key=${key}><th>${label}</th>
                    <td class="r num"><b>${value(key, a)}</b></td>
                    ${second && html`<td class="r num">${value(key, b)}</td>
                      <td class="r num">${key === "mae" ? "" : html`<${Change} before=${b?.[key]} after=${a?.[key]} up=${up} />`}</td>`}
                  </tr>`,
                )}
                ${Boolean(a?.refused || b?.refused) &&
                html`<tr><th>Refused</th><td class="r num">${a?.refused ?? 0}</td>${second && html`<td class="r num">${b?.refused ?? 0}</td><td></td>`}</tr>`}
              </tbody>
            </table>
            <details class="confusions"><summary>Confusion matrices</summary>
              <div class="confusion-pair">
                ${a && html`<${Confusion} question=${a} name=${first.name} />`}
                ${b && html`<${Confusion} question=${b} name=${second.name} />`}
              </div>
            </details>
          </div>`;
        })}
        ${first.sources && html`<${EvalSources} first=${first} second=${second} />`}
        ${second && html`<p class="report-note">Difference: ${first.name} against ${second.name}, in points; green where ${first.name} does better.</p>`}
      </div>
    </section>
    <section class="gsec"><div class="gsec-head"><h2>Same in a terminal</h2></div>
      <div class="group"><dl>
        <div class="kv"><dt>Command</dt><dd><code class="command">${command}</code></dd></div>
        <div class="kv"><dt>Took</dt><dd>${scored.map((model) => `${model.name} ${seconds(model.seconds)}`).join(" · ")}</dd></div>
      </dl></div>
    </section>
  `;
}

// ---------- the view ----------

const OUTCOMES = {
  cancelled: "Stopped: nothing was written",
  error: "Failed",
  failed: "Failed",
  interrupted: "Interrupted: the Studio stopped while it ran",
};

export function FitView({ id }) {
  useEffect(() => {
    openFit(id);
  }, [id]);
  const job = fitById(id);
  if (!job) return html`<div class="empty"><b>No fit or evaluation named ${id}</b><span>It may have been deleted, or be from another workspace. Pick another on the left.</span></div>`;
  const evaluation = job.kind === "eval";
  const current = opened.value.id === id ? opened.value : { events: [] };
  const events = current.events.filter(Boolean);
  const details = job.details ?? {};
  const running = job.state !== "ended";
  const done = job.outcome === "done";
  const sub = evaluation
    ? [details.compare ? `${details.model} against ${details.compare}` : details.model, details.data && `on ${details.data}${details.split && details.split !== details.data ? ` (${details.split})` : ""}`].filter(Boolean).join(" · ")
    : [details.model, details.data && `on ${details.data}${details.split && details.split !== details.data ? ` (${details.split})` : ""}`, details.report && `reported on ${details.report}${details.report_split && details.report_split !== details.report ? ` (${details.report_split})` : ""}`, details.method]
        .filter(Boolean)
        .join(" · ");
  return html`
    <div class="pane-head">
      <div><h1>${job.title}</h1><p>${sub}</p></div>
      ${running && job.state === "waiting" &&
      html`<div class="actions"><${StopButton} job=${job} /></div>`}
    </div>
    <div class="group fit-progress">
      ${evaluation ? html`<${EvalStepper} events=${events} job=${job} />` : html`<${Stepper} events=${events} job=${job} />`}
      ${running && html`<${StepLine} events=${events} />`}
      ${!running && !done && html`<p class="run-outcome warn-text">${OUTCOMES[job.outcome] ?? job.outcome}${job.message && job.outcome !== "cancelled" ? `: ${job.message.trim().split("\n").pop()}` : ""}</p>`}
    </div>
    ${(details.warnings ?? []).map((warning) => html`<p class="warn-text run-warning">${warning}</p>`)}
    ${done && (evaluation ? html`<${EvalReport} job=${job} />` : html`<${Report} job=${job} />`)}
    ${!evaluation && html`<${LossChart} events=${events} done=${done} />`}
    <${Log} events=${events} job=${job} />
  `;
}
