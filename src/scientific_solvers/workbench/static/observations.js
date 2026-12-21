// Each request reads one verified observation frame for the whole case.
// File observations are an offline report. They never enter a study request.
async function readCase(job, index, frame, request, signal) {
  const entries = job.results.filter((item) => item.case === index);
  const sample = job.case_details[index].sample;
  let measurements = [],
    message;
  if (entries.some((r) => r.observation_input)) {
    try {
      const batch = await request(`jobs/${job.id}/cases/${index}/observations`, { frame }, signal);
      if (
        batch.case !== index ||
        batch.sample !== sample ||
        entries.some((entry) => entry.observation_input !== batch.input_sha256)
      )
        throw Error("Observation does not match the simulated input.");
      measurements = batch.observations;
    } catch (error) {
      signal.throwIfAborted();
      message = error.message;
    }
  }
  return job.methods.map((participant) => {
    const entry = entries.find((r) => r.method === participant);
    const measurement = measurements.find((r) => r.participant === participant);
    const info = { case: index, sample, participant };
    if (!entry) {
      const failed = job.failures.find((v) => v.case === index && v.method === participant);
      return {
        ...info,
        status: failed ? "failed" : "unfinished",
        error: failed?.error || "No completed field.",
      };
    }
    const diagnostics = entry.diagnostics;
    return {
      ...info,
      input_sha256: entry.observation_input,
      operator_sha256: diagnostics.route_operator || diagnostics.operator,
      ...measurement,
      ...(measurement?.archive_errors
        ? { status: "measured" }
        : {
            status: "unavailable",
            error: measurement?.error || message || "Use the original file conditions.",
          }),
    };
  });
}

export async function observeCases(job, indices, frame, request, signal, progress) {
  const observations = [],
    matched = [];
  for (const [position, index] of indices.entries()) {
    signal.throwIfAborted();
    progress(position, indices.length);
    const group = await readCase(job, index, frame, request, signal);
    observations.push(...group);
    if (group.every((r) => r.status === "measured")) matched.push(index);
  }
  const summary = [];
  for (const participant of job.methods) {
    const rows = observations.filter((r) => r.participant === participant && matched.includes(r.case));
    if (!rows.length) continue;
    for (const field of Object.keys(rows[0].archive_errors)) {
      const values = rows.map((r) => r.archive_errors[field]?.rmse);
      if (!values.every(Number.isFinite)) continue;
      summary.push({
        participant,
        field,
        mean_rmse: values.reduce((a, b) => a + b / values.length, 0),
        worst_rmse: Math.max(...values),
      });
    }
  }
  return {
    job: job.id,
    preset: job.request.problem.preset,
    frame,
    ...(indices.length === 1 ? { case: indices[0] } : {}),
    cases: indices,
    matched,
    summary,
    observations,
  };
}

export function observationCSV(report) {
  const lines = [
    [
      "case",
      "preset",
      "sample",
      "participant",
      "status",
      "matched",
      "frame",
      "time",
      "field",
      "file_rmse",
      "file_relative_rmse",
      "mesh_l2",
      "mesh_relative_l2",
      "input_sha256",
      "operator_sha256",
    ],
  ];
  for (const r of report.observations) {
    for (const [field, values] of Object.entries(r.archive_errors || { "": {} }))
      lines.push([
        r.case + 1,
        report.preset,
        r.sample,
        r.participant,
        r.status,
        report.matched.includes(r.case),
        r.frame,
        r.time,
        field,
        values.rmse,
        values.relative_l2,
        r.errors?.[field]?.l2,
        r.errors?.[field]?.relative_l2,
        r.input_sha256,
        r.operator_sha256,
      ]);
  }
  // Text columns contain registry identifiers and hashes. Free-form messages stay in JSON.
  const quote = (value) =>
    typeof value === "string" && /[",\r\n]/.test(value) ? '"' + value.replaceAll('"', '""') + '"' : value;
  return lines.map((line) => line.map(quote).join(",") + "\r\n").join("");
}
