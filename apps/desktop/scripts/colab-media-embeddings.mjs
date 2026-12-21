import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import {
  appendFile,
  lstat,
  mkdir,
  mkdtemp,
  readFile,
  realpath,
  rm,
  truncate,
  writeFile,
} from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { parseArgs, promisify } from "node:util";
import { env, RawImage } from "@huggingface/transformers";
import { z } from "zod";
import {
  coreClipImage,
  coreEmbedAudio,
  coreEmbedVideoFrames,
} from "../src/renderer/src/features/enrichment/lib/inference-core.ts";
import {
  combinedMediaVector,
  embeddingDimensions,
  mediaEmbeddingVersion,
  normalizedEmbeddingVector,
  normalizedMediaVector,
} from "../src/shared/embeddings.ts";
import {
  audioSampleArgs,
  embeddingFrameArgs,
  embeddingFrameTimestamps,
  MAX_EMBEDDING_AUDIO_SAMPLES,
  MAX_EMBEDDING_VIDEO_DURATION_SECONDS,
} from "../src/shared/media-embedding-preparation.ts";
import { buildEmbeddingReport } from "./colab-embedding-report.mjs";

const execute = promisify(execFile);
const MODEL = mediaEmbeddingVersion();
const DEVICE = process.env.POND_COLAB_DEVICE ?? "cpu";
const FFMPEG = process.env.POND_COLAB_FFMPEG ?? "ffmpeg";
const DEFAULT_MIN_COSINE = 0.999;
const REFERENCE_COUNT = 20;
const mediaTypes = ["image", "video", "audio"];

const CoordinateList = z.array(z.number()).length(embeddingDimensions());
const Source = z.object({
  id: z.string().min(1).max(200),
  mediaType: z.enum(mediaTypes),
  path: z.string().min(1),
  sha256: z.string(),
});
const Work = z.object({
  model: z.literal(MODEL),
  items: z.array(Source).min(1),
});
const References = z.object({
  model: z.literal(MODEL),
  items: z
    .array(Source.extend({ vector: CoordinateList }))
    .length(REFERENCE_COUNT),
});
const Result = z.strictObject({
  id: z.string(),
  model: z.literal(MODEL),
  vector: CoordinateList,
});

function parseJson(text) {
  return z.json().parse(JSON.parse(text.replace(/^\uFEFF/, "")));
}

function digest(text) {
  return createHash("sha256").update(text).digest("hex");
}

function uniqueIds(items) {
  if (new Set(items.map(({ id }) => id)).size !== items.length) {
    throw new Error("The manifest repeats a Save ID.");
  }
}

function isInside(root, path) {
  const child = relative(root, path);
  return (
    child === "" ||
    (!isAbsolute(child) && child !== ".." && !child.startsWith(`..${sep}`))
  );
}

async function sourcePath(root, item) {
  if (!/^[a-f\d]{64}$/i.test(item.sha256)) {
    throw new Error("The MCP manifest is missing a usable file digest.");
  }
  const components = item.path.split("/");
  if (
    components.length < 3 ||
    components[0] !== "items" ||
    components[1] !== `${item.id}.info` ||
    components.some(
      (part) => !part || part === "." || part === ".." || /[\\:]/.test(part),
    )
  ) {
    throw new Error("Invalid Library-relative media path.");
  }
  const path = await realpath(resolve(root, ...components));
  if (!isInside(root, path)) throw new Error("Media path leaves the Library.");
  const hash = createHash("sha256");
  for await (const chunk of createReadStream(path)) hash.update(chunk);
  if (hash.digest("hex") !== item.sha256.toLowerCase()) {
    throw new Error("The Drive file differs from the MCP manifest.");
  }
  return path;
}

async function loadImage(path) {
  return RawImage.fromBlob(new Blob([await readFile(path)]));
}

async function decodeAudio(path) {
  const byteLimit =
    (MAX_EMBEDDING_AUDIO_SAMPLES + 1) * Float32Array.BYTES_PER_ELEMENT;
  const { stdout } = await execute(
    FFMPEG,
    audioSampleArgs(path, MAX_EMBEDDING_AUDIO_SAMPLES, 0),
    { encoding: "buffer", timeout: 30_000, maxBuffer: byteLimit },
  );
  const samples = new Float32Array(Uint8Array.from(stdout).buffer);
  const bounded = samples.slice(0, MAX_EMBEDDING_AUDIO_SAMPLES);
  if (bounded.length === 0 || !bounded.every(Number.isFinite)) {
    throw new Error("Audio does not contain decodable finite samples.");
  }
  return bounded;
}

async function frameEmbedding(path) {
  const { stderr } = await execute(
    FFMPEG,
    ["-hide_banner", "-i", path, "-t", "0", "-f", "null", "-"],
    { timeout: 10_000 },
  );
  const match = /Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)/.exec(stderr);
  if (!match) throw new Error("FFmpeg could not determine the duration.");
  const duration = Math.min(
    Number(match[1]) * 3600 + Number(match[2]) * 60 + Number(match[3]),
    MAX_EMBEDDING_VIDEO_DURATION_SECONDS,
  );
  const timestamps = embeddingFrameTimestamps(duration);
  if (!timestamps.length) throw new Error("Video has no timestamps.");
  const directory = await mkdtemp(join(tmpdir(), "pond-colab-frames-"));
  try {
    await execute(
      FFMPEG,
      [
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        ...embeddingFrameArgs(
          path,
          timestamps.length,
          join(directory, "frame-%d.jpg"),
        ),
      ],
      { timeout: 30_000 },
    );
    const frames = [];
    for (const timestamp of timestamps) {
      try {
        const image = await loadImage(
          join(directory, `frame-${timestamp}.jpg`),
        );
        frames.push({ image, timestamp });
      } catch (error) {
        if (error?.code !== "ENOENT") throw error;
      }
    }
    return normalizedMediaVector(await coreEmbedVideoFrames(frames, duration));
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
}

async function embed(root, item) {
  const path = await sourcePath(root, item);
  if (item.mediaType === "image") {
    return normalizedMediaVector(await coreClipImage(await loadImage(path)));
  }
  if (item.mediaType === "audio") {
    return normalizedMediaVector(await coreEmbedAudio(await decodeAudio(path)));
  }
  const frames = await frameEmbedding(path);
  const audio = await decodeAudio(path).catch(() => null);
  return normalizedMediaVector(
    audio
      ? combinedMediaVector(
          frames,
          normalizedMediaVector(await coreEmbedAudio(audio)),
        )
      : frames,
  );
}

function formatCosine(value) {
  return value === null ? "—" : value.toFixed(8);
}

async function verify(root, references, minCosine, outputDirectory) {
  uniqueIds(references);
  const started = performance.now();
  const measurements = [];
  for (const item of references) {
    const start = performance.now();
    try {
      measurements.push({
        vector: await embed(root, item),
        seconds: (performance.now() - start) / 1000,
      });
    } catch (error) {
      measurements.push({
        error: error instanceof Error ? error.message : String(error),
        seconds: (performance.now() - start) / 1000,
      });
    }
    process.stdout.write(
      `Referência ${measurements.length}/${references.length}: ${item.id} (${item.mediaType})\n`,
    );
  }
  const report = {
    model: MODEL,
    device: DEVICE,
    seconds: (performance.now() - started) / 1000,
    ...buildEmbeddingReport(references, measurements, minCosine),
  };
  const reportPath = join(
    await prepareOutput(root, outputDirectory),
    "verify-report.json",
  );
  await checkOutputFile(reportPath);
  await writeFile(reportPath, JSON.stringify(report, null, 2) + "\n", {
    flush: true,
  });
  process.stdout.write(
    "ID | Tipo | Cosseno próprio | Vizinho mais próximo | Cosseno do vizinho | É o próprio | Folga | s\n",
  );
  for (const row of report.rows) {
    process.stdout.write(
      [
        row.id,
        row.mediaType,
        formatCosine(row.selfCosine),
        row.nearestId ?? "—",
        formatCosine(row.nearestCosine),
        row.nearestIsSelf === null ? "—" : row.nearestIsSelf ? "sim" : "não",
        formatCosine(row.margin),
        row.seconds.toFixed(2),
      ].join(" | ") + "\n",
    );
    if (row.error) process.stdout.write(`Erro em ${row.id}: ${row.error}\n`);
  }
  process.stdout.write(`Relatório: ${reportPath}\n`);
  if (!report.passed) {
    const failed = report.rows.filter((row) => !row.passed);
    throw new Error(
      `Gabarito reprovado em ${failed.length}/${references.length} referências. Cosseno mínimo: ${minCosine}. Cada referência deve ser seu próprio vizinho mais próximo, sem empate.`,
    );
  }
  process.stdout.write(`Gabarito aprovado (${references.length}).\n`);
  return new Set(references.map(({ mediaType }) => mediaType));
}

async function readOptional(path) {
  try {
    return await readFile(path);
  } catch (error) {
    if (error?.code !== "ENOENT") throw error;
    return null;
  }
}

async function prepareOutput(root, path) {
  const requested = resolve(path);
  if (isInside(root, requested))
    throw new Error("The output must be outside the Library.");
  const parent = await realpath(resolve(requested, ".."));
  if (isInside(root, parent))
    throw new Error("The output must be outside the Library.");
  await mkdir(requested, { recursive: true });
  const folder = await realpath(requested);
  if (isInside(root, folder))
    throw new Error("The output resolves inside the Library.");
  return folder;
}

async function checkOutputFile(path) {
  let stat;
  try {
    stat = await lstat(path);
  } catch (error) {
    if (error?.code !== "ENOENT") throw error;
    return;
  }
  if (!stat.isFile() || stat.nlink !== 1) {
    throw new Error(`Output must be a regular, unlinked file: ${path}`);
  }
}

async function loadProgress(path, items) {
  const completed = new Set();
  const existing = await readOptional(path);
  if (!existing) return completed;
  const completeLength = existing.lastIndexOf(10) + 1;
  const lines = existing
    .subarray(0, completeLength)
    .toString("utf8")
    .split("\n");
  for (const line of lines.filter(Boolean)) {
    const result = Result.parse(parseJson(line));
    normalizedEmbeddingVector(result.vector);
    if (!items.has(result.id) || completed.has(result.id)) {
      throw new Error(`Unexpected or repeated checkpoint: ${result.id}`);
    }
    completed.add(result.id);
  }
  if (completeLength < existing.length) await truncate(path, completeLength);
  return completed;
}

async function generate(
  root,
  refsText,
  references,
  workFile,
  outputDirectory,
  minCosine,
) {
  const workText = await readFile(workFile, "utf8");
  const work = Work.parse(parseJson(workText));
  uniqueIds(work.items);
  const acceptedTypes = await verify(
    root,
    references,
    minCosine,
    outputDirectory,
  );
  const { stdout: ffmpegVersion } = await execute(FFMPEG, ["-version"]);
  const output = await prepareOutput(root, outputDirectory);
  const checkpoint = join(output, "job.json");
  const results = join(output, "embeddings.jsonl");
  const report = join(output, "failures.jsonl");
  await Promise.all([checkpoint, results, report].map(checkOutputFile));
  const sourceStamp = process.env.POND_COLAB_SOURCE ?? "local";
  const identity = JSON.stringify({
    model: MODEL,
    device: DEVICE,
    sourceStamp,
    ffmpegVersion,
    work: digest(workText),
    references: digest(refsText),
  });
  const previous = await readOptional(checkpoint);
  if (previous && previous.toString("utf8") !== identity) {
    throw new Error(
      "The runtime or manifest changed. Use the original inputs or a new output folder.",
    );
  }
  if (!previous) {
    if (await readOptional(results))
      throw new Error("Existing output has no job manifest.");
    await writeFile(checkpoint, identity, { flag: "wx", flush: true });
  }
  const items = new Map(work.items.map((item) => [item.id, item]));
  const completed = await loadProgress(results, items);
  const failures = [];
  for (const type of mediaTypes) {
    for (const item of work.items.filter(
      ({ mediaType, id }) => mediaType === type && !completed.has(id),
    )) {
      if (!acceptedTypes.has(type)) {
        failures.push({
          id: item.id,
          mediaType: type,
          reason: "Modality missing from the reference set.",
        });
        continue;
      }
      let vector;
      try {
        vector = Array.from(await embed(root, item));
      } catch (error) {
        failures.push({
          id: item.id,
          mediaType: type,
          reason: error instanceof Error ? error.message : String(error),
        });
        continue;
      }
      await appendFile(
        results,
        JSON.stringify({ id: item.id, vector, model: MODEL }) + "\n",
        { flush: true },
      );
      completed.add(item.id);
      process.stdout.write(`${completed.size}/${items.size} ${item.id}\n`);
    }
  }
  await writeFile(
    report,
    failures.map((item) => JSON.stringify(item) + "\n").join(""),
    { flush: true },
  );
  process.stdout.write(
    `Salvos: ${completed.size}. Pendentes: ${failures.length}.\n`,
  );
}

async function main() {
  const { positionals, values } = parseArgs({
    allowPositionals: true,
    options: {
      version: { type: "boolean" },
      "min-cosine": { type: "string" },
      "report-dir": { type: "string" },
    },
  });
  const [mode, library, refsFile, workFile, outputDirectory] = positionals;
  if (values.version) {
    process.stdout.write(`${MODEL}\n`);
    return;
  }
  const rawThreshold = values["min-cosine"];
  const minCosine =
    rawThreshold === undefined ? DEFAULT_MIN_COSINE : Number(rawThreshold);
  if (
    (rawThreshold !== undefined && rawThreshold.trim() === "") ||
    !Number.isFinite(minCosine) ||
    minCosine < -1 ||
    minCosine > 1
  ) {
    throw new Error("--min-cosine precisa ser um número entre -1 e 1.");
  }
  if (
    !["cpu", "cuda"].includes(DEVICE) ||
    !library ||
    !refsFile ||
    (mode === "verify"
      ? positionals.length !== 3
      : mode !== "generate" ||
        positionals.length !== 5 ||
        values["report-dir"] !== undefined)
  ) {
    throw new Error(
      "Use verify <library> <references.json> [--report-dir <folder>] or generate <library> <references.json> <work.json> <output-folder>. Both accept --min-cosine <number>.",
    );
  }
  if (process.env.POND_COLAB_CACHE) env.cacheDir = process.env.POND_COLAB_CACHE;
  const root = await realpath(library);
  const refsText = await readFile(refsFile, "utf8");
  const references = References.parse(parseJson(refsText)).items;
  if (mode === "verify") {
    await verify(
      root,
      references,
      minCosine,
      values["report-dir"] ?? dirname(resolve(refsFile)),
    );
  } else {
    await generate(
      root,
      refsText,
      references,
      workFile,
      outputDirectory,
      minCosine,
    );
  }
}

await main();
