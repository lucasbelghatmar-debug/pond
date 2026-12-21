export const EMBEDDING_AUDIO_SAMPLE_RATE = 16_000;
export const MAX_EMBEDDING_AUDIO_SAMPLES = EMBEDDING_AUDIO_SAMPLE_RATE * 30;
export const MAX_EMBEDDING_VIDEO_FRAMES = 32;
export const MAX_EMBEDDING_VIDEO_DURATION_SECONDS = 32;

export function embeddingFrameTimestamps(
  durationSec: number,
  maxFrames = MAX_EMBEDDING_VIDEO_FRAMES,
): Array<number> {
  if (!Number.isFinite(durationSec) || durationSec <= 0) return [];
  const cappedDuration = Math.min(
    durationSec,
    MAX_EMBEDDING_VIDEO_DURATION_SECONDS,
  );
  const count = Math.min(
    Math.max(1, Math.floor(maxFrames)),
    Math.max(1, Math.ceil(cappedDuration)),
  );
  return Array.from({ length: count }, (_, index) => index);
}

export function embeddingFrameArgs(
  file: string,
  frameCount: number,
  output: string,
): Array<string> {
  return [
    "-threads",
    "2",
    "-i",
    file,
    "-vf",
    "fps=1:start_time=0:round=up:eof_action=pass,scale=384:384:force_original_aspect_ratio=increase,crop=384:384",
    "-vsync",
    "vfr",
    "-frames:v",
    String(frameCount),
    "-q:v",
    "4",
    "-start_number",
    "0",
    output,
  ];
}

export function audioSampleArgs(
  file: string,
  maxSamples: number,
  offsetSeconds: number,
  sampleRate = EMBEDDING_AUDIO_SAMPLE_RATE,
): Array<string> {
  return [
    "-nostdin",
    "-hide_banner",
    "-loglevel",
    "error",
    "-threads",
    "1",
    "-ss",
    String(offsetSeconds),
    "-i",
    file,
    "-t",
    String((maxSamples + 1) / sampleRate),
    "-vn",
    "-sn",
    "-dn",
    "-ac",
    "1",
    "-ar",
    String(sampleRate),
    "-f",
    "f32le",
    "pipe:1",
  ];
}
