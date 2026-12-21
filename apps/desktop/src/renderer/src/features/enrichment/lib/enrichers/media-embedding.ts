import type { RawImage } from "@huggingface/transformers";
import {
  combinedMediaVector,
  mediaEmbeddingVersion,
  normalizedMediaVector,
} from "@shared/embeddings";
import {
  mediaEmbeddingKind,
  mediaEmbeddingSource,
} from "@shared/media-selection";
import { setMediaEmbedding } from "@/features/enrichment/state/media-embedding-store";
import { buildPondUrl, mediaSelectionOptions } from "@/features/saves/media";
import type { Save } from "@/features/saves/types";
import {
  mediaAudioEmbedding,
  mediaImageEmbedding,
  mediaVideoEmbedding,
} from "../clip";
import { loadImage } from "../image";
import { MAX_EMBEDDING_AUDIO_SAMPLES } from "../inference-client";
import type { VideoEmbeddingFrame } from "../inference-client";
import type { Enricher } from "../types";
import { decodeMono16k } from "../whisper";
import type { DecodeMono16kOptions } from "../whisper";

export const MEDIA_EMBEDDING_AUDIO_OPTIONS = {
  maxSamples: MAX_EMBEDDING_AUDIO_SAMPLES,
} as const satisfies DecodeMono16kOptions;

export const MEDIA_EMBEDDING_VIDEO_OPTIONS = {
  fps: 1,
  maxFrames: 32,
  maxDurationSeconds: 32,
} as const;

interface SampledVideo {
  frames: Array<VideoEmbeddingFrame>;
  duration: number;
}

interface VideoSampleOptions {
  fps: 1;
  maxFrames: 32;
  maxDurationSeconds: 32;
}

export interface MediaEmbeddingDependencies {
  loadImage(url: string): Promise<RawImage>;
  decodeAudio(
    url: string,
    options: DecodeMono16kOptions,
  ): Promise<Float32Array>;
  sampleVideo(
    url: string,
    options: VideoSampleOptions,
  ): Promise<SampledVideo | null>;
  embedImage(image: RawImage): Promise<Float32Array>;
  embedAudio(audio: Float32Array): Promise<Float32Array>;
  embedVideoFrames(
    frames: Array<VideoEmbeddingFrame>,
    duration: number,
  ): Promise<Float32Array>;
  persist(id: string, vector: Float32Array, model: string): Promise<void>;
}

async function rawImage(
  bytes: Uint8Array,
  mimeType: string,
): Promise<RawImage> {
  const { RawImage } = await import("@huggingface/transformers");
  return RawImage.fromBlob(
    new Blob([Uint8Array.from(bytes).buffer], { type: mimeType }),
  );
}

function isSampledDuration(value: unknown): value is number {
  return typeof value === "number";
}

async function sampleVideo(
  url: string,
  options: VideoSampleOptions,
): Promise<SampledVideo | null> {
  const result = await window.pond.query("video.sampleFrames", {
    src: url,
    maxFrames: options.maxFrames,
    strategy: "embedding",
  });
  if (
    !result.ok ||
    !isSampledDuration(result.duration) ||
    result.frames.length === 0
  ) {
    return null;
  }
  /** One frame at a time, so encoded blobs and their decoded copies don't pile up together. */
  const decoded: Array<VideoEmbeddingFrame> = [];
  for (const frame of result.frames) {
    decoded.push({
      image: await rawImage(frame.bytes, frame.mimeType),
      timestamp: frame.timestamp,
    });
  }
  return {
    frames: decoded,
    duration: Math.min(result.duration, options.maxDurationSeconds),
  };
}

const defaultDependencies: MediaEmbeddingDependencies = {
  loadImage,
  decodeAudio: decodeMono16k,
  sampleVideo,
  embedImage: mediaImageEmbedding,
  embedAudio: mediaAudioEmbedding,
  embedVideoFrames: mediaVideoEmbedding,
  persist: setMediaEmbedding,
};

/** Kept apart from the audio step so the decoded frames can be collected before audio decoding allocates its own buffers. */
async function embedVideoFrames(
  dependencies: MediaEmbeddingDependencies,
  url: string,
): Promise<Float32Array | null> {
  const sampled = await dependencies.sampleVideo(
    url,
    MEDIA_EMBEDDING_VIDEO_OPTIONS,
  );
  if (!sampled) return null;
  return normalizedMediaVector(
    await dependencies.embedVideoFrames(sampled.frames, sampled.duration),
  );
}

export function createMediaEmbeddingEnricher(
  dependencies: MediaEmbeddingDependencies,
): Enricher {
  return {
    id: "clip",
    enabled: (prefs) => prefs?.ai?.enableClip === true,
    eligible(save: Save) {
      if (save.status !== "complete" || save.deletedAt !== null) {
        return false;
      }
      if (!mediaEmbeddingKind(save, mediaSelectionOptions())) {
        return false;
      }
      return save.clipModel !== mediaEmbeddingVersion();
    },
    async run(save: Save) {
      const source = mediaEmbeddingSource(save, mediaSelectionOptions());
      if (!source) return null;
      const { kind, file } = source;
      const url = buildPondUrl(save.id, file);

      let vector: Float32Array;
      if (kind === "image") {
        vector = await dependencies.embedImage(
          await dependencies.loadImage(url),
        );
      } else if (kind === "audio") {
        const audio = await dependencies.decodeAudio(
          url,
          MEDIA_EMBEDDING_AUDIO_OPTIONS,
        );
        vector = await dependencies.embedAudio(audio);
      } else {
        const frameVector = await embedVideoFrames(dependencies, url);
        if (!frameVector) return null;
        let audio: Float32Array | null = null;
        try {
          audio = await dependencies.decodeAudio(
            url,
            MEDIA_EMBEDDING_AUDIO_OPTIONS,
          );
        } catch {
          /** Video containers without a decodable audio track remain searchable by frames. */
        }
        vector = audio
          ? combinedMediaVector(
              frameVector,
              normalizedMediaVector(await dependencies.embedAudio(audio)),
            )
          : frameVector;
      }

      const normalized = normalizedMediaVector(vector);
      const model = mediaEmbeddingVersion();
      await dependencies.persist(save.id, normalized, model);
      return { optimistic: { clipModel: model } };
    },
  };
}

export const mediaEmbeddingEnricher =
  createMediaEmbeddingEnricher(defaultDependencies);
