import { z } from "zod";
import {
  embeddingDimensions,
  mediaEmbeddingVersion,
  normalizedEmbeddingVector,
} from "./embeddings";
import type { UndoableChange } from "./query-contracts-shared";

const SaveId = z.string().trim().min(1).max(200);
const Vector = z
  .array(z.number())
  .length(embeddingDimensions())
  .refine((vector) => {
    try {
      normalizedEmbeddingVector(vector);
      return true;
    } catch {
      return false;
    }
  }, "Provide a vector with finite, nonzero magnitude.");

export const SetMediaEmbeddingsSchema = z.strictObject({
  model: z.literal(mediaEmbeddingVersion()),
  items: z
    .array(z.strictObject({ id: SaveId, vector: Vector }))
    .min(1)
    .max(100)
    .refine(
      (items) => new Set(items.map(({ id }) => id)).size === items.length,
      "Provide each Save ID once.",
    ),
});

export const MediaEmbeddingWorkSchema = z.union([
  z.strictObject({
    cursor: SaveId.optional(),
    limit: z.number().int().min(1).max(100).default(100),
  }),
  z.strictObject({
    referenceIds: z
      .array(SaveId)
      .min(1)
      .max(20)
      .refine(
        (ids) => new Set(ids).size === ids.length,
        "Provide each reference Save ID once.",
      ),
  }),
]);

export type SetMediaEmbeddings = z.infer<typeof SetMediaEmbeddingsSchema>;
export type MediaEmbeddingWork = z.infer<typeof MediaEmbeddingWorkSchema>;

export interface MediaEmbeddingFile {
  id: string;
  mediaType: "image" | "video" | "audio";
  path: string;
  sha256: string;
}

export interface MediaEmbeddingWorkResult {
  model: string;
  items: Array<MediaEmbeddingFile & { vector?: Array<number> }>;
  nextCursor: string | null;
}

export interface MediaEmbeddingQueryInputs {
  "saves.mediaEmbeddingWork": z.input<typeof MediaEmbeddingWorkSchema>;
  "saves.setMediaEmbeddings": SetMediaEmbeddings;
}

export interface MediaEmbeddingQueryResults {
  "saves.mediaEmbeddingWork": MediaEmbeddingWorkResult;
  "saves.setMediaEmbeddings": { changed: number } & UndoableChange;
}
