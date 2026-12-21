import { resolveAppearance, saves } from "@pond/schema/db";
import type { Transaction } from "@pond/schema/tx";
import { and, asc, eq, gt, inArray, isNull, sql } from "drizzle-orm";
import {
  embeddingDimensions,
  mediaEmbeddingVersion,
  normalizedEmbeddingVector,
} from "../../shared/embeddings";
import type {
  MediaEmbeddingFile,
  MediaEmbeddingWork,
  MediaEmbeddingWorkResult,
  SetMediaEmbeddings,
} from "../../shared/media-embedding-contracts";
import { mediaEmbeddingSource } from "../../shared/media-selection";
import type { MediaSelectionOptions } from "../../shared/media-selection";
import { getDb } from "../db";
import { PondError } from "../lib/pond-error";
import { executeBatch, withMutationScope } from "./executor";
import { getPrefs } from "./prefs";
import { recordBatchForUndo } from "./undo";

const mediaColumns = {
  id: saves.id,
  source: saves.source,
  files: saves.files,
  url: saves.url,
  rawJson: saves.rawJson,
  mediaType: saves.mediaType,
};

function mediaFile(
  row: Pick<typeof saves.$inferSelect, keyof typeof mediaColumns>,
  options: MediaSelectionOptions,
): MediaEmbeddingFile | null {
  const source = mediaEmbeddingSource(row, options);
  if (!source) return null;
  const segments = [`${row.id}.info`, ...source.file.path.split("/")];
  if (
    row.id.includes("/") ||
    segments.some(
      (segment) =>
        segment.length === 0 ||
        segment === "." ||
        segment === ".." ||
        /[\\:]/.test(segment),
    )
  )
    return null;
  return {
    id: row.id,
    mediaType: source.kind,
    path: ["items", ...segments].join("/"),
    sha256: source.file.sha256,
  };
}

export function mediaEmbeddingWork(
  input: MediaEmbeddingWork,
  systemPrefersDark: boolean,
): Promise<MediaEmbeddingWorkResult> {
  return withMutationScope(async () => {
    const model = mediaEmbeddingVersion();
    const db = await getDb();
    const prefs = await getPrefs();
    const options = {
      theme: resolveAppearance(prefs, systemPrefersDark),
      tweetCover: prefs.preferences.tweetCover,
    };
    const active = and(eq(saves.status, "complete"), isNull(saves.deletedAt));
    if ("referenceIds" in input) {
      const rows = db
        .select({ ...mediaColumns, vector: saves.clipEmbedding })
        .from(saves)
        .where(
          and(
            active,
            eq(saves.clipModel, model),
            inArray(saves.id, input.referenceIds),
          ),
        )
        .all();
      const byId = new Map(rows.map((row) => [row.id, row]));
      const items = input.referenceIds.map((id) => {
        const row = byId.get(id);
        const file = row && mediaFile(row, options);
        if (
          !file ||
          !row?.vector ||
          row.vector.length !== embeddingDimensions()
        ) {
          throw new PondError(
            "invalid_request",
            `No current media embedding and source file for Save ${id}.`,
          );
        }
        return { ...file, vector: row.vector };
      });
      return { model, items, nextCursor: null };
    }
    const rows = db
      .select(mediaColumns)
      .from(saves)
      .where(
        and(
          active,
          input.cursor === undefined ? undefined : gt(saves.id, input.cursor),
          sql`(${saves.clipModel} IS NOT ${model} OR
        COALESCE(json_array_length(${saves.clipEmbedding}), 0) != ${embeddingDimensions()})`,
        ),
      )
      .orderBy(asc(saves.id))
      .limit(input.limit + 1)
      .all();
    const page = rows.slice(0, input.limit);
    const items = page.flatMap((row) => mediaFile(row, options) ?? []);
    const nextCursor =
      rows.length > input.limit ? (page.at(-1)?.id ?? null) : null;
    return { model, items, nextCursor };
  });
}

export function setMediaEmbeddings(input: SetMediaEmbeddings) {
  return withMutationScope(async () => {
    const db = await getDb();
    const rows = db
      .select({
        id: saves.id,
        deletedAt: saves.deletedAt,
        clipModel: saves.clipModel,
        clipEmbedding: saves.clipEmbedding,
      })
      .from(saves)
      .where(
        inArray(
          saves.id,
          input.items.map(({ id }) => id),
        ),
      )
      .all();
    const byId = new Map(rows.map((row) => [row.id, row]));
    const transactions: Array<Transaction> = [];
    for (const item of input.items) {
      const row = byId.get(item.id);
      if (!row)
        throw new PondError(
          "invalid_request",
          "A selected Save is no longer available.",
        );
      if (row.deletedAt)
        throw new PondError(
          "invalid_request",
          "Restore selected Saves from the Trash before editing them.",
        );
      const clipEmbedding = normalizedEmbeddingVector(item.vector);
      if (
        row.clipModel === input.model &&
        row.clipEmbedding?.length === clipEmbedding.length &&
        clipEmbedding.every(
          (value, index) => value === row.clipEmbedding?.[index],
        )
      )
        continue;
      transactions.push({
        kind: "update",
        model: "save",
        id: row.id,
        before: { clipModel: row.clipModel, clipEmbedding: row.clipEmbedding },
        patch: { clipModel: input.model, clipEmbedding },
        meta: { actor: "agent", actorReason: "agent:set-media-embeddings" },
      });
    }
    await executeBatch(transactions);
    return {
      changed: transactions.length,
      undoId: recordBatchForUndo(transactions),
    };
  });
}
