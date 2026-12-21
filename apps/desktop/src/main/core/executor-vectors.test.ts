import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { saves } from "@pond/schema/db";
import type { NewSave } from "@pond/schema/db";
import Database from "better-sqlite3";
import { eq } from "drizzle-orm";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import {
  embeddingDimensions,
  mediaEmbeddingVersion,
  textEmbeddingVersion,
} from "../../shared/embeddings";
import type { MediaEmbeddingWork } from "../../shared/media-embedding-contracts";
import { closeDb, getDb } from "../db";
import { bulkQueries } from "../ipc/queries/bulk";
import { invalidatePaths, resolvePaths } from "../paths";
import { embeddingInputFingerprint } from "./embedding-input";
import { executeBatch } from "./executor";
import { mediaEmbeddingWork } from "./media-embedding-work";
import { undoLatest } from "./undo";
import { knnVec } from "./vec-index";

function nativeAvailable(): boolean {
  try {
    new Database(":memory:").close();
    return true;
  } catch (error) {
    if (process.versions.electron) throw error;
    return false;
  }
}

const unit = Array.from({ length: embeddingDimensions() }, (_, at) =>
  at === 0 ? 1 : 0,
);
const VECTORS = {
  embedding: unit,
  embeddingModel: textEmbeddingVersion(),
  clipEmbedding: unit,
  clipModel: mediaEmbeddingVersion(),
} satisfies Partial<NewSave>;
const CLEARED = {
  embedding: null,
  embeddingModel: null,
  clipEmbedding: null,
  clipModel: null,
} satisfies Partial<NewSave>;

function write(before: Partial<NewSave>, patch: Partial<NewSave>) {
  return executeBatch([
    {
      kind: "update",
      model: "save",
      id: "photo",
      before,
      patch,
      meta: { actor: "user", actorReason: "test:vectors" },
    },
  ]);
}

function readMediaWork(input: MediaEmbeddingWork) {
  return mediaEmbeddingWork(input, false);
}

describe.skipIf(!nativeAvailable())("vector index and Save edits", () => {
  let root = "";
  beforeAll(() => {
    root = mkdtempSync(join(tmpdir(), "pond-executor-vectors-"));
    invalidatePaths();
    resolvePaths(join(root, "Vectors.pond"), root);
  });
  afterAll(() => {
    closeDb();
    invalidatePaths();
    try {
      rmSync(root, { recursive: true, force: true });
    } catch (error) {
      /** Pond keeps `global.db` open until the process ends, and Windows can't delete an open file. */
      if (process.platform !== "win32") throw error;
    }
  });

  it("drops vectors an edit clears and puts back the ones an undo restores", async () => {
    const db = await getDb();
    await executeBatch([
      {
        kind: "create",
        model: "save",
        id: "photo",
        data: {
          id: "photo",
          source: "local",
          sourceId: "photo",
          url: "pond:local/photo",
          status: "complete",
        },
      },
    ]);
    const indexed = () =>
      (["text", "clip"] as const).filter(
        (kind) => knnVec(db.$raw, kind, unit, 1).length > 0,
      );

    await write(CLEARED, VECTORS);
    expect(indexed()).toEqual(["text", "clip"]);
    await write(VECTORS, CLEARED);
    expect(indexed()).toEqual([]);
    await write(CLEARED, VECTORS);
    expect(indexed()).toEqual(["text", "clip"]);
  });

  it("clears the recorded embedding input when an edit changes the embedded text", async () => {
    const db = await getDb();
    const stored = () => {
      const row = db.select().from(saves).where(eq(saves.id, "photo")).get();
      if (!row) throw new Error("the edited Save is missing");
      return row;
    };
    const input = embeddingInputFingerprint(stored());
    db.update(saves)
      .set({ embeddingInput: input })
      .where(eq(saves.id, "photo"))
      .run();

    const [rated] = await write({ rating: null }, { rating: 4 });
    expect(rated?.data).toEqual({ rating: 4 });
    expect(stored().embeddingInput).toBe(input);

    const [renamed] = await write({ title: null }, { title: "Glaze tests" });
    expect(renamed?.data).toEqual({
      title: "Glaze tests",
      embeddingInput: null,
    });
    expect(stored()).toMatchObject({
      embeddingModel: textEmbeddingVersion(),
      embeddingInput: null,
    });
  });

  it("lists media work, applies normalized vectors, and restores the index on Undo", async () => {
    const fixtures = [
      {
        id: "work-a-text",
        mediaType: "document",
        path: "notes.pdf",
        mimeType: "application/pdf",
      },
      {
        id: "work-b-image",
        mediaType: "image",
        path: "photo.jpg",
        mimeType: "image/jpeg",
      },
      {
        id: "work-c-audio",
        mediaType: "audio",
        path: "track.wav",
        mimeType: "audio/wav",
      },
      {
        id: "work-d-trash",
        mediaType: "video",
        path: "clip.mp4",
        mimeType: "video/mp4",
      },
    ] as const;
    await executeBatch(
      fixtures.map(({ id, mediaType, path, mimeType }) => ({
        kind: "create",
        model: "save",
        id,
        data: {
          id,
          source: "local",
          sourceId: id,
          url: "",
          status: "complete",
          mediaType,
          files: [{ kind: "media", path, mimeType, size: 1, sha256: "digest" }],
        },
      })),
    );
    await executeBatch([{ kind: "trash", model: "save", id: "work-d-trash" }]);
    const id = "work-b-image";
    const model = mediaEmbeddingVersion();
    const writeMedia = bulkQueries["saves.setMediaEmbeddings"];
    const input = {
      model,
      items: [{ id, vector: unit.map((value) => value * 4) }],
    };
    const source = {
      id,
      mediaType: "image",
      path: `items/${id}.info/photo.jpg`,
      sha256: "digest",
    };
    await expect(readMediaWork({ cursor: "work-", limit: 1 })).resolves.toEqual(
      {
        model,
        items: [],
        nextCursor: "work-a-text",
      },
    );
    await expect(
      readMediaWork({ cursor: "work-a-text", limit: 1 }),
    ).resolves.toEqual({
      model,
      items: [source],
      nextCursor: id,
    });
    await expect(
      writeMedia({
        ...input,
        items: [...input.items, { id: "work-d-trash", vector: unit }],
      }),
    ).rejects.toThrow("Trash");
    await expect(
      writeMedia({
        ...input,
        items: [...input.items, { id: "missing", vector: unit }],
      }),
    ).rejects.toThrow("no longer available");
    const db = await getDb();
    const row = () => db.select().from(saves).where(eq(saves.id, id)).get();
    expect(row()?.clipEmbedding).toBeNull();
    await expect(writeMedia(input)).resolves.toMatchObject({
      changed: 1,
      undoId: expect.any(String),
    });
    expect(row()).toMatchObject({ clipModel: model, clipEmbedding: unit });
    expect(knnVec(db.$raw, "clip", unit, 10)).toContainEqual(
      expect.objectContaining({ id }),
    );
    await expect(readMediaWork({ referenceIds: [id] })).resolves.toEqual({
      model,
      items: [{ ...source, vector: unit }],
      nextCursor: null,
    });
    await expect(
      readMediaWork({ cursor: "work-a-text", limit: 1 }),
    ).resolves.toMatchObject({
      items: [{ id: "work-c-audio", mediaType: "audio" }],
      nextCursor: null,
    });
    await expect(undoLatest()).resolves.toMatchObject({ ok: true });
    expect(row()?.clipEmbedding).toBeNull();
    expect(knnVec(db.$raw, "clip", unit, 10)).not.toContainEqual(
      expect.objectContaining({ id }),
    );
    await expect(readMediaWork({ referenceIds: [id] })).rejects.toThrow(
      "No current media embedding",
    );
  });
});
