import { nativeTheme } from "electron";
import {
  BulkEditSchema,
  SetDerivedSchema,
} from "../../../shared/bulk-contracts";
import {
  MediaEmbeddingWorkSchema,
  SetMediaEmbeddingsSchema,
} from "../../../shared/media-embedding-contracts";
import { bulkEditSaves } from "../../core/bulk-saves";
import { executeBatch, withMutationScope } from "../../core/executor";
import {
  mediaEmbeddingWork,
  setMediaEmbeddings,
} from "../../core/media-embedding-work";
import { setDerived } from "../../core/set-derived";
import { recordBatchForUndo } from "../../core/undo";
import { getDb } from "../../db";
import { query } from "./params";

export const bulkQueries = {
  "saves.mediaEmbeddingWork": query(MediaEmbeddingWorkSchema, (input) =>
    mediaEmbeddingWork(input, nativeTheme.shouldUseDarkColors),
  ),
  "saves.setMediaEmbeddings": query(
    SetMediaEmbeddingsSchema,
    setMediaEmbeddings,
  ),
  "saves.setDerived": query(SetDerivedSchema, setDerived),
  "saves.bulkEdit": query(BulkEditSchema, (input) =>
    withMutationScope(async () =>
      bulkEditSaves(
        input,
        await getDb(),
        async (transactions) => {
          await executeBatch(transactions);
        },
        recordBatchForUndo,
      ),
    ),
  ),
};
