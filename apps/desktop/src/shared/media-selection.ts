import type { Save, SaveFile, TweetCover } from "@pond/schema/db";
import {
  classifyLibraryFile,
  requiresGeneratedImagePreview,
} from "./file-format";
import { isVideoFile } from "./media-index";
import { posterIsCrossFile } from "./poster-policy";
import { isArchiveFile } from "./save-file-names";
import {
  isAuxiliaryKind,
  isOriginalImageKind,
  isPostRenderKind,
  rendersPostCard,
} from "./save-file-names";

type MediaSave = Pick<Save, "id" | "source" | "files" | "mediaType" | "url"> &
  Partial<Pick<Save, "rawJson">>;

export interface MediaSelectionOptions {
  theme: "light" | "dark";
  tweetCover: TweetCover;
}

export interface MediaSelectionUnit {
  file: SaveFile;
  isVideo: boolean;
  poster?: SaveFile;
  posterIsCrossFile?: boolean;
  requiresGeneratedPreview?: boolean;
}

const TWEET_SCREENSHOT_LIGHT_KIND = "tweet_screenshot_light";
const TWEET_SCREENSHOT_DARK_KIND = "tweet_screenshot_dark";

function isRenderableVideoFile(file: SaveFile): boolean {
  return (
    isVideoFile(file) &&
    classifyLibraryFile(file.path, file.mimeType).previewKind === "video"
  );
}

export function selectMediaUnits(
  save: MediaSave,
  opts: MediaSelectionOptions,
): Array<MediaSelectionUnit> {
  const units = selectOriginalMediaUnits(save);
  if (units.length > 0) return units;

  const screenshot = pickTweetScreenshot(save, opts.theme);
  return screenshot
    ? [
        {
          file: screenshot,
          isVideo: false,
        },
      ]
    : [];
}

/** The Save's own photos and videos, without the rendered post card that stands in for text-only posts. */
export function selectOriginalMediaUnits(
  save: MediaSave,
): Array<MediaSelectionUnit> {
  const allFiles = save.files ?? [];
  const posters = allFiles.filter((f) => f.kind === "poster");
  const files = allFiles.filter(
    (f) =>
      !isAuxiliaryKind(f.kind) &&
      !isArchiveFile(f) &&
      !isPostRenderKind(f.kind),
  );

  const videos = files.filter(isRenderableVideoFile);
  const images = files.filter(isImageFile);

  /** A harvested post ships a cover image beside a lone video; every file in a local Save is one the user chose. */
  const imageIsCover =
    images.length === 0 || (images.length === 1 && save.source !== "local");
  if (videos.length === 1 && imageIsCover) {
    const video = videos[0];
    if (!video) return [];
    const poster = posters[0] ?? images[0];
    const unit: MediaSelectionUnit = {
      file: video,
      isVideo: true,
    };
    if (poster) {
      unit.poster = poster;
      if (posterIsCrossFile(poster, save.source)) {
        unit.posterIsCrossFile = true;
      }
    }
    return [unit];
  }

  const units: Array<MediaSelectionUnit> = [];
  let videoSeen = 0;
  for (const f of files) {
    if (isRenderableVideoFile(f)) {
      const poster = posters[videoSeen] ?? posters[0];
      const unit: MediaSelectionUnit = {
        file: f,
        isVideo: true,
      };
      if (poster) {
        unit.poster = poster;
        if (posterIsCrossFile(poster, save.source)) {
          unit.posterIsCrossFile = true;
        }
      }
      units.push(unit);
      videoSeen++;
    } else if (isImageFile(f)) {
      const unit: MediaSelectionUnit = {
        file: f,
        isVideo: false,
      };
      if (requiresGeneratedImagePreview(f.path)) {
        unit.requiresGeneratedPreview = true;
      }
      units.push(unit);
    }
  }
  return units;
}

export function selectPrimaryUnit(
  save: MediaSave,
  opts: MediaSelectionOptions,
): MediaSelectionUnit | null {
  const mode = opts.tweetCover;
  const screenshot = pickTweetScreenshot(save, opts.theme);
  if (screenshot && mode === "screenshot") {
    return {
      file: screenshot,
      isVideo: false,
    };
  }

  const units = selectMediaUnits(save, opts);
  const video = units.find((u) => u.isVideo);
  if (video) return video;
  return units[0] ?? null;
}

export function selectPrimaryFile(
  save: MediaSave,
  opts: MediaSelectionOptions,
): SaveFile | null {
  const files = save.files ?? [];
  const unit = selectPrimaryUnit(save, opts);
  return (
    files.find((file) => file.path === unit?.file.path) ??
    files.find((file) => !isAuxiliaryFile(file)) ??
    null
  );
}

export function isAuxiliaryFile(file: SaveFile): boolean {
  return (
    isAuxiliaryKind(file.kind) ||
    isArchiveFile(file) ||
    isPostRenderKind(file.kind)
  );
}

export function pickTweetScreenshot(
  save: MediaSave,
  theme: MediaSelectionOptions["theme"],
): SaveFile | null {
  if (!rendersPostCard(save.source)) return null;
  if (save.rawJson?.capture?.extras?.profile) return null;
  const files = save.files ?? [];
  const resolved = theme;
  const preferredKind =
    resolved === "light"
      ? TWEET_SCREENSHOT_LIGHT_KIND
      : TWEET_SCREENSHOT_DARK_KIND;
  const otherKind =
    resolved === "light"
      ? TWEET_SCREENSHOT_DARK_KIND
      : TWEET_SCREENSHOT_LIGHT_KIND;
  return (
    files.find((f) => f.kind === preferredKind) ??
    files.find((f) => f.kind === otherKind) ??
    null
  );
}

export function isImageFile(file: SaveFile): boolean {
  if (isOriginalImageKind(file.kind)) return true;
  const previewKind = classifyLibraryFile(file.path, file.mimeType).previewKind;
  return previewKind === "direct-image" || previewKind === "native-image";
}

type TypeKind =
  | "image"
  | "video"
  | "audio"
  | "font"
  | "link"
  | "text"
  | "doc"
  | "other";

export function deriveTypeKind(
  file: SaveFile | null,
  save: MediaSave,
): TypeKind {
  if (save.source === "web") return "link";

  if (file) {
    const format = classifyLibraryFile(file.path, file.mimeType);
    if (format.mediaType === "image") return "image";
    if (format.mediaType === "video") return "video";
    if (format.mediaType === "audio") return "audio";
    if (format.mediaType === "font") return "font";
    if (format.mediaType === "document") return "doc";
    if (format.mediaType === "text") return "text";
    if (isOriginalImageKind(file.kind)) return "image";
  }

  const media = save.mediaType?.toLowerCase();
  if (media === "text") return "text";
  if (media === "image") return "image";
  if (media === "video") return "video";
  if (media === "audio") return "audio";
  if (media === "document") return "doc";
  if (media === "font") return "font";
  if (media === "file") return "other";
  if (media === "link") return "link";

  return save.url ? "link" : "other";
}

export function mediaEmbeddingKind(
  save: MediaSave,
  opts: MediaSelectionOptions,
) {
  const kind =
    save.mediaType === "image" ||
    save.mediaType === "audio" ||
    save.mediaType === "video"
      ? save.mediaType
      : deriveTypeKind(selectPrimaryFile(save, opts), save);
  return kind === "image" || kind === "audio" || kind === "video" ? kind : null;
}

export function mediaEmbeddingSource(
  save: MediaSave,
  opts: MediaSelectionOptions,
) {
  const kind = mediaEmbeddingKind(save, opts);
  if (!kind) return null;
  const unit = selectPrimaryUnit(save, opts);
  const file =
    kind === "image"
      ? unit?.isVideo
        ? unit.poster
        : unit?.file
      : kind === "video" && unit?.isVideo
        ? unit.file
        : selectPrimaryFile(save, opts);
  return file ? { kind, file } : null;
}
