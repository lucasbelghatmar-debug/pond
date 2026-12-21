import type { TweetCover } from "@pond/schema/db";
import { webTypeKey } from "@pond/schema/media-type";
import {
  classifyLibraryFile,
  requiresGeneratedImagePreview,
  typeLabelForPath,
} from "@shared/file-format";
import {
  isAuxiliaryFile,
  pickTweetScreenshot,
  selectMediaUnits,
  selectOriginalMediaUnits,
  selectPrimaryFile,
  selectPrimaryUnit,
} from "@shared/media-selection";
import type {
  MediaSelectionOptions,
  MediaSelectionUnit,
} from "@shared/media-selection";
export { deriveTypeKind, isImageFile } from "@shared/media-selection";
import {
  ARTICLE_KIND,
  isPostRenderKind,
  isTextCardThumbnailPath,
  isThumbnailKind,
  POSTER_KIND,
  rendersPostCard,
  THUMBNAIL_DARK_KIND,
  THUMBNAIL_KIND,
} from "@shared/save-file-names";
import {
  RENDER_TEXT_COVER_VERSION,
  textCoverVersionFromRawJson,
} from "@shared/text-card";
import { hasArchive } from "@/features/saves/lib/media/archive";
import { richFilePreviewKind } from "@/features/saves/lib/media/rich-file-preview";
import {
  buildPondUrl,
  previewThumbUrlFor,
  previewUrlFor,
} from "@/features/saves/lib/media/url";
import {
  arenaBlockClass,
  isTextOnlyAsideFromCover,
  textBodyForSave,
} from "@/features/saves/lib/text";
import type { Save, SaveFile } from "@/features/saves/types";
import { resolveCurrentTheme } from "@/shared/hooks/use-resolved-theme";
import type { ResolvedTheme } from "@/shared/hooks/use-resolved-theme";
import { getPrefsSnapshot } from "@/shared/state/prefs";

export interface MediaUnit {
  key: string;
  url: string;
  isVideo: boolean;
  posterUrl?: string;
  posterKey?: string;
  /** The poster is not derived from the video file: a platform cover or the post's separate cover image. The viewer must not paint it as a video frame. */
  posterIsCrossFile?: boolean;
  requiresGeneratedPreview?: boolean;
}

export interface MediaPickOptions {
  theme?: ResolvedTheme;
  tweetCover?: TweetCover;
}

function resolveCurrentTweetCover(): TweetCover {
  return getPrefsSnapshot()?.preferences?.tweetCover ?? "media";
}

export function mediaSelectionOptions(
  opts: MediaPickOptions = {},
): MediaSelectionOptions {
  return {
    theme: opts.theme ?? resolveCurrentTheme(),
    tweetCover: opts.tweetCover ?? resolveCurrentTweetCover(),
  };
}

export function buildMediaUnits(
  save: Save,
  opts: MediaPickOptions = {},
): Array<MediaUnit> {
  return selectMediaUnits(save, mediaSelectionOptions(opts)).map((unit) =>
    toMediaUnit(save.id, unit),
  );
}

function toMediaUnit(id: string, unit: MediaSelectionUnit): MediaUnit {
  const { file, poster, ...flags } = unit;
  return {
    ...flags,
    key: file.path,
    url: buildPondUrl(id, file),
    ...(poster && {
      posterUrl: buildPondUrl(id, poster),
      posterKey: poster.path,
    }),
  };
}

export function buildOriginalMediaUnits(save: Save): Array<MediaUnit> {
  return selectOriginalMediaUnits(save).map((unit) =>
    toMediaUnit(save.id, unit),
  );
}

export function pickPrimaryUnit(
  save: Save,
  opts: MediaPickOptions = {},
): MediaUnit | null {
  const unit = selectPrimaryUnit(save, mediaSelectionOptions(opts));
  return unit ? toMediaUnit(save.id, unit) : null;
}

export function pickCardUnit(
  save: Save,
  opts: MediaPickOptions = {},
): MediaUnit | null {
  const mode = opts.tweetCover ?? resolveCurrentTweetCover();
  if (mode === "screenshot") {
    const screenshot = pickTweetScreenshot(
      save,
      opts.theme ?? resolveCurrentTheme(),
    );
    if (screenshot) {
      return {
        key: screenshot.path,
        url: buildPondUrl(save.id, screenshot),
        isVideo: false,
      };
    }
  }

  const thumbnail = pickThumbnailFile(save, opts.theme);
  if (thumbnail) {
    const unit: MediaUnit = {
      key: thumbnail.path,
      url: buildPondUrl(save.id, thumbnail),
      isVideo: false,
    };
    if (requiresGeneratedImagePreview(thumbnail.path)) {
      unit.requiresGeneratedPreview = true;
    }
    return unit;
  }

  const primary = pickPrimaryUnit(save, opts);
  if (primary) return primary;

  const poster = (save.files ?? []).find((file) => file.kind === POSTER_KIND);
  if (poster) {
    return {
      key: poster.path,
      url: buildPondUrl(save.id, poster),
      isVideo: false,
    };
  }

  const previewable = (save.files ?? []).find((file) => {
    if (isAuxiliaryFile(file)) return false;
    const kind = classifyLibraryFile(file.path, file.mimeType).previewKind;
    return (
      kind === "audio" ||
      kind === "pdf" ||
      kind === "font" ||
      kind === "generic"
    );
  });
  return previewable
    ? {
        key: previewable.path,
        url: buildPondUrl(save.id, previewable),
        isVideo: false,
        requiresGeneratedPreview: true,
      }
    : null;
}

/** The card still and the hover playback media are separate picks: whatever resting image was selected, a local browser-renderable video still plays on hover. */
export function pickHoverVideoUnit(
  cardUnit: MediaUnit | null,
  mediaUnits: Array<MediaUnit>,
): MediaUnit | null {
  if (!cardUnit) return null;
  if (cardUnit.isVideo) return cardUnit;
  return mediaUnits.find((unit) => unit.isVideo) ?? null;
}

export function detailsPreviewUrl(unit: MediaUnit | null): string | null {
  if (!unit) return null;
  if (unit.isVideo) return unit.posterUrl ?? null;
  return unit.requiresGeneratedPreview
    ? previewThumbUrlFor(unit.url, 560)
    : unit.url;
}

/** Full-size URL of the image the Save's Library card shows, or null when the card draws a live file preview instead. */
export function cardThumbnailUrl(
  save: Save,
  opts: MediaPickOptions = {},
): string | null {
  const hasThumbnail = (save.files ?? []).some((file) =>
    isThumbnailKind(file.kind),
  );
  if (!hasThumbnail && richFilePreviewKind(pickPrimaryFile(save, opts))) {
    return null;
  }
  const unit = pickCardUnit(save, opts);
  if (!unit) return null;
  if (unit.isVideo) return unit.posterUrl ?? null;
  return unit.requiresGeneratedPreview ? previewUrlFor(unit.url) : unit.url;
}

export function pickPrimaryFile(
  save: Save,
  opts: MediaPickOptions = {},
): SaveFile | null {
  return selectPrimaryFile(save, mediaSelectionOptions(opts));
}

function pickThumbnailFile(
  save: Save,
  theme: ResolvedTheme | undefined,
): SaveFile | null {
  const files = save.files ?? [];
  const profile = save.rawJson?.capture?.extras?.profile !== undefined;
  const hasOriginal = files.some(
    (file) => !isAuxiliaryFile(file) || isPostRenderKind(file.kind),
  );
  const usable = (file: SaveFile) =>
    isThumbnailKind(file.kind) &&
    (profile || !hasOriginal || !isTextCardThumbnailPath(file.path));
  const resolved = theme ?? resolveCurrentTheme();
  const preferred = resolved === "dark" ? THUMBNAIL_DARK_KIND : THUMBNAIL_KIND;
  const other = resolved === "dark" ? THUMBNAIL_KIND : THUMBNAIL_DARK_KIND;
  return (
    files.find((file) => file.kind === preferred && usable(file)) ??
    files.find((file) => file.kind === other && usable(file)) ??
    null
  );
}

export function needsTextCover(save: Save): boolean {
  if (rendersPostCard(save.source)) return false;
  if (hasArchive(save)) return false;
  if (!textBodyForSave(save)) return false;
  if (!isTextOnlyAsideFromCover(save)) return false;
  const hasThumb = (save.files ?? []).some((file) =>
    isThumbnailKind(file.kind),
  );
  if (!hasThumb) return true;
  return textCoverVersionFromRawJson(save.rawJson) < RENDER_TEXT_COVER_VERSION;
}

export function deriveTypeLabel(
  file: SaveFile | null,
  save: Save,
): string | null {
  if (save.rawJson?.capture?.extras?.profile) return "Profile";
  if (save.source === "web") {
    return webTypeKey(save) === "product" ? "Product" : "Web";
  }
  if (save.source === "github") return "Repository";
  if (save.files.some((f) => f.kind === ARTICLE_KIND)) return "Article";
  if (arenaBlockClass(save) === "text") return "Text";
  if (
    !file &&
    !hasArchive(save) &&
    textBodyForSave(save).length > 0 &&
    isTextOnlyAsideFromCover(save)
  ) {
    return "Text";
  }
  const extensionLabel = file ? typeLabelForPath(file.path) : null;
  if (extensionLabel) return extensionLabel;
  const subtype = file?.mimeType?.split("/")[1]?.split(";")[0];
  if (subtype) return subtype.toUpperCase();
  const media = save.mediaType?.toLowerCase();
  if (media === "text") return "Text";
  if (media === "video") return "Video";
  if (media === "image") return "Image";
  if (media === "link") return "Website";
  if (save.mediaType) return save.mediaType.toUpperCase();
  return save.url ? "Link" : null;
}
