import { normalizedEmbeddingVector } from "../src/shared/embeddings.ts";

function dot(left, right) {
  const value = left.reduce(
    (sum, coordinate, index) => sum + coordinate * right[index],
    0,
  );
  return Math.max(-1, Math.min(1, value));
}

export function buildEmbeddingReport(references, measurements, minCosine) {
  const local = references.map(({ id, vector }) => ({
    id,
    vector: normalizedEmbeddingVector(vector),
  }));
  const rows = references.map(({ id, mediaType }, index) => {
    const { vector, seconds, error } = measurements[index];
    if (error !== undefined) {
      return {
        id,
        mediaType,
        seconds,
        error,
        selfCosine: null,
        nearestId: null,
        nearestCosine: null,
        nearestIsSelf: null,
        margin: null,
        passed: false,
      };
    }
    const unit = normalizedEmbeddingVector(vector);
    const scores = local.map((candidate) => ({
      id: candidate.id,
      score: dot(unit, candidate.vector),
    }));
    const selfCosine = scores[index].score;
    scores.sort((left, right) => right.score - left.score);
    const [nearest, second] = scores;
    const margin = nearest.score - second.score;
    const nearestIsSelf = nearest.id === id;
    return {
      id,
      mediaType,
      seconds,
      selfCosine,
      nearestId: nearest.id,
      nearestCosine: nearest.score,
      nearestIsSelf,
      margin,
      passed: nearestIsSelf && margin > 0 && selfCosine >= minCosine,
    };
  });
  return { minCosine, passed: rows.every((row) => row.passed), rows };
}
