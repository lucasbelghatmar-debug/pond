import assert from "node:assert/strict";
import { test } from "node:test";
import { buildEmbeddingReport } from "./colab-embedding-report.mjs";

function vector(first, second) {
  const values = new Float32Array(768);
  values[0] = first;
  values[1] = second;
  return values;
}

const references = [
  { id: "first", mediaType: "image", vector: vector(1, 0) },
  { id: "second", mediaType: "video", vector: vector(0, 1) },
];

void test("reports every reference and measures the gap between the top two neighbors", () => {
  const measures = [
    { vector: vector(4, 3), seconds: 1 },
    { vector: vector(0, 1), seconds: 2 },
  ];
  const report = buildEmbeddingReport(references, measures, 0.79);
  assert.equal(report.passed, true);
  assert.deepEqual(
    report.rows.map(({ nearestId }) => nearestId),
    ["first", "second"],
  );
  assert.equal(report.rows[0].selfCosine, 0.8);
  assert.ok(Math.abs(report.rows[0].margin - 0.2) < 1e-12);
  assert.equal(buildEmbeddingReport(references, measures, 0.81).passed, false);
});

void test("rejects a different nearest neighbor and a tie, even at a permissive threshold", () => {
  const report = buildEmbeddingReport(
    references,
    [
      { vector: vector(1, 1), seconds: 1 },
      { vector: vector(4, 3), seconds: 2 },
    ],
    0,
  );
  assert.equal(report.passed, false);
  assert.equal(report.rows[0].margin, 0);
  assert.equal(report.rows[0].passed, false);
  assert.equal(report.rows[1].nearestId, "first");
  assert.equal(report.rows[1].nearestIsSelf, false);
});

void test("keeps later rows in the report when an inference fails", () => {
  const report = buildEmbeddingReport(
    references,
    [
      { error: "source missing", seconds: 1 },
      { vector: vector(0, 1), seconds: 2 },
    ],
    0.999,
  );
  assert.equal(report.rows[0].error, "source missing");
  assert.equal(report.rows[0].selfCosine, null);
  assert.equal(report.rows[1].passed, true);
  assert.equal(report.passed, false);
});
