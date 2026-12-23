import { expect, test } from "vitest";
import vectors from "../../../shared/sizing_test_vectors.json";
import { sizing } from "../src/lib/sizing";
test.each(vectors.vectors)("$id", ({ inputs, expected }) =>
  expect(sizing(inputs)).toEqual(expected),
);
