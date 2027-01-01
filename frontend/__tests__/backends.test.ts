import { describe, expect, it } from "vitest";
import { resolveFamilies, type ModelFamily } from "@/lib/backends";

const ALL: ModelFamily[] = ["bonsai-binary", "bonsai-ternary"];

describe("resolveFamilies", () => {
  it("follows the server default until the user picks", () => {
    // Fallback first, then what /api/backends reports.
    expect(resolveFamilies([], ALL, "bonsai-ternary")).toEqual(["bonsai-ternary"]);
    expect(resolveFamilies([], ALL, "bonsai-binary")).toEqual(["bonsai-binary"]);
  });

  it("keeps the user's picks when the server default differs", () => {
    expect(resolveFamilies(["bonsai-ternary"], ALL, "bonsai-binary")).toEqual(["bonsai-ternary"]);
    expect(resolveFamilies(ALL, ALL, "bonsai-binary")).toEqual(ALL);
  });

  it("drops picks the server does not support", () => {
    expect(resolveFamilies(ALL, ["bonsai-binary"], "bonsai-binary")).toEqual(["bonsai-binary"]);
    expect(resolveFamilies(["bonsai-ternary"], ["bonsai-binary"], "bonsai-binary")).toEqual([
      "bonsai-binary",
    ]);
  });
});
