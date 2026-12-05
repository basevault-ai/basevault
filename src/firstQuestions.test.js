import { describe, it, expect } from "vitest";
import { suggestFirstQuestions } from "./firstQuestions";

// Shorthand for an entities-doc entry.
function ent(name, type, mentions, topics = []) {
  return {
    canonical_id: name.toLowerCase().replace(/\s+/g, "-"),
    canonical_name: name,
    entity_type: type,
    mention_count: mentions,
    topics,
  };
}

describe("suggestFirstQuestions — grounded-and-late contract", () => {
  it("suggests nothing when there is nothing to ground on", () => {
    // The cold window before extraction publishes: no doc, an empty doc,
    // a null doc. Each must yield NO suggestions — a prompt the vault
    // can't answer is worse than a blank composer.
    expect(suggestFirstQuestions(null)).toEqual([]);
    expect(suggestFirstQuestions({})).toEqual([]);
    expect(suggestFirstQuestions({ entities: [] })).toEqual([]);
    expect(suggestFirstQuestions({ entities: "not-a-list" })).toEqual([]);
  });

  it("suggests nothing when every entity is a single passing mention", () => {
    // One mention is a name-drop, not a subject. Suggesting it invites a
    // first answer that says "I don't have much on that."
    const doc = {
      entities: [ent("Bob Baker", "person", 1), ent("Acme", "org", 1)],
    };
    expect(suggestFirstQuestions(doc)).toEqual([]);
  });

  it("asks about the most-mentioned entities", () => {
    const doc = {
      entities: [
        ent("Minor Thing", "object", 2),
        ent("Bob Baker", "person", 40),
        ent("Acme Corp", "org", 12),
      ],
    };
    const out = suggestFirstQuestions(doc);
    expect(out[0].text).toBe("What do I know about Bob Baker?");
    expect(out[1].text).toBe("What do I know about Acme Corp?");
  });

  it("prefers variety of entity type over raw rank", () => {
    // Two questions about two people teach less about the vault than one
    // person + one org, even when both people out-rank the org.
    const doc = {
      entities: [
        ent("Bob Baker", "person", 40),
        ent("Carol Diaz", "person", 30),
        ent("Acme Corp", "org", 5),
      ],
    };
    // The org outranks the second person DESPITE fewer mentions. (With
    // no topics here there's budget for all three, so variety shows up
    // as ORDER — the second slot goes to the other type.)
    expect(suggestFirstQuestions(doc).map((s) => s.text)).toEqual([
      "What do I know about Bob Baker?",
      "What do I know about Acme Corp?",
      "What do I know about Carol Diaz?",
    ]);
  });

  it("gives the topic question a slot rather than a third entity", () => {
    const doc = {
      entities: [
        ent("Bob Baker", "person", 40, ["housing"]),
        ent("Acme Corp", "org", 30, ["housing"]),
        ent("Carol Diaz", "person", 20, ["housing"]),
      ],
    };
    expect(suggestFirstQuestions(doc).map((s) => s.text)).toEqual([
      "What do I know about Bob Baker?",
      "What do I know about Acme Corp?",
      "What does my data say about housing?",
    ]);
  });

  it("backfills from the same type when the vault has no variety", () => {
    const doc = {
      entities: [
        ent("Bob Baker", "person", 40),
        ent("Carol Diaz", "person", 30),
      ],
    };
    const out = suggestFirstQuestions(doc);
    expect(out.map((s) => s.text)).toEqual([
      "What do I know about Bob Baker?",
      "What do I know about Carol Diaz?",
    ]);
  });

  it("adds a topic question weighted by mentions", () => {
    const doc = {
      entities: [
        ent("Bob Baker", "person", 40, ["housing"]),
        ent("Acme Corp", "org", 5, ["work", "logistics"]),
        ent("Dot", "object", 3, ["logistics"]),
      ],
    };
    const out = suggestFirstQuestions(doc);
    expect(out[out.length - 1].text).toBe(
      "What does my data say about housing?",
    );
  });

  it("skips weak subjects — a date or a quantity has no story", () => {
    const doc = {
      entities: [
        ent("2026-07-04", "date", 90),
        ent("$42", "quantity", 80),
        ent("Bob Baker", "person", 3),
      ],
    };
    const out = suggestFirstQuestions(doc);
    expect(out.map((s) => s.text)).toContain(
      "What do I know about Bob Baker?",
    );
    expect(out.some((s) => s.text.includes("2026-07-04"))).toBe(false);
    expect(out.some((s) => s.text.includes("$42"))).toBe(false);
  });

  it("skips entities whose name is blank or pure punctuation", () => {
    const doc = {
      entities: [
        ent("   ", "person", 50),
        ent("—", "person", 40),
        ent("Bob Baker", "person", 3),
      ],
    };
    expect(suggestFirstQuestions(doc).map((s) => s.text)).toEqual([
      "What do I know about Bob Baker?",
    ]);
  });

  it("is deterministic — equal mention counts break by name, not order", () => {
    // A suggestion list that reshuffles between renders reads as a bug.
    const a = { entities: [ent("Zoe", "person", 9), ent("Abe", "org", 9)] };
    const b = { entities: [ent("Abe", "org", 9), ent("Zoe", "person", 9)] };
    expect(suggestFirstQuestions(a)).toEqual(suggestFirstQuestions(b));
  });

  it("never exceeds the cap", () => {
    const doc = {
      entities: [
        ent("A", "person", 10, ["t1"]),
        ent("B", "org", 9, ["t1"]),
        ent("C", "place", 8, ["t1"]),
        ent("D", "project", 7, ["t1"]),
      ],
    };
    expect(suggestFirstQuestions(doc).length).toBeLessThanOrEqual(3);
    expect(suggestFirstQuestions(doc, 2).length).toBeLessThanOrEqual(2);
  });

  it("carries a stable id per suggestion", () => {
    const doc = { entities: [ent("Bob Baker", "person", 9, ["housing"])] };
    const out = suggestFirstQuestions(doc);
    expect(out.map((s) => s.id)).toEqual([
      "entity:Bob Baker",
      "topic:housing",
    ]);
  });
});
