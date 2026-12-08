import { describe, it, expect } from "vitest";
import { exampleEntity, exampleQuestions } from "./firstQuestions";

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

// What a source can search, as `source_availability` returns it.
const NOTHING = { text: false, facts: false, entities: false, synthesis: false, topic: null };
const TEXT = { ...NOTHING, text: true };
const FACTS = { ...TEXT, facts: true, topic: "mental_health" };
const ALL = { ...FACTS, entities: true, synthesis: true };

const texts = (args) => exampleQuestions(args).map((q) => q.text);

describe("exampleQuestions — one example per kind the source can search", () => {
  it("offers nothing when the source can search nothing", () => {
    expect(exampleQuestions({ availability: null })).toEqual([]);
    expect(exampleQuestions({ availability: NOTHING })).toEqual([]);
  });

  it("text only: one generic question about the vault, or the file picked", () => {
    expect(texts({ availability: TEXT })).toEqual([
      "What is the data in my vault about?",
    ]);
    expect(texts({ availability: TEXT, fileName: "notes.md" })).toEqual([
      "What is notes.md about?",
    ]);
  });

  it("facts: the topic most facts are under, in words and lower case", () => {
    expect(texts({ availability: FACTS })).toEqual([
      "What does my data say about mental health?",
      "What is the data in my vault about?",
    ]);
  });

  it("entities: a top entity first, then the topic and the generic one", () => {
    const entitiesDoc = { entities: [ent("Bob Baker", "person", 9)] };
    expect(exampleQuestions({ availability: ALL, entitiesDoc })).toEqual([
      { id: "entity:Bob Baker", text: "What do I know about Bob Baker?" },
      { id: "topic:mental_health", text: "What does my data say about mental health?" },
      { id: "text:vault", text: "What is the data in my vault about?" },
    ]);
  });

  it("names no entity the source does not hold, even when a doc is passed", () => {
    // The vault before consolidation: its members' entities are not in its
    // store, so they are never offered.
    const entitiesDoc = { entities: [ent("Bob Baker", "person", 9)] };
    expect(texts({ availability: FACTS, entitiesDoc })).not.toContain(
      "What do I know about Bob Baker?",
    );
  });

  it("no topic question without a topic", () => {
    expect(texts({ availability: { ...TEXT, facts: true, topic: null } })).toEqual([
      "What is the data in my vault about?",
    ]);
  });
});

describe("exampleEntity — a top entity, preferably a person", () => {
  it("picks a person among the top three over a better-ranked other kind", () => {
    const doc = {
      entities: [
        ent("Acme Corp", "org", 40),
        ent("Harbor Street", "place", 30),
        ent("Bob Baker", "person", 12),
        ent("Carol Diaz", "person", 5),
      ],
    };
    expect(exampleEntity(doc)).toBe("Bob Baker");
  });

  it("takes the top entity when no person is among the top three", () => {
    const doc = {
      entities: [
        ent("Acme Corp", "org", 40),
        ent("Harbor Street", "place", 30),
        ent("Bridge", "project", 20),
        ent("Bob Baker", "person", 2),
      ],
    };
    expect(exampleEntity(doc)).toBe("Acme Corp");
  });

  it("nothing when nothing is salient: no doc, single mentions", () => {
    expect(exampleEntity(null)).toBe("");
    expect(exampleEntity({ entities: "not-a-list" })).toBe("");
    expect(exampleEntity({ entities: [ent("Bob Baker", "person", 1)] })).toBe("");
  });

  it("skips weak subjects and blank names", () => {
    const doc = {
      entities: [
        ent("2026-07-04", "date", 90),
        ent("$42", "quantity", 80),
        ent("—", "person", 50),
        ent("Bob Baker", "person", 3),
      ],
    };
    expect(exampleEntity(doc)).toBe("Bob Baker");
  });

  it("never names the writer: the next entity instead, or none", () => {
    const doc = {
      entities: [
        ent("Author", "person", 90),
        ent("Narrator of journal-2026", "person", 80),
        ent("ME", "person", 70),
        ent("Bob Baker", "person", 3),
      ],
    };
    expect(exampleEntity(doc)).toBe("Bob Baker");
    expect(exampleEntity({ entities: [ent("the narrator", "person", 9)] })).toBe("");
  });

  it("is deterministic — equal mention counts break by name, not order", () => {
    const a = { entities: [ent("Zoe", "org", 9), ent("Abe", "org", 9)] };
    const b = { entities: [ent("Abe", "org", 9), ent("Zoe", "org", 9)] };
    expect(exampleEntity(a)).toBe("Abe");
    expect(exampleEntity(b)).toBe("Abe");
  });
});
