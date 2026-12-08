// Example questions for the empty chat: one per kind of record the chat's
// source can search right now, so each is one the source can answer.
//
//   * entities → "What do I know about <one of the top entities>?", a
//     person when one is among the top three;
//   * facts    → "What does my data say about <the topic most facts are
//     under>?";
//   * text     → one generic question about the vault (or the file).
//
// At most three, in that order. The wording lives in COPY
// (./chatReadiness).

import { COPY } from "./chatReadiness";
import { titleCaseSlug } from "./RunViews";

// How salient an entity must be before it's worth suggesting. 1 means
// "mentioned once" — a passing reference the model will struggle to say
// anything useful about.
const MIN_MENTIONS = 2;

// Entity types that make a poor "what do I know about X?" subject: a
// date or a quantity has no story to tell. Ranked-out rather than
// hard-filtered elsewhere so the list stays in one place.
const WEAK_TYPES = new Set(["date", "time", "quantity", "number"]);

// Names the pipeline gives whoever wrote the file: asking the user about
// themselves is no example. Also "Narrator of <file>", which the entities
// phase makes for each first-person file.
const WRITER_NAMES = new Set([
  "author", "the author", "narrator", "the narrator", "writer", "the writer",
  "me", "myself", "i",
]);
const isWriter = (name) =>
  WRITER_NAMES.has(name.toLowerCase()) || /^narrator of /i.test(name);

function cleanName(entity) {
  const name = String(entity?.canonical_name ?? "").trim();
  // A name that's only punctuation/whitespace reads as a broken prompt.
  return /[\p{L}\p{N}]/u.test(name) ? name : "";
}

// Most-mentioned first; ties broken by name so the same vault always
// suggests the same questions (a suggestion that reshuffles between
// renders looks like a bug).
function rank(entities) {
  return entities
    .filter((e) => !WEAK_TYPES.has(String(e?.entity_type || "").toLowerCase()))
    .filter((e) => cleanName(e) && !isWriter(cleanName(e)))
    .filter((e) => Number(e?.mention_count || 0) >= MIN_MENTIONS)
    .sort((a, b) => {
      const d = Number(b.mention_count || 0) - Number(a.mention_count || 0);
      return d !== 0 ? d : cleanName(a).localeCompare(cleanName(b));
    });
}

// How many of the top-ranked entities a person is picked from.
const TOP = 3;

// The example entity: a person among the top few, else the top one.
// Empty when nothing is salient enough to ask about.
export function exampleEntity(entitiesDoc) {
  const entities = Array.isArray(entitiesDoc?.entities)
    ? entitiesDoc.entities
    : [];
  const top = rank(entities).slice(0, TOP);
  const pick = top.find(
    (e) => String(e.entity_type || "").toLowerCase() === "person",
  ) || top[0];
  return pick ? cleanName(pick) : "";
}

/**
 * The example questions, `[{ id, text }]`, for what the source can search.
 * `availability` is `source_availability`'s answer; `entitiesDoc` the
 * source's entities (read only when it has them); `fileName` names a file
 * picked by hand (empty for the vault).
 */
export function exampleQuestions({ availability, entitiesDoc, fileName = "" }) {
  const a = availability || {};
  const out = [];
  const name = a.entities ? exampleEntity(entitiesDoc) : "";
  if (name) out.push({ id: `entity:${name}`, text: COPY.askEntity(name) });
  if (a.facts && a.topic) {
    out.push({ id: `topic:${a.topic}`, text: COPY.askTopic(titleCaseSlug(a.topic).toLowerCase()) });
  }
  if (a.text) {
    out.push(fileName
      ? { id: "text:file", text: COPY.askFile(fileName) }
      : { id: "text:vault", text: COPY.askVault });
  }
  return out;
}
