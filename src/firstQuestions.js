// Suggested first questions for the cold-start chat.
//
// A first-time user lands on a blank composer with no idea what their
// vault can answer. These prompts are GROUNDED — derived from the
// records the pipeline actually published — and therefore LATE: nothing
// is suggested until extraction has produced entities, because a
// suggestion the vault can't answer is worse than no suggestion at all.
//
// The entities doc is the only input: `read_source_entities` returns
// {subject, entities[], relations[]} where each entity carries
// `canonical_name`, `entity_type`, `mention_count` and `topics`. That
// one read covers both question shapes (entity + topic), so the cold
// path costs a single command.

// How salient an entity must be before it's worth suggesting. 1 means
// "mentioned once" — a passing reference the model will struggle to say
// anything useful about.
const MIN_MENTIONS = 2;

// Entity types that make a poor "what do I know about X?" subject: a
// date or a quantity has no story to tell. Ranked-out rather than
// hard-filtered elsewhere so the list stays in one place.
const WEAK_TYPES = new Set(["date", "time", "quantity", "number"]);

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
    .filter((e) => cleanName(e))
    .filter((e) => Number(e?.mention_count || 0) >= MIN_MENTIONS)
    .sort((a, b) => {
      const d = Number(b.mention_count || 0) - Number(a.mention_count || 0);
      return d !== 0 ? d : cleanName(a).localeCompare(cleanName(b));
    });
}

// The topic carried by the most salient entities. Weighted by mentions
// so one chatty entity's topic beats a long tail of single mentions.
function topTopic(ranked) {
  const weight = new Map();
  for (const e of ranked) {
    const topics = Array.isArray(e?.topics) ? e.topics : [];
    for (const t of topics) {
      const key = String(t || "").trim();
      if (!key) continue;
      weight.set(key, (weight.get(key) || 0) + Number(e.mention_count || 0));
    }
  }
  let best = "";
  let bestW = 0;
  for (const [t, w] of [...weight.entries()].sort((a, b) =>
    a[0].localeCompare(b[0]),
  )) {
    if (w > bestW) {
      best = t;
      bestW = w;
    }
  }
  return best;
}

/**
 * Build up to `max` grounded first questions from an entities doc.
 * Returns `[{ id, text }]` — empty when there's nothing solid to ask
 * about, which is the correct cold-start answer, not a failure.
 */
export function suggestFirstQuestions(entitiesDoc, max = 3) {
  const entities = Array.isArray(entitiesDoc?.entities)
    ? entitiesDoc.entities
    : [];
  const ranked = rank(entities);
  if (!ranked.length) return [];

  // Resolve the topic question FIRST so it can claim a slot — otherwise
  // a vault with no topics would silently return one fewer suggestion
  // than asked for, holding a slot open for a question that never comes.
  const topic = topTopic(ranked);
  const entityBudget = topic ? max - 1 : max;

  const out = [];
  // Prefer VARIETY over raw rank for the entity questions: two prompts
  // about the same kind of thing (two places, two people) teach the user
  // less about what the vault holds than one of each.
  const usedTypes = new Set();
  const usedNames = new Set();
  for (const pass of [1, 2]) {
    for (const e of ranked) {
      if (out.length >= entityBudget) break;
      const type = String(e.entity_type || "").toLowerCase();
      const name = cleanName(e);
      if (usedNames.has(name)) continue;
      // Pass 1 takes one entity per type; pass 2 backfills from what's
      // left when the vault simply hasn't got that much variety.
      if (pass === 1 && usedTypes.has(type)) continue;
      usedTypes.add(type);
      usedNames.add(name);
      out.push({ id: `entity:${name}`, text: `What do I know about ${name}?` });
    }
  }

  if (topic && out.length < max) {
    out.push({ id: `topic:${topic}`, text: `What does my data say about ${topic}?` });
  }
  return out.slice(0, max);
}
