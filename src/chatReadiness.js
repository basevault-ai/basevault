// What the empty chat says, and which example questions it offers, as a
// function of what the chat's source can search right now
// (`source_availability`: text, facts, entities, patterns, synthesis,
// topic; each true only when that layer holds at least one record).
//
// Every user-facing string of the readiness message and the example
// chips lives in COPY, so a wording change is a one-line edit here.

export const COPY = {
  generic:
    "Talk about anything — ideas, what's on your mind, or what's in your " +
    "processed data. The chatbot looks things up in your data when a " +
    "question needs it, with numbered references back to the records.",
  // Text only.
  ready: (subject, many) => `${subject} ${many ? "are" : "is"} ready.`,
  firstFileReady: "Your first file is ready.",
  textNow:
    "You can ask about what's in the text right now, with numbered " +
    "references back to the source.",
  textComing:
    "Facts, entities and patterns are still being extracted — deeper " +
    "questions get better answers once that finishes.",
  textLater: "Facts, entities and patterns are extracted in a later pass.",
  // Facts, before the vault is consolidated. `kinds` is "facts" or "facts
  // and entities". The vault's message names no file: some may still be
  // extracting.
  processed: (subject) => `${subject} is processed.`,
  factsReady: "Facts are ready.",
  fileFactsNow: (kinds) =>
    `Its ${kinds} are searchable now, not just the raw text, with numbered ` +
    "references back to the records.",
  vaultFactsNow: (kinds) =>
    `The ${kinds} of the files processed so far are searchable now, not ` +
    "just the raw text, with numbered references back to the records.",
  // Consolidated. `Kinds` names only the kinds that hold records.
  vaultReady: "Your vault is ready.",
  everythingNow: (Kinds) =>
    `${Kinds} from across your files are searchable now, not just the raw ` +
    "text — answers come back with numbered references to the records " +
    "they came from.",
  // Example chips.
  tryAsking: "Try asking:",
  askEntity: (name) => `What do I know about ${name}?`,
  askTopic: (topic) => `What does my data say about ${topic}?`,
  askVault: "What is the data in my vault about?",
  askFile: (name) => `What is ${name} about?`,
};

// "facts", "facts and entities", "facts, entities and patterns".
function kindsOf(a) {
  const k = [a.facts && "facts", a.entities && "entities", a.patterns && "patterns"]
    .filter(Boolean);
  return k.length > 1 ? `${k.slice(0, -1).join(", ")} and ${k[k.length - 1]}` : k.join("");
}

/**
 * The readiness message for an empty conversation.
 *
 * `readiness`: { availability, fileName, fileCount, deepPassRunning,
 * isFile }. `availability` is what the chat's source can search now
 * (null = not known yet); `fileName`/`fileCount` name the files whose
 * text is in; `isFile` is a single file picked by hand rather than the
 * vault.
 *
 * Returns { kind, headline, body }: `kind` is one of "generic", "fast"
 * (text), "processed" (facts) or "full" (the vault's set-wide layer);
 * "generic" has no headline.
 */
export function readinessMessage(readiness) {
  const a = readiness?.availability;
  if (!a?.text) return { kind: "generic", headline: "", body: COPY.generic };
  const { fileName = "", fileCount = 0, deepPassRunning, isFile } = readiness;
  const kinds = kindsOf(a);
  if (a.synthesis && !isFile && kinds) {
    const Kinds = kinds[0].toUpperCase() + kinds.slice(1);
    return { kind: "full", headline: COPY.vaultReady, body: COPY.everythingNow(Kinds) };
  }
  if (a.facts) {
    return isFile
      ? { kind: "processed", headline: COPY.processed(fileName), body: COPY.fileFactsNow(kinds) }
      : { kind: "processed", headline: COPY.factsReady, body: COPY.vaultFactsNow(kinds) };
  }
  const many = fileCount > 1;
  // "notes" / "notes and 2 others": names the file the user just added
  // without pretending a vault of several is a single one.
  const subject = many
    ? `${fileName} and ${fileCount - 1} other${fileCount - 1 === 1 ? "" : "s"}`
    : fileName;
  return {
    kind: "fast",
    headline: subject ? COPY.ready(subject, many) : COPY.firstFileReady,
    body: `${COPY.textNow} ${deepPassRunning ? COPY.textComing : COPY.textLater}`,
  };
}
