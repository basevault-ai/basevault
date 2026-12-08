use crate::*;

// ── Structured-data readers per stage ───────────────────────────────────────
//
// The in-app browse path renders rich UI (wikilinks, anchors, hover,
// citation chains, cross-stage navigation) directly from these
// structured payloads — no markdown intermediate. The vault export
// path (`obsidianRenderer.renderVaultFiles` JS-side) consumes the same
// payloads to produce portable Obsidian-flavored markdown for export.

/// Read the preprocessed input markdown files for a run as a
/// `{ file_id: text }` map (no `.md` suffix on the keys). The Obsidian
/// renderer stamps these with footnote markers per fact citation; the
/// in-app FactsView renders the same source via `read_run_file`.
///
/// Returns an empty map when the run dir is missing or the
/// preprocessed/ stage hasn't run yet — the renderer's input-stamping
/// pass is a no-op in that case.
pub(crate) fn read_run_preprocessed_inputs(run_id: String) -> serde_json::Value {
    match run_log_dir(&run_id) {
        Some(d) => preprocessed_inputs_at(&d.join("stages")),
        None => serde_json::Value::Object(serde_json::Map::new()),
    }
}

/// Source-addressed twin of `read_run_preprocessed_inputs`.
pub(crate) fn read_source_preprocessed_inputs(source: String) -> serde_json::Value {
    match source_stages_dir_for(&source, stage_layout::INGESTION) {
        Some(stages) => preprocessed_inputs_at(&stages),
        None => serde_json::Value::Object(serde_json::Map::new()),
    }
}

pub(crate) fn preprocessed_inputs_at(stages: &Path) -> serde_json::Value {
    let mut out = serde_json::Map::new();
    let docs = stages.join(stage_layout::INGESTION).join("documents");
    if !docs.is_dir() {
        return serde_json::Value::Object(out);
    }
    fn walk_md(dir: &Path, root: &Path, out: &mut serde_json::Map<String, serde_json::Value>) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk_md(&p, root, out);
                continue;
            }
            if p.extension().and_then(|s| s.to_str()) != Some("md") { continue; }
            let Ok(rel) = p.strip_prefix(root) else { continue };
            let Some(rel_s) = rel.to_str() else { continue };
            let file_id = rel_s.trim_end_matches(".md").to_string();
            let Ok(text) = std::fs::read_to_string(&p) else { continue };
            out.insert(file_id, serde_json::Value::String(text));
        }
    }
    walk_md(&docs, &docs, &mut out);
    serde_json::Value::Object(out)
}

#[derive(Serialize)]
pub(crate) struct TreeNode {
    pub(crate) name: String,
    pub(crate) rel_path: String,
    pub(crate) is_dir: bool,
    pub(crate) children: Vec<TreeNode>,
    /// Byte size on disk. Only populated for `0-inputs/*` files
    /// (ingested document sources where size matters at a glance).
    /// Other tree leaves carry their own count badge (facts, entities,
    /// patterns, …) and don't need byte sizes alongside.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) size_bytes: Option<u64>,
    /// True for nodes from the `stages-new` overlay — an in-progress
    /// job's records, shown beside the last successful run's (spec:
    /// "Facts" then "Facts (new)"). PURELY a style hint for the UI
    /// (blue "new" rendering); addressing, keys and labels are carried
    /// by `source` / `state_key` / `name` — the resolved-view contract,
    /// so the frontend never interprets overlay semantics.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(crate) is_new: bool,
    /// Resolved-view contract: the SOURCE token content reads of this
    /// node resolve through (`<base>`, or `new:<base>` for overlay
    /// nodes) — minted HERE so the frontend never synthesizes read
    /// addresses.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub(crate) source: String,
    /// Resolved-view contract: unique expand/collapse key. A base root
    /// and its "(new)" twin share `rel_path`, so the key is
    /// newness-qualified here instead of in the frontend.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub(crate) state_key: String,
}

/// Recursively stamp a subtree as overlay ("new") nodes.
pub(crate) fn mark_tree_new(nodes: &mut [TreeNode]) {
    for n in nodes.iter_mut() {
        n.is_new = true;
        mark_tree_new(&mut n.children);
    }
}

/// Clear `is_new` on a subtree — the inverse of `mark_tree_new`. Used for an
/// overlay root that has NO base twin: a first/only version is not a delta, so
/// it renders as normal (black), not blue "(new)". Blue is reserved for a real
/// delta — a base row paired with its overlay twin.
pub(crate) fn unmark_tree_new(nodes: &mut [TreeNode]) {
    for n in nodes.iter_mut() {
        n.is_new = false;
        unmark_tree_new(&mut n.children);
    }
}

/// Address an overlay subtree as its base: strip the `new:` qualifier
/// from `source` and `state_key` (see `merge_overlay_tree`).
fn address_as_base(nodes: &mut [TreeNode]) {
    for n in nodes.iter_mut() {
        if let Some(s) = n.source.strip_prefix("new:") {
            n.source = s.to_string();
        }
        if let Some(k) = n.state_key.strip_prefix("new:") {
            n.state_key = k.to_string();
        }
        address_as_base(&mut n.children);
    }
}

/// Tree of files under a run's vault dir. Used by the middle pane in
/// run-view mode. Returns an empty list when the run hasn't been
/// written yet (e.g. mid-pipeline before the first artifact lands).
pub(crate) fn list_run_tree(run_id: String) -> Vec<TreeNode> {
    let Some(log_dir) = run_log_dir(&run_id) else { return Vec::new() };
    let mut tree = build_stage_tree(&log_dir.join("stages"));
    stamp_resolved_view(&mut tree, &run_id, false);
    tree
}

/// The resolved-view stamp: mint each node's read `source` token and
/// unique `state_key` from its ORIGIN (which stage dir it was built
/// from) — everything the frontend previously synthesized from
/// `is_new` + string surgery. Crucially, origin ≠ style: an overlay
/// node keeps its `new:` source even when black-on-first-run later
/// clears `is_new` (no base twin → renders black), so click-through
/// resolves to where the content actually lives. The old frontend
/// derivation (`is_new ? new: : base`) silently broke exactly that
/// case — a black overlay-only root read the base dir and came up
/// empty.
pub(crate) fn stamp_resolved_view(nodes: &mut [TreeNode], base: &str, overlay: bool) {
    let source = if overlay && !base.starts_with("new:") {
        format!("new:{}", base)
    } else {
        base.to_string()
    };
    fn walk(nodes: &mut [TreeNode], source: &str, prefix: &str) {
        for n in nodes.iter_mut() {
            n.source = source.to_string();
            n.state_key = format!("{}{}", prefix, n.rel_path);
            walk(&mut n.children, source, prefix);
        }
    }
    walk(nodes, &source, if overlay { "new:" } else { "" });
}

/// Fold "(new)" into the still-`is_new` TOP-level roots ("Facts" /
/// "Facts (new)") after the overlay merge — descendants are already
/// under a (new) root (blue styling alone marks them), and unpaired
/// roots were unmarked (black-on-first-run) so they get no suffix.
/// Inserted before the count: "Facts (3)" → "Facts (new) (3)",
/// matching the old frontend label rule verbatim.
pub(crate) fn label_new_roots(nodes: &mut [TreeNode]) {
    for n in nodes.iter_mut() {
        if n.is_new && !n.rel_path.contains('/') {
            n.name = match n.name.find(" (") {
                Some(i) => format!("{} (new){}", &n.name[..i], &n.name[i..]),
                None => format!("{} (new)", n.name),
            };
        }
    }
}

/// Browse a vault SOURCE (a set or a file) as a stage tree, the same
/// shape `list_run_tree` returns for a run. `source` is a `set:<id>` or
/// `file:<key>` token (see `source_stages_dir`).
///
/// When the source has an in-progress job, its `stages-new` overlay is
/// merged in as PAIRED roots — "Facts" (last successful) followed by
/// "Facts (new)" (`is_new: true`), "Entities" / "Entities (new)", … —
/// so old and new records are viewable side by side and a cancelled
/// job's overlay simply disappears (spec: revert to last successful).
pub(crate) fn list_source_tree(source: String) -> Vec<TreeNode> {
    // A set awaiting its FIRST consolidation shows a provisional
    // facts+entities aggregate over its members' per-file stages —
    // the vault build's pre-consolidation window isn't an empty pane.
    if let Some(dirs) = provisional_member_stage_dirs(&source) {
        let mut tree = build_provisional_set_tree(&dirs);
        stamp_resolved_view(&mut tree, &source, false);
        return tree;
    }
    // RAW resolution: the tree-builder is itself overlay-aware (it merges
    // stages-new as the paired "(new)" roots below). Resolving through the
    // fallback would hand it the overlay AS the base when nothing is
    // promoted yet, and the same records would list twice — "Facts (N)"
    // and "Facts (new) (N)" with identical counts.
    let Some(stages) = source_stages_dir_raw(&source) else { return Vec::new() };
    let mut base = build_stage_tree(&stages);
    stamp_resolved_view(&mut base, &source, false);
    if source.starts_with("new:") {
        return base; // already the overlay — nothing to merge against
    }
    let overlay_dir = stages.with_file_name("stages-new");
    if !overlay_dir.is_dir() {
        return base;
    }
    let mut overlay = build_stage_tree(&overlay_dir);
    mark_tree_new(&mut overlay);
    // Stamp BEFORE the merge; the merge re-addresses unpaired overlay
    // roots as base (black-on-first-run, see `merge_overlay_tree`).
    stamp_resolved_view(&mut overlay, &source, true);
    let mut merged = merge_overlay_tree(base, overlay);
    label_new_roots(&mut merged);
    merged
}

/// Interleave the last-successful roots with their overlay twins:
/// each base root is followed by the overlay root with the same
/// `rel_path` (if any); overlay-only roots (stages the last successful
/// run never produced) keep their stage order among the rest. Roots
/// are keyed by `rel_path` ("1-facts", "2-entities", …), which sorts
/// in stage order by construction.
pub(crate) fn merge_overlay_tree(base: Vec<TreeNode>, overlay: Vec<TreeNode>) -> Vec<TreeNode> {
    let mut overlay_by_key: std::collections::BTreeMap<String, TreeNode> = overlay
        .into_iter()
        .map(|n| (n.rel_path.clone(), n))
        .collect();
    let mut out: Vec<TreeNode> = Vec::new();
    for b in base {
        let key = b.rel_path.clone();
        out.push(b);
        if let Some(n) = overlay_by_key.remove(&key) {
            out.push(n);
        }
    }
    // Overlay-only roots: insert each after the last root that sorts
    // before it (stage-ordered rel_path keys), so e.g. "3-patterns (new)"
    // lands after "2-entities" even when the base has no patterns yet. With no
    // base twin there is no delta, so clear `is_new` — a first/only version
    // renders black, not blue "(new)".
    //
    // It is ADDRESSED as base too (source and expand/collapse key): with no
    // twin there is nothing to tell apart, and the base address is the one
    // the same root keeps once promoted — so an open folder stays open and
    // a viewer on it stays selected and populated across the promote.
    // Readers find its content in the overlay (`source_stages_dir_for`).
    for (key, mut node) in overlay_by_key {
        unmark_tree_new(std::slice::from_mut(&mut node));
        address_as_base(std::slice::from_mut(&mut node));
        let pos = out
            .iter()
            .rposition(|n| n.rel_path.as_str() <= key.as_str())
            .map(|i| i + 1)
            .unwrap_or(out.len());
        out.insert(pos, node);
    }
    out
}

/// Resolve a browse `source` token to its `stages/` dir:
///   `set:<id>`   → `<vault>/set-<id>/stages`
///   `file:<key>` → `<vault>/<key>/stages`   (`key` is a `file-…` dir name)
///   `new:<tok>`  → the token's `stages-new` overlay (an in-progress
///                  job's records — what the tree's "(new)" nodes read)
///   otherwise    → treated as a run_id → `<logs>/<run_id>/stages`
/// The set-id / file-key components are validated to a single safe path
/// segment so a crafted token can't escape the vault root.
/// Canonical resolution only — no overlay fallback. The tree-builder
/// (`list_source_tree`) uses this: it merges `stages-new` itself as the
/// paired "(new)" roots, so handing it the overlay as the base would
/// list the same records twice.
pub(crate) fn source_stages_dir_raw(source: &str) -> Option<PathBuf> {
    if let Some(inner) = source.strip_prefix("new:") {
        // Resolve the inner token normally, then swap the leaf dir for
        // the overlay — every reader downstream works unchanged.
        return source_stages_dir_raw(inner)
            .map(|stages| stages.with_file_name("stages-new"));
    }
    fn safe_segment(s: &str) -> bool {
        !s.is_empty()
            && s != "."
            && s != ".."
            && !s.contains('/')
            && !s.contains('\\')
            && !s.contains('\0')
    }
    let canon = if let Some(id) = source.strip_prefix("set:") {
        if !safe_segment(id) {
            return None;
        }
        vault_state_root().join(format!("set-{}", id)).join("stages")
    } else if let Some(key) = source.strip_prefix("file:") {
        // `key` is the full vault file-dir name (e.g. "file-notes.md" or
        // "file-notes.md (2)"). Require the `file-` prefix so a token can
        // only ever address a file dir, never a `set-…` dir or a sibling
        // of the vault root.
        if !safe_segment(key) || !key.starts_with("file-") {
            return None;
        }
        vault_state_root().join(key).join("stages")
    } else {
        return run_log_dir(source).map(|d| d.join("stages"));
    };
    Some(canon)
}

/// Reader-facing resolution: canonical `stages/`, falling back to the
/// `stages-new` overlay when nothing is promoted yet (first ingestion /
/// startup rebuild). Only fires when the canonical dir is entirely
/// absent; a promoted `stages/` always wins, and `new:`-addressed reads
/// already resolve to the overlay. The content readers go through the
/// per-stage `source_stages_dir_for` below.
pub(crate) fn source_stages_dir(source: &str) -> Option<PathBuf> {
    let canon = source_stages_dir_raw(source)?;
    if !canon.is_dir() && !canon.ends_with("stages-new") {
        let overlay = canon.with_file_name("stages-new");
        if overlay.is_dir() {
            return Some(overlay);
        }
    }
    Some(canon)
}

/// The stages dir a CONTENT reader of `stage` reads (facts, entities,
/// patterns, insights, actions, documents). A base token reads its
/// canonical `stages/`, except where the canonical tree has no root for
/// that stage and the overlay's does (`stage_has_root`, the same test the
/// tree builds roots by) — the tree shows such an overlay-only root under the
/// base address (no "(new)" twin to tell apart), so one address serves
/// it before, across and after its promote, and a later overlay pairs
/// up as a separate `new:` twin instead of redirecting it. A `new:` token
/// always reads the overlay.
pub(crate) fn source_stages_dir_for(source: &str, stage: &str) -> Option<PathBuf> {
    let canon = source_stages_dir(source)?;
    if canon.ends_with("stages-new") {
        return Some(canon);
    }
    let overlay = canon.with_file_name("stages-new");
    if overlay.is_dir() && !stage_has_root(&canon, stage) && stage_has_root(&overlay, stage) {
        return Some(overlay);
    }
    Some(canon)
}

/// (entity_type, display_name, count) for one per-entity JSONL — the
/// canonical-vs-mention-stream discrimination shared by the tree
/// builder and the provisional set aggregate.
///
/// Canonical (single line, has `canonical_name`): display =
/// title-cased canonical_name (common-noun entities the LLM returns
/// lowercase still read as proper names; the on-disk canonical_id
/// stays untouched), count = len(evidence_fact_refs). Mention stream:
/// display = first line's `name`, count = mention lines. Type from the
/// first line of either shape; blank/absent → "other" (the pipeline's
/// own EntityRecord default), so every entity lands in a bucket.
pub(crate) fn entity_leaf_info(p: &Path, stem: &str) -> (String, String, usize) {
    let text = std::fs::read_to_string(p).unwrap_or_default();
    let lines: Vec<&str> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .collect();
    let first = lines.first()
        .and_then(|l| serde_json::from_str::<serde_json::Value>(l).ok());
    let is_canonical = first.as_ref()
        .map(|v| v.get("canonical_name").is_some())
        .unwrap_or(false);
    let (display, count) = if is_canonical {
        let v = first.as_ref().unwrap();
        let display = v.get("canonical_name")
            .and_then(|x| x.as_str())
            .map(title_case)
            .unwrap_or_else(|| title_case(stem));
        let n = v.get("evidence_fact_refs")
            .and_then(|x| x.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        (display, n)
    } else {
        let display = first.as_ref()
            .and_then(|v| v.get("name")
                .and_then(|x| x.as_str())
                .map(title_case))
            .unwrap_or_else(|| title_case(stem));
        (display, lines.len())
    };
    let ty = first.as_ref()
        .and_then(|v| v.get("entity_type").and_then(|x| x.as_str()))
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .unwrap_or("other")
        .to_string();
    (ty, display, count)
}

/// Members' per-file stage dirs for a set with NO OWN vault data yet —
/// the provisional pre-consolidation read surface. `Some(dirs)` only
/// when the source is `set:<id>` and the set has neither a promoted
/// `stages/` nor a `stages-new/` overlay (consolidation has never
/// published); the moment consolidation writes either, this returns
/// None and the set's own data takes over everywhere at once. Members
/// resolve config `sets.<id>` source paths → vault file dirs (the
/// `.source.json` markers, same walk as `list_vault_inputs`) → each
/// file's promoted-else-overlay stages. Files with no data yet are
/// simply absent from the aggregate.
pub(crate) fn provisional_member_stage_dirs(source: &str) -> Option<Vec<PathBuf>> {
    let id = source.strip_prefix("set:")?;
    let set_dir = vault_state_root().join(format!("set-{}", id));
    if set_dir.join("stages").is_dir() || set_dir.join("stages-new").is_dir() {
        return None; // the set has its own data — no provisional view
    }
    member_stage_dirs(id)
}

/// Each member file's promoted-else-overlay stages dir of set `id`, for
/// the members that have any data yet. `None` for a malformed id or a set
/// with no members in the config.
fn member_stage_dirs(id: &str) -> Option<Vec<PathBuf>> {
    if id.is_empty() || id.contains('/') || id.contains("..") {
        return None;
    }
    let cfg = get_config();
    let members: Vec<String> = cfg
        .get("sets")
        .and_then(|s| s.get(id))
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
        .unwrap_or_default();
    if members.is_empty() {
        return None;
    }
    let mut by_source: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    if let Ok(entries) = std::fs::read_dir(vault_state_root()) {
        for e in entries.flatten() {
            let Some(name) = e.file_name().to_str().map(|s| s.to_string()) else { continue };
            if !name.starts_with("file-") {
                continue;
            }
            let marker = e.path().join(".source.json");
            if let Some(sp) = std::fs::read_to_string(&marker)
                .ok()
                .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
                .and_then(|v| v.get("source_path").and_then(|x| x.as_str()).map(|s| s.to_string()))
            {
                by_source.insert(sp, name);
            }
        }
    }
    let mut dirs: Vec<PathBuf> = Vec::new();
    for m in members {
        let Some(dirname) = by_source.get(&m) else { continue };
        let base = vault_state_root().join(dirname);
        let stages = base.join("stages");
        let d = if stages.is_dir() { stages } else { base.join("stages-new") };
        if d.is_dir() {
            dirs.push(d);
        }
    }
    Some(dirs)
}

/// What a chat source can search right now, by kind of record, plus the
/// topic most of its searchable facts fall under. Read from the stages the
/// app already reads, each of which is published only after its rows are
/// in the source's store (the vault's, for a set), and counting only
/// output that holds at least one record (a stage can publish empty):
///   * `text`: a file's `00-ingestion` (its chunks and document);
///   * `facts` and `topic`: the facts of files whose `08-embeddings` is
///     published (their facts were embedded and copied); for a set, its
///     current members';
///   * `entities`: whether the chat's entity list (`read_source_entities`)
///     names any: the source's summarized entities, else those its files'
///     jobs embedded (a file's entity rows are copied into the vault with
///     its facts, until consolidation replaces them);
///   * `patterns`, `synthesis` (patterns, insights or actions): the
///     source's own canonical stages. For a set those are set-wide and
///     come only with consolidation.
#[derive(serde::Serialize, Default, Debug, PartialEq, Clone)]
pub(crate) struct SourceAvailability {
    pub(crate) text: bool,
    pub(crate) facts: bool,
    pub(crate) entities: bool,
    pub(crate) patterns: bool,
    pub(crate) synthesis: bool,
    pub(crate) topic: Option<String>,
}

pub(crate) fn source_availability(source: &str) -> SourceAvailability {
    let (files, own) = match source.strip_prefix("set:") {
        Some(id) => (
            member_stage_dirs(id).unwrap_or_default(),
            source_stages_dir_raw(source).filter(|d| d.is_dir()),
        ),
        None => {
            let d = source_stages_dir(source).filter(|d| d.is_dir());
            (d.iter().cloned().collect(), d)
        }
    };
    let has = |d: &Path, stage: &str| d.join(stage).is_dir();
    let embedded: Vec<&PathBuf> = files.iter().filter(|d| has(d, stage_layout::EMBEDDINGS)).collect();
    let mut per_topic: std::collections::BTreeMap<String, usize> = Default::default();
    for f in embedded.iter().flat_map(|d| facts_at(d)) {
        *per_topic.entry(f.topic).or_default() += 1;
    }
    // Most facts first; ties by name, so the same vault suggests the same.
    let topic = per_topic
        .iter()
        .max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0)))
        .map(|(t, _)| t.clone());
    let listed = |doc: serde_json::Value, key: &str| {
        doc.get(key).and_then(|v| v.as_array()).is_some_and(|a| !a.is_empty())
    };
    let (patterns, insights_or_actions) = match own.as_deref() {
        Some(o) => (
            root_candidates(o, stage_layout::PATTERNS).any(|p| {
                std::fs::read_to_string(&p)
                    .ok()
                    .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
                    .and_then(|v| v.as_array().map(|a| !a.is_empty()))
                    .unwrap_or(false)
            }),
            listed(insights_at(o), "cross_domain")
                || listed(insights_at(o), "critical")
                || listed(actions_at(o), "actions"),
        ),
        None => (false, false),
    };
    let own_has = |stage| own.as_ref().is_some_and(|o| has(o, stage));
    SourceAvailability {
        text: files.iter().any(|d| has(d, stage_layout::INGESTION)) || own_has(stage_layout::INGESTION),
        facts: topic.is_some(),
        // The same list the chat's entity read returns, so the two agree.
        entities: listed(read_source_entities(source.to_string()), "entities"),
        patterns,
        synthesis: patterns || insights_or_actions,
        topic,
    }
}

/// The provisional set tree: facts + entities aggregated across the
/// members' per-file stages, shown while the set awaits its first
/// consolidation. Facts are a straight union (consolidation consumes
/// them as-is); entities are per-file PRE-dedupe — same-id entities
/// across files merge by summed count here, which is why both roots
/// carry the "· provisional" label: this is a preview, superseded
/// wholesale when consolidation publishes the real set-wide layer
/// (merged entities + patterns/insights/actions). Node shapes mirror
/// `build_stage_tree` exactly so click-through (topic views, entity
/// panels) resolves through the same rel_paths — served by the
/// aggregating source readers.
pub(crate) fn build_provisional_set_tree(dirs: &[PathBuf]) -> Vec<TreeNode> {
    let mut out: Vec<TreeNode> = Vec::new();

    // Facts: topic → summed line count across members.
    let mut topics: std::collections::BTreeMap<String, usize> =
        std::collections::BTreeMap::new();
    for stages in dirs {
        let facts_dir =
            stages.join(stage_layout::EXTRACTION).join("facts");
        if let Ok(entries) = std::fs::read_dir(&facts_dir) {
            for e in entries.flatten() {
                let p = e.path();
                if p.extension().and_then(|s| s.to_str()) != Some("jsonl") {
                    continue;
                }
                let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else { continue };
                let n = std::fs::read_to_string(&p)
                    .map(|t| t.lines().filter(|l| !l.trim().is_empty()).count())
                    .unwrap_or(0);
                *topics.entry(stem.to_string()).or_insert(0) += n;
            }
        }
    }
    if !topics.is_empty() {
        let total: usize = topics.values().sum();
        let mut children: Vec<(usize, TreeNode)> = topics
            .into_iter()
            .map(|(stem, n)| (n, TreeNode {
                name: format!("{} ({})", title_case(&stem), n),
                rel_path: format!("1-facts/{}.md", stem),
                is_dir: false,
                children: Vec::new(),
                size_bytes: None,
                is_new: false,
                source: String::new(),
                state_key: String::new(),
            }))
            .collect();
        children.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.name.cmp(&b.1.name)));
        out.push(TreeNode {
            name: format!("Facts ({}) · provisional", total),
            rel_path: "1-facts".to_string(),
            is_dir: true,
            children: children.into_iter().map(|(_, n)| n).collect(),
            size_bytes: None,
            is_new: false,
            source: String::new(),
            state_key: String::new(),
        });
    }

    // Entities: stem → (type, display, summed count); same-id entities
    // in several files merge (pre-dedupe preview).
    let mut ents: std::collections::BTreeMap<String, (String, String, usize)> =
        std::collections::BTreeMap::new();
    for stages in dirs {
        let ents_dir =
            stages.join(stage_layout::ENTITIES).join("entities");
        if let Ok(entries) = std::fs::read_dir(&ents_dir) {
            for e in entries.flatten() {
                let p = e.path();
                if p.extension().and_then(|s| s.to_str()) != Some("jsonl") {
                    continue;
                }
                let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else { continue };
                let (ty, display, count) = entity_leaf_info(&p, stem);
                ents.entry(stem.to_string())
                    .and_modify(|(_, _, c)| *c += count)
                    .or_insert((ty, display, count));
            }
        }
    }
    if !ents.is_empty() {
        let n_total = ents.len();
        let mut type_buckets: Vec<(String, Vec<(usize, TreeNode)>)> = Vec::new();
        for (stem, (ty, display, count)) in ents {
            let leaf = (count, TreeNode {
                name: format!("{} ({})", display, count),
                rel_path: format!("2-entities/{}.md", stem),
                is_dir: false,
                children: Vec::new(),
                size_bytes: None,
                is_new: false,
                source: String::new(),
                state_key: String::new(),
            });
            match type_buckets.iter_mut().find(|(t, _)| *t == ty) {
                Some((_, v)) => v.push(leaf),
                None => type_buckets.push((ty, vec![leaf])),
            }
        }
        let mut type_children: Vec<(usize, TreeNode)> = type_buckets
            .into_iter()
            .map(|(ty, mut leaves)| {
                leaves.sort_by(|a, b| {
                    b.0.cmp(&a.0).then_with(|| a.1.name.cmp(&b.1.name))
                });
                let n = leaves.len();
                (n, TreeNode {
                    name: format!("{} ({})", title_case(&ty), n),
                    rel_path: format!("2-entities/__type__/{}", ty),
                    is_dir: true,
                    children: leaves.into_iter().map(|(_, l)| l).collect(),
                    size_bytes: None,
                    is_new: false,
                    source: String::new(),
                    state_key: String::new(),
                })
            })
            .collect();
        type_children.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.name.cmp(&b.1.name)));
        out.push(TreeNode {
            name: format!("Entities ({}) · provisional", n_total),
            rel_path: "2-entities".to_string(),
            is_dir: true,
            children: type_children.into_iter().map(|(_, n)| n).collect(),
            size_bytes: None,
            is_new: false,
            source: String::new(),
            state_key: String::new(),
        });
    }
    out
}

/// Build the browse tree for an arbitrary `stages/` dir — shared by
/// `list_run_tree` (a run's stages) and `list_source_tree` (a vault set
/// or file's stages). Every rel_path it emits is relative to `stages/`,
/// so the per-stage content readers resolve identically whatever the
/// base. One root per stage, built by `STAGE_ROOTS`; a stage with
/// nothing to show yields no root.
pub(crate) fn build_stage_tree(stages: &Path) -> Vec<TreeNode> {
    STAGE_ROOTS.iter().filter_map(|(_, root)| root(stages)).collect()
}

/// Each stage's tree-root builder, in display order. Each builds from
/// its stage's `root_candidates`, the membership rule the content
/// readers' `stage_has_root` shares.
const STAGE_ROOTS: [(&str, fn(&Path) -> Option<TreeNode>); 6] = [
    (stage_layout::INGESTION, inputs_root),
    (stage_layout::EXTRACTION, facts_root),
    (stage_layout::ENTITIES, entities_root),
    (stage_layout::PATTERNS, patterns_root),
    (stage_layout::INSIGHTS, insights_root),
    (stage_layout::ACTIONS, actions_root),
];

/// Whether the tree built from `stages` shows `stage`'s root: its first
/// root candidate, found without opening any file.
fn stage_has_root(stages: &Path, stage: &str) -> bool {
    root_candidates(stages, stage).next().is_some()
}

/// The on-disk entries a stage's tree root is built from — the single
/// root-membership rule. Lazy and path-only: the root builders open each
/// candidate to count it and build its node, while `stage_has_root`
/// stops at the first one (a reader's presence check never reads
/// unrelated records).
fn root_candidates(stages: &Path, stage: &str) -> Box<dyn Iterator<Item = PathBuf>> {
    fn listing(dir: PathBuf, ext: &'static str) -> Box<dyn Iterator<Item = PathBuf>> {
        match std::fs::read_dir(dir) {
            Ok(entries) => Box::new(entries.flatten().map(|e| e.path()).filter(move |p| {
                p.extension().and_then(|s| s.to_str()) == Some(ext)
                    && p.file_stem().and_then(|s| s.to_str()).is_some()
            })),
            Err(_) => Box::new(std::iter::empty()),
        }
    }
    let dir = |sub: &str| stages.join(stage).join(sub);
    match stage {
        stage_layout::INGESTION => {
            match std::fs::read_dir(stages.join(stage_layout::INGESTION).join("documents")) {
                Ok(entries) => Box::new(entries.flatten().map(|e| e.path()).filter(|p| {
                    p.is_file()
                        && p.file_name()
                            .and_then(|s| s.to_str())
                            .is_some_and(|n| !n.starts_with('.'))
                })),
                Err(_) => Box::new(std::iter::empty()),
            }
        }
        stage_layout::EXTRACTION => listing(dir("facts"), "jsonl"),
        stage_layout::ENTITIES => listing(dir("entities"), "jsonl"),
        stage_layout::PATTERNS => listing(dir("patterns"), "json"),
        stage_layout::INSIGHTS | stage_layout::ACTIONS => {
            let marker = dir("phase_1_marker.json");
            Box::new(marker.exists().then_some(marker).into_iter())
        }
        _ => Box::new(std::iter::empty()),
    }
}

fn inputs_root(stages: &Path) -> Option<TreeNode> {
    let mut out: Vec<TreeNode> = Vec::new();

    // ── 0-inputs ─────────────────────────────────────────────────────────────
    // One entry per file under stages/00-ingestion/documents/. Each
    // leaf carries its on-disk byte size (the React tree renders it as
    // a kb/mb badge); the parent dir keeps the count in its label.
    let mut input_children: Vec<TreeNode> = Vec::new();
    let mut paths: Vec<PathBuf> = root_candidates(stages, stage_layout::INGESTION).collect();
    paths.sort();
    for p in paths {
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else { continue };
        let display_name = name.rsplit_once('.').map(|(stem, _)| stem).unwrap_or(name);
        let size = std::fs::metadata(&p).ok().map(|m| m.len());
        input_children.push(TreeNode {
            name: title_case(display_name),
            rel_path: format!("0-inputs/{}", name),
            is_dir: false,
            children: Vec::new(),
            size_bytes: size,
            is_new: false,
            source: String::new(),
            state_key: String::new(),
        });
    }
    if !input_children.is_empty() {
        let n = input_children.len();
        out.push(TreeNode {
            name: format!("Inputs ({})", n),
            rel_path: "0-inputs".to_string(),
            is_dir: true,
            children: input_children,
            size_bytes: None,
            is_new: false,
            source: String::new(),
            state_key: String::new(),
        });
    }
    out.pop()
}

fn facts_root(stages: &Path) -> Option<TreeNode> {
    let mut out: Vec<TreeNode> = Vec::new();

    // ── 1-facts ──────────────────────────────────────────────────────────────
    // One entry per per-topic JSONL bucket. Count = lines in that JSONL.
    // Children sorted by count desc.
    let mut fact_children: Vec<(usize, TreeNode)> = Vec::new();
    let mut total_facts = 0usize;
    for p in root_candidates(stages, stage_layout::EXTRACTION) {
        let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else { continue };
        let n = std::fs::read_to_string(&p)
            .map(|t| t.lines().filter(|l| !l.trim().is_empty()).count())
            .unwrap_or(0);
        total_facts += n;
        fact_children.push((n, TreeNode {
            name: format!("{} ({})", title_case(stem), n),
            rel_path: format!("1-facts/{}.md", stem),
            is_dir: false,
            children: Vec::new(),
            size_bytes: None,
            is_new: false,
            source: String::new(),
            state_key: String::new(),
        }));
    }
    if !fact_children.is_empty() {
        fact_children.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.name.cmp(&b.1.name)));
        out.push(TreeNode {
            name: format!("Facts ({})", total_facts),
            rel_path: "1-facts".to_string(),
            is_dir: true,
            children: fact_children.into_iter().map(|(_, n)| n).collect(),
            size_bytes: None,
            is_new: false,
            source: String::new(),
            state_key: String::new(),
        });
    }
    out.pop()
}

fn entities_root(stages: &Path) -> Option<TreeNode> {
    let mut out: Vec<TreeNode> = Vec::new();

    // ── 2-entities ───────────────────────────────────────────────────────────
    // One leaf per per-entity JSONL, grouped under a per-`entity_type`
    // node — the same shape facts get under per-topic nodes above
    // (group dir → `<bucket> (n)` → leaves), reusing the same
    // `(count, TreeNode)` + count-desc-then-name sort + `"{label} ({n})"`
    // badge idiom. The only structural delta vs facts: a fact's topic
    // *is* its file, while an entity's type is a field read from the
    // file's first line, so the type bucketing happens here in Rust.
    //
    // Two on-disk shapes share this dir:
    //
    //   (a) Stage 1 Phase 2 in-flight: multi-line mention stream — one
    //       line per (entity, fact) appended as extract LLM calls
    //       resolve. Each line carries `name` (LLM-emitted proper
    //       name) + `entity_type`; count = number of mention lines.
    //   (b) Post-Stage-2 Phase 1: single-line consolidated canonical
    //       record carrying `canonical_name` + `entity_type` +
    //       `evidence_fact_refs`; count = len(evidence_fact_refs).
    //
    // We discriminate by content (`canonical_name` field present) rather
    // than line count — a mention stream with exactly one mention line
    // would otherwise be mistaken for a canonical record and reported
    // with count=0 (no `evidence_fact_refs` field on a mention).
    // `entity_type` is present on the first line of both shapes; it
    // defaults to "other" (matching the pipeline's own default) when
    // absent or blank, so every entity lands in exactly one bucket.
    //
    // Entity leaf `rel_path` stays `2-entities/<stem>.md` regardless of
    // the type nesting: the React entity router regex and
    // `read_run_entity`'s `<id>.jsonl` join key off the bare stem, so
    // the type must NOT be encoded into the path. The per-type group
    // node carries a synthetic dir `rel_path` used only for
    // expand/collapse state; group dirs are never navigable.
    // (entity_type, Vec<(count, leaf)>) — linear find-or-insert; the
    // type set is tiny (person/place/org/concept/other) so a map is
    // overkill, and a Vec keeps insertion order out of the sort's way.
    let mut type_buckets: Vec<(String, Vec<(usize, TreeNode)>)> = Vec::new();
    let mut n_total = 0usize;
    for p in root_candidates(stages, stage_layout::ENTITIES) {
        let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else { continue };
        let (ty, display, count) = entity_leaf_info(&p, stem);
        let leaf = (count, TreeNode {
            name: format!("{} ({})", display, count),
            rel_path: format!("2-entities/{}.md", stem),
            is_dir: false,
            children: Vec::new(),
            size_bytes: None,
            is_new: false,
            source: String::new(),
            state_key: String::new(),
        });
        n_total += 1;
        match type_buckets.iter_mut().find(|(t, _)| *t == ty) {
            Some((_, v)) => v.push(leaf),
            None => type_buckets.push((ty, vec![leaf])),
        }
    }
    if n_total > 0 {
        // Build one group dir per type; per-type count = number of
        // entities of that type (children.len()), consistent with
        // every other tree node's badge. Leaves within a type sort
        // count-desc-then-name; the type groups sort the same way.
        let mut type_children: Vec<(usize, TreeNode)> = type_buckets
            .into_iter()
            .map(|(ty, mut leaves)| {
                leaves.sort_by(|a, b| {
                    b.0.cmp(&a.0).then_with(|| a.1.name.cmp(&b.1.name))
                });
                let n = leaves.len();
                (n, TreeNode {
                    name: format!("{} ({})", title_case(&ty), n),
                    rel_path: format!("2-entities/__type__/{}", ty),
                    is_dir: true,
                    children: leaves.into_iter().map(|(_, l)| l).collect(),
                    size_bytes: None,
                    is_new: false,
                    source: String::new(),
                    state_key: String::new(),
                })
            })
            .collect();
        type_children.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.name.cmp(&b.1.name)));
        out.push(TreeNode {
            name: format!("Entities ({})", n_total),
            rel_path: "2-entities".to_string(),
            is_dir: true,
            children: type_children.into_iter().map(|(_, n)| n).collect(),
            size_bytes: None,
            is_new: false,
            source: String::new(),
            state_key: String::new(),
        });
    }
    out.pop()
}

fn patterns_root(stages: &Path) -> Option<TreeNode> {
    let mut out: Vec<TreeNode> = Vec::new();

    // ── 3-patterns ───────────────────────────────────────────────────────────
    // One entry per per-topic JSON under stages/05-patterns/patterns/.
    // Count = len(patterns_array).
    let mut pat_children: Vec<(usize, TreeNode)> = Vec::new();
    let mut total_patterns = 0usize;
    for p in root_candidates(stages, stage_layout::PATTERNS) {
        let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else { continue };
        let n = std::fs::read_to_string(&p)
            .ok()
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
            .and_then(|v| v.as_array().map(|a| a.len()))
            .unwrap_or(0);
        total_patterns += n;
        pat_children.push((n, TreeNode {
            name: format!("{} ({})", title_case(stem), n),
            rel_path: format!("3-patterns/{}.md", stem),
            is_dir: false,
            children: Vec::new(),
            size_bytes: None,
            is_new: false,
            source: String::new(),
            state_key: String::new(),
        }));
    }
    if !pat_children.is_empty() {
        pat_children.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.name.cmp(&b.1.name)));
        out.push(TreeNode {
            name: format!("Patterns ({})", total_patterns),
            rel_path: "3-patterns".to_string(),
            is_dir: true,
            children: pat_children.into_iter().map(|(_, n)| n).collect(),
            size_bytes: None,
            is_new: false,
            source: String::new(),
            state_key: String::new(),
        });
    }
    out.pop()
}

// ── 4-insights / 5-actions ─────────────────────────────────────────────────
// Single virtual files exposed iff their phase markers exist.
fn marker_array_len(path: &Path, key: &str) -> usize {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| v.get(key).and_then(|x| x.as_array()).map(|a| a.len()))
        .unwrap_or(0)
}

fn insights_root(stages: &Path) -> Option<TreeNode> {
    let mut out: Vec<TreeNode> = Vec::new();

    if let Some(insights_path) = root_candidates(stages, stage_layout::INSIGHTS).next() {
        let n = marker_array_len(&insights_path, "cross_domain")
            + marker_array_len(&insights_path, "critical");
        out.push(TreeNode {
            name: format!("Insights ({})", n),
            rel_path: "4-insights.md".to_string(),
            is_dir: false,
            children: Vec::new(),
            size_bytes: None,
            is_new: false,
            source: String::new(),
            state_key: String::new(),
        });
    }
    out.pop()
}

fn actions_root(stages: &Path) -> Option<TreeNode> {
    let mut out: Vec<TreeNode> = Vec::new();

    if let Some(actions_path) = root_candidates(stages, stage_layout::ACTIONS).next() {
        let n = marker_array_len(&actions_path, "actions");
        out.push(TreeNode {
            name: format!("Actions ({})", n),
            rel_path: "5-actions.md".to_string(),
            is_dir: false,
            children: Vec::new(),
            size_bytes: None,
            is_new: false,
            source: String::new(),
            state_key: String::new(),
        });
    }
    out.pop()
}

/// Title-case a slug-style identifier ("daily-insights", "work_log") into
/// "Daily Insights", "Work Log". Idempotent on already-cased input.
pub(crate) fn title_case(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut at_word_start = true;
    for c in s.chars() {
        if c == '-' || c == '_' {
            out.push(' ');
            at_word_start = true;
        } else if at_word_start {
            for upper in c.to_uppercase() {
                out.push(upper);
            }
            at_word_start = false;
        } else {
            out.push(c);
        }
    }
    out
}

/// Read a text file inside a run's vault dir. Path is relative to the
/// vault dir (`rel_path` from `list_run_tree`). Sandboxed: rejects
/// absolute paths and any segment that escapes the run's vault dir
/// (e.g. `..`). Caps the read at 4 MiB so a pathological file can't
/// blow up memory or hang the UI thread; truncates with a trailing
/// notice when the cap is hit. The cap is enforced via a bounded
/// reader, NOT a post-read string trim — the previous shape allocated
/// the whole file before trimming, which defeated the point.
///
/// Read a `0-inputs/<file>` source from the run dir's preprocessed
/// documents. The only kind of textual content the in-app path opens
/// from disk now — every other view (facts / entities / patterns /
/// insights / actions) is rendered in React from structured data
/// returned by the per-stage commands below (`read_run_facts`,
/// `read_run_entities`, `read_run_patterns`, …).
pub(crate) fn read_run_file(run_id: String, rel_path: String) -> Result<String, String> {
    let log_dir = run_log_dir(&run_id)
        .ok_or_else(|| format!("run dir not found for run {}", run_id))?;
    read_doc_at(&log_dir.join("stages"), &rel_path)
}

/// Serve a `0-inputs/*` document from a vault SOURCE (set or file),
/// the source-addressed twin of `read_run_file`.
pub(crate) fn read_source_file(source: String, rel_path: String) -> Result<String, String> {
    // A file still on its FIRST ingestion has only the in-progress
    // `stages-new` overlay (e.g. an image whose vision pass is mid-flight);
    // the per-stage resolution serves its documents from there, exactly
    // when the tree shows its Inputs root from there.
    let stages = source_stages_dir_for(&source, stage_layout::INGESTION)
        .ok_or_else(|| format!("unresolvable source: {}", source))?;
    read_doc_at(&stages, &rel_path)
}

/// The document `0-inputs/<name>` under `<stages>/00-ingestion/documents/`:
/// its canonical path and its name. The name must be relative plain
/// components, and the canonical file must stay inside the canonical
/// documents root (a symlink can't lead out). A missing root or file is a
/// friendly "file not available", not a raw canonicalize error that leaks
/// the absolute path and reads as a crash; other failures (permissions,
/// IO) keep the diagnostic form.
fn doc_file<'a>(stages: &Path, rel_path: &'a str) -> Result<(PathBuf, &'a str), String> {
    if Path::new(rel_path).is_absolute() {
        return Err(format!("rel_path must be relative, got {:?}", rel_path));
    }
    let Some(rest) = rel_path.strip_prefix("0-inputs/") else {
        return Err(format!(
            "read_doc_at only serves 0-inputs/* paths; rendered \
            views go through the per-stage structured-data commands. \
            Got: {}",
            rel_path,
        ));
    };
    let name = Path::new(rest);
    if name.as_os_str().is_empty() || name.is_absolute() {
        return Err(format!("rel_path must name a document, got {:?}", rel_path));
    }
    for comp in name.components() {
        use std::path::Component;
        match comp {
            Component::Normal(_) => {}
            _ => return Err(format!("rel_path may not contain {:?}", comp)),
        }
    }
    let root = stages.join(stage_layout::INGESTION).join("documents");
    let canonical = |p: &Path| {
        p.canonicalize().map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                format!("file not available: {}", rest)
            } else {
                format!("canonicalize {:?}: {}", p, e)
            }
        })
    };
    let canon_root = canonical(&root)?;
    let canon_file = canonical(&root.join(rest))?;
    if !canon_file.starts_with(&canon_root) {
        return Err(format!("rel_path escapes its root: {:?}", canon_file));
    }
    Ok((canon_file, rest))
}

/// The vault file source that holds the document `0-inputs/<name>`. One
/// uploaded file can hold several documents (a journal split by year, a
/// prompt history split by month), all in that file's own dir, so a
/// document's name doesn't name its dir. `None` when no file dir holds
/// it, or more than one does (two uploaded files with the same name).
pub(crate) fn vault_document_source(rel_path: String) -> Option<String> {
    let holds = |source: &str| {
        source_stages_dir_for(source, stage_layout::INGESTION)
            .and_then(|stages| doc_file(&stages, &rel_path).ok())
            .is_some_and(|(p, _)| p.is_file())
    };
    let mut holders = std::fs::read_dir(vault_state_root())
        .ok()?
        .flatten()
        .filter_map(|e| e.file_name().to_str().map(|n| format!("file:{}", n)))
        .filter(|source| source.starts_with("file:file-") && holds(source));
    let first = holders.next()?;
    holders.next().is_none().then_some(first)
}

/// Read a preprocessed input document under `<stages>/00-ingestion/
/// documents/`. Only `0-inputs/*` paths are served; every rendered
/// view goes through the per-stage structured-data readers. Sandboxed
/// by `doc_file`.
pub(crate) fn read_doc_at(stages: &Path, rel_path: &str) -> Result<String, String> {
    use std::io::Read;
    const MAX_BYTES: u64 = 4 * 1024 * 1024;
    let (canon_file, _) = doc_file(stages, rel_path)?;
    let meta = std::fs::metadata(&canon_file)
        .map_err(|e| format!("stat {:?}: {}", canon_file, e))?;
    if !meta.is_file() {
        return Err(format!("{:?} is not a file", canon_file));
    }
    let truncated = meta.len() > MAX_BYTES;
    let f = std::fs::File::open(&canon_file)
        .map_err(|e| format!("open {:?}: {}", canon_file, e))?;
    let mut buf = Vec::with_capacity(std::cmp::min(meta.len(), MAX_BYTES) as usize);
    f.take(MAX_BYTES).read_to_end(&mut buf)
        .map_err(|e| format!("read {:?}: {}", canon_file, e))?;
    let text = String::from_utf8_lossy(&buf).into_owned();
    if truncated {
        return Ok(format!(
            "{}\n\n_… file truncated at {} MiB; open in an external editor for the full contents._",
            text,
            MAX_BYTES / (1024 * 1024)
        ));
    }
    Ok(text)
}

/// Locate a run's dir (the one holding its config.json).
pub(crate) fn run_log_dir(run_id: &str) -> Option<PathBuf> {
    find_run_config(run_id).and_then(|rj| rj.parent().map(|p| p.to_path_buf()))
}

#[derive(Serialize)]
pub(crate) struct EvidenceSpan {
    pub(crate) file_path: String,
    pub(crate) file_offset: u64,
    pub(crate) file_length: u64,
}

#[derive(Serialize)]
pub(crate) struct FactRecord {
    /// Stable per-topic-per-item-type id matching the anchor IDs the
    /// vault writer emits (e.g. "fact-1", "event-3"). The wikilink
    /// target `1-facts/<topic>.md#^fact-1` resolves to a heading with
    /// id="fact-1".
    pub(crate) id: String,
    pub(crate) topic: String,
    pub(crate) item_type: String,
    pub(crate) summary: String,
    /// Extraction confidence (0..1) carried straight from
    /// facts_by_topic.json. The frontend multiplies this by each
    /// pattern→fact match score to render a composite confidence on
    /// provenance rows. Defaults to 1.0 when missing so unweighted
    /// rows collapse to match-score-only.
    pub(crate) confidence: f64,
    pub(crate) evidence: Vec<EvidenceSpan>,
}

/// Read per-topic facts JSONL bucket files under
/// stages/03-extraction/facts/ for a run and return a flat list with
/// derived per-topic-per-item-type incremental IDs that match the
/// vault's heading anchors.
///
/// The same code path serves both the in-flight UI (during extraction,
/// each LLM call appends a line as it returns) and the canonical view
/// (post-Phase 3 sort). Returns an empty list when no JSONL files are
/// on disk — this is the "no marks to display" state, not an error.
pub(crate) fn read_run_facts(run_id: String) -> Vec<FactRecord> {
    match run_log_dir(&run_id) {
        Some(d) => facts_at(&d.join("stages")),
        None => Vec::new(),
    }
}

/// Source-addressed twin of `read_run_facts` (vault set or file). A
/// pre-consolidation set serves the union of its members' facts (the
/// provisional aggregate the set tree shows).
pub(crate) fn read_source_facts(source: String) -> Vec<FactRecord> {
    if let Some(dirs) = provisional_member_stage_dirs(&source) {
        return dirs.iter().flat_map(|d| facts_at(d)).collect();
    }
    match source_stages_dir_for(&source, stage_layout::EXTRACTION) {
        Some(stages) => facts_at(&stages),
        None => Vec::new(),
    }
}

pub(crate) fn facts_at(stages: &Path) -> Vec<FactRecord> {
    let facts_dir = stages.join(stage_layout::EXTRACTION).join("facts");
    if !facts_dir.is_dir() {
        return Vec::new();
    }
    // Iterate topics in sorted (filename) order so per-topic counters
    // are deterministic across calls.
    let mut paths: Vec<PathBuf> = match std::fs::read_dir(&facts_dir) {
        Ok(it) => it.flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("jsonl"))
            .collect(),
        Err(_) => return Vec::new(),
    };
    paths.sort();
    let mut out: Vec<FactRecord> = Vec::new();
    for path in paths {
        let topic = match path.file_stem().and_then(|s| s.to_str()) {
            Some(s) => s.to_string(),
            None => continue,
        };
        let Ok(text) = std::fs::read_to_string(&path) else { continue };
        let mut counters: std::collections::HashMap<String, u32> =
            std::collections::HashMap::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let item: serde_json::Value = match serde_json::from_str(line) {
                Ok(v) => v,
                Err(_) => continue, // skip torn / mid-write line; resume retries
            };
            // Per-topic JSONL uses the per-parent shorter schema:
            // "type" / "ref". Accept the legacy facts_by_topic.json
            // schema ("item_type" / "source_ref") too.
            let item_type = item
                .get("type")
                .or_else(|| item.get("item_type"))
                .and_then(|v| v.as_str())
                .unwrap_or("fact")
                .to_string();
            let counter = counters.entry(item_type.clone()).or_insert(0);
            *counter += 1;
            let id = format!("{}-{}", item_type, *counter);
            let summary = item
                .get("summary")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let confidence = item
                .get("confidence")
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0);
            let mut evidence: Vec<EvidenceSpan> = Vec::new();
            if let Some(ev_arr) = item.get("evidence").and_then(|v| v.as_array()) {
                for ev in ev_arr {
                    let file_path = ev
                        .get("file_path")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let file_offset = ev
                        .get("file_offset")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    let file_length = ev
                        .get("file_length")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    if file_path.is_empty() || file_length == 0 {
                        continue;
                    }
                    evidence.push(EvidenceSpan {
                        file_path,
                        file_offset,
                        file_length,
                    });
                }
            }
            if evidence.is_empty() {
                continue;
            }
            out.push(FactRecord {
                id: id.clone(),
                topic: topic.clone(),
                item_type,
                summary,
                confidence,
                evidence,
            });
        }
    }
    out
}

/// Return the per-topic JSONL bucket file's facts as a list of dicts.
/// Empty list when the topic doesn't exist or hasn't been written to
/// yet (in-flight pre-extraction). Each fact dict has the on-disk
/// schema: type, summary, evidence[], entities[], topics[], tags[],
/// occurred_at, occurred_at_text, confidence, relation_candidate.
pub(crate) fn read_run_facts_for_topic(run_id: String, topic: String) -> Vec<serde_json::Value> {
    match run_log_dir(&run_id) {
        Some(d) => facts_for_topic_at(&d.join("stages"), &topic),
        None => Vec::new(),
    }
}

/// Source-addressed twin of `read_run_facts_for_topic`. A
/// pre-consolidation set concatenates the topic's facts across members.
pub(crate) fn read_source_facts_for_topic(source: String, topic: String) -> Vec<serde_json::Value> {
    if let Some(dirs) = provisional_member_stage_dirs(&source) {
        return dirs.iter().flat_map(|d| facts_for_topic_at(d, &topic)).collect();
    }
    match source_stages_dir_for(&source, stage_layout::EXTRACTION) {
        Some(stages) => facts_for_topic_at(&stages, &topic),
        None => Vec::new(),
    }
}

pub(crate) fn facts_for_topic_at(stages: &Path, topic: &str) -> Vec<serde_json::Value> {
    let path = stages.join(stage_layout::EXTRACTION).join("facts")
        .join(format!("{}.jsonl", topic));
    let Ok(text) = std::fs::read_to_string(&path) else { return Vec::new() };
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect()
}

/// Return all per-topic facts as a {topic → list[fact dict]} map. Used
/// by views that need cross-topic awareness (entities cited-in-facts).
pub(crate) fn read_run_facts_all(run_id: String) -> serde_json::Value {
    match run_log_dir(&run_id) {
        Some(d) => facts_all_at(&d.join("stages")),
        None => serde_json::Value::Object(serde_json::Map::new()),
    }
}

/// Source-addressed twin of `read_run_facts_all`. A pre-consolidation
/// set merges the per-topic maps across members (arrays appended).
pub(crate) fn read_source_facts_all(source: String) -> serde_json::Value {
    if let Some(dirs) = provisional_member_stage_dirs(&source) {
        let mut merged = serde_json::Map::new();
        for d in &dirs {
            if let serde_json::Value::Object(m) = facts_all_at(d) {
                for (topic, items) in m {
                    let slot = merged
                        .entry(topic)
                        .or_insert_with(|| serde_json::Value::Array(Vec::new()));
                    if let (Some(dst), serde_json::Value::Array(src)) =
                        (slot.as_array_mut(), items)
                    {
                        dst.extend(src);
                    }
                }
            }
        }
        return serde_json::Value::Object(merged);
    }
    match source_stages_dir_for(&source, stage_layout::EXTRACTION) {
        Some(stages) => facts_all_at(&stages),
        None => serde_json::Value::Object(serde_json::Map::new()),
    }
}

pub(crate) fn facts_all_at(stages: &Path) -> serde_json::Value {
    let mut out = serde_json::Map::new();
    let facts_dir = stages.join(stage_layout::EXTRACTION).join("facts");
    if let Ok(entries) = std::fs::read_dir(&facts_dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) != Some("jsonl") { continue; }
            let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else { continue };
            let Ok(text) = std::fs::read_to_string(&p) else { continue };
            let items: Vec<serde_json::Value> = text.lines()
                .filter(|l| !l.trim().is_empty())
                .filter_map(|l| serde_json::from_str(l).ok())
                .collect();
            out.insert(stem.to_string(), serde_json::Value::Array(items));
        }
    }
    serde_json::Value::Object(out)
}

/// Return the full entities output: { subject, entities[], relations[] }.
/// Reads the canonical aggregate at stages/04-entities/phase_3_marker.json.
/// Returns null when the entities stage hasn't finished yet.
pub(crate) fn read_run_entities(run_id: String) -> serde_json::Value {
    match run_log_dir(&run_id) {
        Some(d) => entities_at(&d.join("stages")),
        None => serde_json::Value::Null,
    }
}

/// Source-addressed twin of `read_run_entities`. A set with no published
/// consolidation concatenates its members' per-file entities —
/// PRE-dedupe, so the payload is stamped `provisional: true` (the
/// panel can label it; consolidation's set-wide layer supersedes it).
/// The chat's availability read counts this same list.
pub(crate) fn read_source_entities(source: String) -> serde_json::Value {
    // A set: its own entities once a consolidation has published them (and
    // so put them in the set's store); until then, including while its first
    // consolidation is still running, the entities its members embedded.
    if let Some(id) = source.strip_prefix("set:") {
        let own = source_stages_dir_raw(&source)
            .map(|d| entities_at(&d))
            .unwrap_or(serde_json::Value::Null);
        if !own.is_null() {
            return own;
        }
        return members_entities(&member_stage_dirs(id).unwrap_or_default());
    }
    let own = match source_stages_dir_for(&source, stage_layout::ENTITIES) {
        Some(stages) => entities_at(&stages),
        None => serde_json::Value::Null,
    };
    if !own.is_null() {
        return own;
    }
    // A file whose job ran no entity summaries: the entities it embedded.
    source_stages_dir(&source)
        .map(|d| embedded_file_entities(&d))
        .unwrap_or(serde_json::Value::Null)
}

/// The members' entities that are in the set's store (`vault_entities`),
/// concatenated — PRE-dedupe, so the payload is stamped
/// `provisional: true`. Null when no member has any.
fn members_entities(dirs: &[PathBuf]) -> serde_json::Value {
    let members: Vec<serde_json::Value> = dirs
        .iter()
        .map(|d| match entities_at(d) {
            serde_json::Value::Null => embedded_file_entities(d),
            mut v => {
                // A summarized member: only its rows the job copied.
                let ids = vault_entities(d);
                if let Some(a) = v.get_mut("entities").and_then(|a| a.as_array_mut()) {
                    a.retain(|e| e["canonical_id"].as_str().is_some_and(|id| ids.contains(id)));
                }
                v
            }
        })
        .filter(|v| v["entities"].as_array().is_some_and(|a| !a.is_empty()))
        .collect();
    if members.is_empty() {
        return serde_json::Value::Null;
    }
    let mut entities: Vec<serde_json::Value> = Vec::new();
    let mut relations: Vec<serde_json::Value> = Vec::new();
    let subject = members[0].get("subject").cloned()
        .unwrap_or(serde_json::Value::Null);
    for m in members {
        if let Some(a) = m.get("entities").and_then(|v| v.as_array()) {
            entities.extend(a.iter().cloned());
        }
        if let Some(a) = m.get("relations").and_then(|v| v.as_array()) {
            relations.extend(a.iter().cloned());
        }
    }
    serde_json::json!({
        "subject": subject,
        "entities": entities,
        "relations": relations,
        "provisional": true,
    })
}

/// The entities whose rows a file job wrote and copied into the vault, as
/// its embeddings marker lists them. A job from before file jobs did lists
/// none, and neither does one whose entities all failed to embed.
fn vault_entities(stages: &Path) -> std::collections::HashSet<String> {
    std::fs::read_to_string(stages.join(stage_layout::EMBEDDINGS).join("phase_1_marker.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| v.get("vault_entities").and_then(|a| a.as_array()).cloned())
        .unwrap_or_default()
        .iter()
        .filter_map(|id| id.as_str().map(str::to_string))
        .collect()
}

/// A file's entities in the vault's store, as its tree lists them (one
/// record per entity file, as `entity_at` reads it), for a file whose job
/// ran no entity summaries and so wrote no entities marker. Null when
/// there are none.
fn embedded_file_entities(stages: &Path) -> serde_json::Value {
    let ids = vault_entities(stages);
    if ids.is_empty() {
        return serde_json::Value::Null;
    }
    let entities: Vec<serde_json::Value> = root_candidates(stages, stage_layout::ENTITIES)
        .filter_map(|p| p.file_stem().and_then(|s| s.to_str()).map(str::to_string))
        .filter(|id| ids.contains(id))
        .map(|id| entity_at(stages, &id))
        .filter(|v| !v.is_null())
        .collect();
    if entities.is_empty() {
        return serde_json::Value::Null;
    }
    serde_json::json!({ "entities": entities })
}

pub(crate) fn entities_at(stages: &Path) -> serde_json::Value {
    let path = stages.join(stage_layout::ENTITIES).join("phase_3_marker.json");
    std::fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or(serde_json::Value::Null)
}

/// Return one entity's record from stages/04-entities/entities/<id>.jsonl.
///
/// The on-disk shape evolves with the pipeline: during Stage 1 Phase 2
/// the file is a multi-line per-mention stream (one line per
/// (entity, fact) pairing), and from Stage 2 Phase 1 onwards it's a
/// single-line consolidated canonical record. We discriminate by the
/// `canonical_name` field — the same key `list_run_tree` uses to pick
/// between mention-line counting and `evidence_fact_refs` counting,
/// so the run tree's count badge and the panel's `mention_count`
/// agree on every shape.
///
/// - Canonical (single line, has `canonical_name`): return verbatim.
/// - Mention stream (multi-line, no `canonical_name`): synthesize a
///   `_state: "consolidating"` record carrying the live mention list +
///   line-count `mention_count`. The panel renders an in-flight view
///   instead of misreading a lone mention dict as a canonical record
///   (which would leave `mention_count` undefined and the body empty
///   while the run tree's count badge already shows N).
pub(crate) fn read_run_entity(run_id: String, entity_id: String) -> serde_json::Value {
    match run_log_dir(&run_id) {
        Some(d) => entity_at(&d.join("stages"), &entity_id),
        None => serde_json::Value::Null,
    }
}

/// Source-addressed twin of `read_run_entity`. A pre-consolidation set
/// serves the first member holding the id (same-id entities across
/// files are one pre-dedupe preview leaf in the provisional tree).
pub(crate) fn read_source_entity(source: String, entity_id: String) -> serde_json::Value {
    if let Some(dirs) = provisional_member_stage_dirs(&source) {
        return dirs
            .iter()
            .map(|d| entity_at(d, &entity_id))
            .find(|v| !v.is_null())
            .unwrap_or(serde_json::Value::Null);
    }
    let found = match source_stages_dir_for(&source, stage_layout::ENTITIES) {
        Some(stages) => entity_at(&stages, &entity_id),
        None => serde_json::Value::Null,
    };
    if !found.is_null() {
        return found;
    }
    // An entity first named by a file that finished after the set's last
    // consolidation: searchable through that file's rows, not yet in the
    // set's own. Opened from the member that embedded it.
    match source.strip_prefix("set:").and_then(member_stage_dirs) {
        Some(dirs) => dirs
            .iter()
            .filter(|d| vault_entities(d).contains(&entity_id))
            .map(|d| entity_at(d, &entity_id))
            .find(|v| !v.is_null())
            .unwrap_or(serde_json::Value::Null),
        None => serde_json::Value::Null,
    }
}

pub(crate) fn entity_at(stages: &Path, entity_id: &str) -> serde_json::Value {
    let path = stages.join(stage_layout::ENTITIES).join("entities")
        .join(format!("{}.jsonl", entity_id));
    let Ok(text) = std::fs::read_to_string(&path) else {
        return serde_json::Value::Null;
    };
    let lines: Vec<serde_json::Value> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    let Some(first) = lines.first() else { return serde_json::Value::Null };
    if first.get("canonical_name").is_some() {
        // Canonical post-Stage-2 record. The on-disk write is a single
        // atomic replace via .tmp+rename, so a well-formed file has
        // exactly one canonical line; LAST is defensive against any
        // future writer that appends instead of rewriting.
        return lines.into_iter().last().unwrap_or(serde_json::Value::Null);
    }
    let display_name = first
        .get("name")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    let entity_type = first
        .get("entity_type")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    let mut topics_seen: Vec<String> = Vec::new();
    for ln in &lines {
        if let Some(arr) = ln.get("topics").and_then(|x| x.as_array()) {
            for t in arr {
                if let Some(s) = t.as_str() {
                    if !topics_seen.iter().any(|x| x == s) {
                        topics_seen.push(s.to_string());
                    }
                }
            }
        } else if let Some(s) = ln.get("topic").and_then(|x| x.as_str()) {
            if !topics_seen.iter().any(|x| x == s) {
                topics_seen.push(s.to_string());
            }
        }
    }
    serde_json::json!({
        "_state": "consolidating",
        "canonical_name": display_name,
        "entity_type": entity_type,
        "mention_count": lines.len(),
        "topics": topics_seen,
        "mentions": lines,
        // Empty arrays so the panel's section gates (refs.length > 0,
        // aliases.length > 0) skip rendering canonical-only sections
        // without crashing on undefined.
        "evidence_fact_refs": [],
        "aliases": [],
    })
}

/// Return patterns for a single topic. Empty list when the topic file
/// doesn't exist (patterns stage in progress or no patterns produced).
/// Per-topic files live under stages/05-patterns/patterns/<TOPIC>.json;
/// the stage marker (phase_1_marker.json) sits at the stage root and
/// is naturally excluded by the path.
pub(crate) fn read_run_patterns_for_topic(run_id: String, topic: String) -> Vec<serde_json::Value> {
    match run_log_dir(&run_id) {
        Some(d) => patterns_for_topic_at(&d.join("stages"), &topic),
        None => Vec::new(),
    }
}

/// Source-addressed twin of `read_run_patterns_for_topic`.
pub(crate) fn read_source_patterns_for_topic(source: String, topic: String) -> Vec<serde_json::Value> {
    match source_stages_dir_for(&source, stage_layout::PATTERNS) {
        Some(stages) => patterns_for_topic_at(&stages, &topic),
        None => Vec::new(),
    }
}

pub(crate) fn patterns_for_topic_at(stages: &Path, topic: &str) -> Vec<serde_json::Value> {
    let path = stages.join(stage_layout::PATTERNS)
        .join("patterns")
        .join(format!("{}.json", topic));
    let Ok(text) = std::fs::read_to_string(&path) else { return Vec::new() };
    serde_json::from_str::<Vec<serde_json::Value>>(&text).unwrap_or_default()
}

/// Return all per-topic patterns as a {topic → list[pattern dict]} map.
pub(crate) fn read_run_patterns_all(run_id: String) -> serde_json::Value {
    match run_log_dir(&run_id) {
        Some(d) => patterns_all_at(&d.join("stages")),
        None => serde_json::Value::Object(serde_json::Map::new()),
    }
}

/// Source-addressed twin of `read_run_patterns_all`.
pub(crate) fn read_source_patterns_all(source: String) -> serde_json::Value {
    match source_stages_dir_for(&source, stage_layout::PATTERNS) {
        Some(stages) => patterns_all_at(&stages),
        None => serde_json::Value::Object(serde_json::Map::new()),
    }
}

pub(crate) fn patterns_all_at(stages: &Path) -> serde_json::Value {
    let mut out = serde_json::Map::new();
    let pats_dir = stages.join(stage_layout::PATTERNS).join("patterns");
    if let Ok(entries) = std::fs::read_dir(&pats_dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) != Some("json") { continue; }
            let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else { continue };
            let Ok(text) = std::fs::read_to_string(&p) else { continue };
            if let Ok(arr) = serde_json::from_str::<Vec<serde_json::Value>>(&text) {
                out.insert(stem.to_string(), serde_json::Value::Array(arr));
            }
        }
    }
    serde_json::Value::Object(out)
}

/// Return the insights stage payload: { cross_domain[], critical[] }.
pub(crate) fn read_run_insights(run_id: String) -> serde_json::Value {
    match run_log_dir(&run_id) {
        Some(d) => insights_at(&d.join("stages")),
        None => serde_json::Value::Null,
    }
}

/// Source-addressed twin of `read_run_insights`.
pub(crate) fn read_source_insights(source: String) -> serde_json::Value {
    match source_stages_dir_for(&source, stage_layout::INSIGHTS) {
        Some(stages) => insights_at(&stages),
        None => serde_json::Value::Null,
    }
}

pub(crate) fn insights_at(stages: &Path) -> serde_json::Value {
    let path = stages.join(stage_layout::INSIGHTS).join("phase_1_marker.json");
    std::fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or(serde_json::Value::Null)
}

/// Return the actions stage payload: { actions[] }.
pub(crate) fn read_run_actions(run_id: String) -> serde_json::Value {
    match run_log_dir(&run_id) {
        Some(d) => actions_at(&d.join("stages")),
        None => serde_json::Value::Null,
    }
}

/// Source-addressed twin of `read_run_actions`.
pub(crate) fn read_source_actions(source: String) -> serde_json::Value {
    match source_stages_dir_for(&source, stage_layout::ACTIONS) {
        Some(stages) => actions_at(&stages),
        None => serde_json::Value::Null,
    }
}

pub(crate) fn actions_at(stages: &Path) -> serde_json::Value {
    let path = stages.join(stage_layout::ACTIONS).join("phase_1_marker.json");
    std::fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or(serde_json::Value::Null)
}

#[derive(Serialize)]
pub(crate) struct VaultInput {
    /// Absolute source path — the config `sets.vault` membership key.
    pub(crate) source_path: String,
    /// Vault file-dir name (`file-<basename>` [` (2)`…]) resolved via
    /// the dir's `.source.json` marker. Empty when the file hasn't been
    /// published to the vault yet (fast-ingest not finished) — the row
    /// still shows, but isn't browsable.
    pub(crate) file_key: String,
    /// Display basename.
    pub(crate) name: String,
    /// The file dir exists on disk → its records/document are browsable.
    pub(crate) ready: bool,
    /// The input preprocessed into more than one sub-document (a Day
    /// One journal → many entries).
    pub(crate) split: bool,
    pub(crate) doc_count: usize,
    pub(crate) size_bytes: Option<u64>,
}

/// The vault's Inputs section: live `vault`-set membership (from
/// config `sets.vault`), each row resolved to its vault file dir so the
/// UI can expand it to that file's records or open its document. Order
/// follows the config membership list.
pub(crate) fn list_vault_inputs() -> Vec<VaultInput> {
    let cfg = get_config();
    let members: Vec<String> = cfg
        .get("sets")
        .and_then(|s| s.get("vault"))
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
        .unwrap_or_default();

    // One scan of the vault root builds source_path → file-dir name.
    let mut by_source: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    if let Ok(entries) = std::fs::read_dir(vault_state_root()) {
        for e in entries.flatten() {
            let Some(name) = e.file_name().to_str().map(|s| s.to_string()) else { continue };
            if !name.starts_with("file-") {
                continue;
            }
            let marker = e.path().join(".source.json");
            if let Some(sp) = std::fs::read_to_string(&marker)
                .ok()
                .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
                .and_then(|v| v.get("source_path").and_then(|x| x.as_str()).map(|s| s.to_string()))
            {
                // A file's dir is allocated when its first job starts:
                // it is ready once something is published in it.
                let base = e.path();
                if base.join("stages").is_dir() || base.join("stages-new").is_dir() {
                    by_source.insert(sp, name);
                }
            }
        }
    }

    members
        .into_iter()
        .map(|source_path| {
            let name = std::path::Path::new(&source_path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&source_path)
                .to_string();
            let size_bytes = std::fs::metadata(&source_path).ok().map(|m| m.len());
            let file_key = by_source.get(&source_path).cloned().unwrap_or_default();
            let ready = !file_key.is_empty();
            // Split detection: a "section" is a preprocessed SUB-DOCUMENT
            // (one merged .md per file_id) — e.g. a Day One journal the
            // ingestor splits BY YEAR into 2018/2022/2026 file_ids. Count
            // DISTINCT file_ids, not the raw entries under them (2 entries
            // in 2018 is still one section). A plain file is one file_id →
            // not split.
            let mut doc_count = 0usize;
            if ready {
                // Overlay-aware resolution (promoted else stages-new):
                // mid-FIRST-ingest only the overlay exists, and a
                // canonical-only read left doc_count=0 → a split journal
                // rendered as a plain single file until its full ingest
                // promoted.
                if let Some(stages) =
                    source_stages_dir(&format!("file:{}", file_key))
                {
                    let marker = stages
                        .join(stage_layout::INGESTION)
                        .join("phase_1_marker.json");
                    doc_count = distinct_file_ids(&marker).len();
                }
            }
            VaultInput {
                source_path,
                file_key,
                name,
                ready,
                split: doc_count > 1,
                doc_count,
                size_bytes,
            }
        })
        .collect()
}

/// The ordered set of distinct `file_id`s in an ingestion marker — one
/// per preprocessed sub-document (merged `.md`). Insertion order is the
/// marker's document order, so sections render oldest-first as the
/// ingestor emitted them.
pub(crate) fn distinct_file_ids(marker: &Path) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let docs = std::fs::read_to_string(marker)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| v.get("documents").and_then(|d| d.as_array()).cloned())
        .unwrap_or_default();
    for d in docs {
        if let Some(fid) = d.get("file_id").and_then(|x| x.as_str()) {
            if !out.iter().any(|f| f == fid) {
                out.push(fid.to_string());
            }
        }
    }
    out
}

#[derive(Serialize)]
pub(crate) struct VaultSection {
    /// The sub-document's file_id (the merged `.md` stem).
    pub(crate) file_id: String,
    /// Browse target under a `file:<key>` source — opens this section's
    /// document in the right pane.
    pub(crate) rel_path: String,
    /// Human label: the entries' shared year (a Day One journal splits by
    /// year), falling back to a min–max range, then the file_id.
    pub(crate) label: String,
    /// How many dated entries this section holds.
    pub(crate) entry_count: usize,
}

/// List a vault file's sections — its preprocessed sub-documents. For a
/// journal the ingestor splits by year, so each section is one year's
/// document (2018, 2022, 2026…); a plain file has a single section. The
/// UI renders these under a split input and opens one on click.
pub(crate) fn list_vault_input_sections(file_key: String) -> Vec<VaultSection> {
    let Some(stages) = source_stages_dir(&format!("file:{}", file_key)) else {
        return Vec::new();
    };
    let marker = stages.join(stage_layout::INGESTION).join("phase_1_marker.json");
    let docs = std::fs::read_to_string(&marker)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| v.get("documents").and_then(|d| d.as_array()).cloned())
        .unwrap_or_default();
    // Group entries by file_id in first-seen order; collect the years
    // seen (from each entry's YYYY-MM-DD date) so the label is the year.
    let mut order: Vec<String> = Vec::new();
    let mut counts: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    let mut years: std::collections::HashMap<String, Vec<String>> =
        std::collections::HashMap::new();
    for d in &docs {
        let Some(fid) = d.get("file_id").and_then(|x| x.as_str()) else { continue };
        if !order.iter().any(|f| f == fid) {
            order.push(fid.to_string());
        }
        *counts.entry(fid.to_string()).or_insert(0) += 1;
        if let Some(date) = d.get("date").and_then(|x| x.as_str()) {
            if date.len() >= 4 {
                let y = date[..4].to_string();
                let ys = years.entry(fid.to_string()).or_default();
                if !ys.contains(&y) {
                    ys.push(y);
                }
            }
        }
    }
    order
        .into_iter()
        .map(|fid| {
            let mut ys = years.get(&fid).cloned().unwrap_or_default();
            ys.sort();
            let label = match ys.len() {
                0 => fid.clone(),
                1 => ys[0].clone(),
                _ => format!("{}–{}", ys[0], ys[ys.len() - 1]),
            };
            VaultSection {
                rel_path: format!("0-inputs/{}.md", fid),
                entry_count: *counts.get(&fid).unwrap_or(&0),
                file_id: fid,
                label,
            }
        })
        .collect()
}

/// Resolve the dir whose `llm-calls.jsonl` backs a job's per-call view.
/// Pipeline runs live under `jobs/<type>/` (found via `run_log_dir`);
/// chat jobs (#1064) are conversation dirs under `chats_root()` that carry
/// the SAME `llm-calls/v1` stream (the engine host re-points the logger
/// there — see host.py `_point_telemetry_at`) but have no `config.json`, so
/// they don't resolve through `run_log_dir`. Fall back to the convo dir
/// when it exists and actually holds a calls log, so a chat job's Details
/// modal renders its LLM calls through the identical reader+table pipeline
/// runs use. Only a plain name is joined under `chats_root()` (convo ids
/// are single-segment perma-ids), and only a current conversation's: one
/// from before the single vault is never listed, so it is never read.
fn calls_log_dir(run_id: &str) -> Option<PathBuf> {
    if let Some(dir) = run_log_dir(run_id) {
        return Some(dir);
    }
    if !is_leaf_name(run_id) || convo_predates_single_vault(run_id) {
        return None;
    }
    let convo = chats_root().join(run_id);
    convo.join("llm-calls.jsonl").is_file().then_some(convo)
}

/// Materialize the rollup payload for a run on demand — feeds the
/// Details modal (issue #104) which renders per-stage outcome buckets,
/// retry chains, and per-call rows. Returns null when neither the
/// event log nor a legacy llm-stats.json have any data (deleted runs,
/// runs that died before any LLM call landed).
///
/// Issue #189 — llm-stats.json is no longer written. The materialized
/// payload is the canonical shape; same code path running and
/// finished, so the modal renders identical content for in-flight vs.
/// completed runs by construction.
///
/// Legacy fallback: very old runs may have llm-stats.json on disk
/// without an llm-calls.jsonl (pre-#165 dump format). That file gets
/// read only when materialization yields nothing.
///
/// On top of either shape, each call gets a `cached_now` boolean
/// stamped from a live filesystem check at the cache path — the
/// rollup's `cached` flag captures "served from cache at run time"
/// (historical), while `cached_now` answers "is the response still in
/// the cache right now?" so the UI's per-call cache-bust button can
/// show only for entries that still exist on disk.
pub(crate) fn read_run_llm_stats(run_id: String) -> serde_json::Value {
    let Some(log_dir) = calls_log_dir(&run_id) else { return serde_json::Value::Null };
    let materialized = materialize_llm_stats_cached(&log_dir);
    let mut data: serde_json::Value = if !materialized.is_null() {
        materialized
    } else {
        // Legacy fallback: pre-#165 runs may carry llm-stats.json
        // without an event log.
        let path = log_dir.join("llm-stats.json");
        match std::fs::read_to_string(&path)
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
        {
            Some(v) => v,
            None => return serde_json::Value::Null,
        }
    };
    // Overlay live token state for in-flight calls. The materializer
    // walks jsonl which only contains the one-shot stream_progress
    // event per call (TTFT marker); the running chars/3 estimates
    // flow through the stdout heartbeat into an in-memory map kept
    // by spawn_python_job. Without this overlay the modal would show
    // null token counts on every in-flight row between begin and end.
    overlay_live_token_state(&mut data, &run_id);
    // Stamp cached_now per call. Read once: cache_root() reads $HOME
    // and per-call check is a metadata().is_ok() — so even at hundreds
    // of calls per run this is sub-ms.
    let croot = cache_root();
    if let Some(calls) = data.get_mut("calls").and_then(|v| v.as_array_mut()) {
        for c in calls.iter_mut() {
            let stage = c
                .get("stage")
                .and_then(|s| s.as_str())
                .unwrap_or("_unknown")
                .to_string();
            let key = c
                .get("cache_key")
                .and_then(|s| s.as_str())
                .map(|s| s.to_string());
            let exists = match key {
                Some(k) if !k.is_empty() => {
                    let safe_bucket: String = stage
                        .chars()
                        .map(|ch| if ch.is_alphanumeric() || ch == '-' || ch == '_' { ch } else { '_' })
                        .collect();
                    croot.join(safe_bucket).join(format!("{}.json", k)).is_file()
                }
                _ => false,
            };
            if let Some(obj) = c.as_object_mut() {
                obj.insert(
                    "cached_now".to_string(),
                    serde_json::Value::Bool(exists),
                );
            }
        }
    }
    data
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::test_support::*;

    #[test]
    fn source_stages_dir_resolves_set_and_file() {
        with_home_dir(|home| {
            let vault = home.join(".basevault").join("vault");
            let set = source_stages_dir("set:vault").unwrap();
            assert_eq!(set, vault.join("set-vault").join("stages"));
            let file = source_stages_dir("file:file-notes.md").unwrap();
            assert_eq!(file, vault.join("file-notes.md").join("stages"));
        });
    }

    #[test]
    fn source_stages_dir_rejects_escapes_and_bad_keys() {
        with_home_dir(|_| {
            // Traversal / separators / empty are rejected on both prefixes.
            assert!(source_stages_dir("set:../etc").is_none());
            assert!(source_stages_dir("set:a/b").is_none());
            assert!(source_stages_dir("set:").is_none());
            assert!(source_stages_dir("file:../secret").is_none());
            assert!(source_stages_dir("file:file-a/b").is_none());
            // A file token that isn't a `file-…` dir can't address set dirs
            // or vault-root siblings.
            assert!(source_stages_dir("file:set-vault").is_none());
            assert!(source_stages_dir("file:vectors.db").is_none());
        });
    }

    #[test]
    fn list_vault_inputs_reflects_config_membership_and_readiness() {
        with_home_dir(|home| {
            let base = home.join(".basevault");
            std::fs::create_dir_all(&base).unwrap();
            // Two members; only the first has been published to the vault.
            std::fs::write(
                base.join("config.json"),
                serde_json::json!({
                    "sets": { "vault": ["/in/a.md", "/in/b.md"] }
                })
                .to_string(),
            )
            .unwrap();
            let fdir = base.join("vault").join("file-a.md");
            let docs = fdir.join("stages").join(stage_layout::INGESTION);
            std::fs::create_dir_all(&docs).unwrap();
            std::fs::write(
                fdir.join(".source.json"),
                serde_json::json!({ "source_path": "/in/a.md" }).to_string(),
            )
            .unwrap();
            std::fs::write(
                docs.join("phase_1_marker.json"),
                serde_json::json!({ "documents": [{"file_id": "a.md"}] }).to_string(),
            )
            .unwrap();
            // The second's dir is allocated (its first job started) but
            // holds nothing published yet.
            let bdir = base.join("vault").join("file-b.md");
            std::fs::create_dir_all(&bdir).unwrap();
            std::fs::write(
                bdir.join(".source.json"),
                serde_json::json!({ "source_path": "/in/b.md" }).to_string(),
            )
            .unwrap();

            let inputs = list_vault_inputs();
            assert_eq!(inputs.len(), 2);
            assert_eq!(inputs[0].source_path, "/in/a.md");
            assert_eq!(inputs[0].file_key, "file-a.md");
            assert!(inputs[0].ready && !inputs[0].split && inputs[0].doc_count == 1);
            // Unpublished member: shows in the list, not browsable.
            assert_eq!(inputs[1].source_path, "/in/b.md");
            assert!(inputs[1].file_key.is_empty() && !inputs[1].ready);
        });
    }

    #[test]
    fn split_detection_reads_the_overlay_mid_first_ingest() {
        with_home_dir(|home| {
            let base = home.join(".basevault");
            std::fs::create_dir_all(&base).unwrap();
            std::fs::write(
                base.join("config.json"),
                serde_json::json!({ "sets": { "vault": ["/in/journal.json"] } })
                    .to_string(),
            )
            .unwrap();
            // Mid-FIRST-ingest: the file dir has ONLY the stages-new
            // overlay — a split journal must still report its sections
            // (a canonical-only marker read rendered it as a plain
            // single file until the full ingest promoted).
            let ing = base.join("vault").join("file-journal.json")
                .join("stages-new").join(stage_layout::INGESTION);
            std::fs::create_dir_all(&ing).unwrap();
            std::fs::write(
                base.join("vault").join("file-journal.json").join(".source.json"),
                serde_json::json!({ "source_path": "/in/journal.json" }).to_string(),
            )
            .unwrap();
            std::fs::write(
                ing.join("phase_1_marker.json"),
                serde_json::json!({ "documents": [
                    {"file_id": "journal-2018.json"},
                    {"file_id": "journal-2022.json"},
                ]})
                .to_string(),
            )
            .unwrap();
            let inputs = list_vault_inputs();
            assert_eq!(inputs.len(), 1);
            assert!(inputs[0].ready);
            assert!(inputs[0].split, "overlay-only split journal must read split");
            assert_eq!(inputs[0].doc_count, 2);
        });
    }

    #[test]
    fn vault_sections_are_years_not_entries() {
        with_home_dir(|home| {
            let stages = home
                .join(".basevault").join("vault")
                .join("file-journal.json").join("stages");
            let ing = stages.join(stage_layout::INGESTION);
            std::fs::create_dir_all(&ing).unwrap();
            // A journal split by year: 2018 (2 entries), 2022 (1 entry).
            std::fs::write(
                ing.join("phase_1_marker.json"),
                serde_json::json!({ "documents": [
                    {"file_id": "journal-2018.json", "date": "2018-04-12"},
                    {"file_id": "journal-2018.json", "date": "2018-09-23"},
                    {"file_id": "journal-2022.json", "date": "2022-02-08"},
                ]})
                .to_string(),
            )
            .unwrap();
            // Sections count YEARS (file_ids), not entries.
            let secs = list_vault_input_sections("file-journal.json".to_string());
            assert_eq!(secs.len(), 2);
            assert_eq!(secs[0].label, "2018");
            assert_eq!(secs[0].entry_count, 2);
            assert_eq!(secs[0].rel_path, "0-inputs/journal-2018.json.md");
            assert_eq!(secs[1].label, "2022");
            assert_eq!(secs[1].entry_count, 1);
            // list_vault_inputs' split count matches (2 sections, not 3 entries).
            let marker = ing.join("phase_1_marker.json");
            assert_eq!(distinct_file_ids(&marker).len(), 2);
        });
    }

    // Write `documents/<name>` under a vault file dir's canonical stages.
    fn seed_vault_doc(home: &Path, file_key: &str, name: &str) {
        let docs = home.join(".basevault").join("vault").join(file_key)
            .join("stages").join(stage_layout::INGESTION).join("documents");
        std::fs::create_dir_all(&docs).unwrap();
        std::fs::write(docs.join(name), "text").unwrap();
    }

    #[test]
    fn document_source_finds_the_uploaded_files_dir_for_a_split_document() {
        with_home_dir(|home| {
            // A journal split by year and a prompt history split by month:
            // every document lives in its uploaded file's own dir.
            seed_vault_doc(home, "file-journal.json", "journal.json.md");
            seed_vault_doc(home, "file-journal.json", "journal-2018.json.md");
            seed_vault_doc(home, "file-history.jsonl", "history.jsonl::month_2024-03.md");
            let find = |rel: &str| vault_document_source(rel.to_string());
            let journal = Some("file:file-journal.json".to_string());
            assert_eq!(find("0-inputs/journal-2018.json.md"), journal);
            assert_eq!(find("0-inputs/journal.json.md"), journal);
            assert_eq!(
                find("0-inputs/history.jsonl::month_2024-03.md"),
                Some("file:file-history.jsonl".to_string()),
            );
            // No file holds it.
            assert_eq!(find("0-inputs/journal-2016.json.md"), None);
        });
    }

    #[test]
    fn document_source_refuses_to_guess_between_same_named_files() {
        with_home_dir(|home| {
            // Two uploaded files named notes.md: both documents are notes.md.md.
            seed_vault_doc(home, "file-notes.md", "notes.md.md");
            seed_vault_doc(home, "file-notes.md (2)", "notes.md.md");
            assert_eq!(vault_document_source("0-inputs/notes.md.md".to_string()), None);
        });
    }

    #[test]
    fn document_source_stays_inside_the_documents_root() {
        with_home_dir(|home| {
            seed_vault_doc(home, "file-journal.json", "journal.json.md");
            let docs = home.join(".basevault").join("vault").join("file-journal.json")
                .join("stages").join(stage_layout::INGESTION).join("documents");
            // A real file just outside the documents root, and a symlink
            // inside it that leads there.
            std::fs::write(docs.parent().unwrap().join("outside.md"), "x").unwrap();
            std::os::unix::fs::symlink(docs.parent().unwrap().join("outside.md"), docs.join("link.md"))
                .unwrap();
            for rel in [
                "0-inputs/../outside.md",
                "0-inputs//etc/hosts",
                "0-inputs/",
                "0-inputs/link.md",
            ] {
                assert_eq!(vault_document_source(rel.to_string()), None, "{rel}");
                let stages = docs.parent().unwrap().parent().unwrap();
                assert!(read_doc_at(stages, rel).is_err(), "{rel}");
            }
            assert_eq!(
                vault_document_source("0-inputs/journal.json.md".to_string()),
                Some("file:file-journal.json".to_string()),
            );
        });
    }

    #[test]
    fn build_stage_tree_reads_consolidated_stages() {
        with_home_dir(|home| {
            let stages = home.join("s");
            let ents = stages.join(stage_layout::ENTITIES).join("entities");
            std::fs::create_dir_all(&ents).unwrap();
            std::fs::write(
                ents.join("acme.jsonl"),
                serde_json::json!({
                    "canonical_name": "Acme", "entity_type": "org",
                    "evidence_fact_refs": ["fact-1", "fact-2"]
                })
                .to_string(),
            )
            .unwrap();
            let tree = build_stage_tree(&stages);
            let ent_node = tree.iter().find(|n| n.rel_path == "2-entities").unwrap();
            assert_eq!(ent_node.name, "Entities (1)");
        });
    }

    #[test]
    fn read_run_llm_stats_falls_back_to_legacy_file_when_jsonl_missing() {
        // Issue #189: legacy fallback for very old runs whose
        // llm-calls.jsonl is missing/empty. The materializer returns
        // null; read_run_llm_stats then reads the on-disk
        // llm-stats.json. The fresh derivation path is preferred when
        // the jsonl exists.
        with_home_dir(|home| {
            seed_vault_run(home, "run-legacy", &[]);
            let run_dir = home
                .join(".basevault").join("jobs")
                .join("full-pipeline").join("run-legacy");
            forget_materialize_cache_for_tests(&run_dir);
            // No llm-calls.jsonl in this run dir — only the legacy
            // rollup file. The reader must fall through to it.
            let payload = serde_json::json!({
                "schema": "llm-stats/v1",
                "totals": {"calls": 7},
                "calls": [],
            });
            std::fs::write(run_dir.join("llm-stats.json"), payload.to_string()).unwrap();
            let v = read_run_llm_stats("run-legacy".into());
            assert_eq!(v["totals"]["calls"], 7,
                "legacy llm-stats.json must be read when jsonl is absent");
        });
    }

    #[test]
    fn read_run_file_reads_a_real_file() {
        with_home_dir(|home| {
            seed_vault_run(home, "run-ok", &[]);
            // 0-inputs/<file> reads from stages/00-ingestion/documents/.
            let docs = home
                .join(".basevault").join("jobs")
                .join("full-pipeline").join("run-ok")
                .join("stages").join(stage_layout::INGESTION).join("documents");
            std::fs::create_dir_all(&docs).unwrap();
            std::fs::write(docs.join("note.md"), "hello").unwrap();
            let body = read_run_file("run-ok".into(), "0-inputs/note.md".into())
                .expect("read should succeed");
            assert_eq!(body, "hello");
        });
    }

    #[test]
    fn read_run_file_rejects_absolute_paths() {
        with_home_dir(|home| {
            seed_vault_run(home, "run-abs", &[("0-inputs/note.md", "hello")]);
            let absolute = home.join("escape-target.md").to_string_lossy().into_owned();
            let err = read_run_file("run-abs".into(), absolute).expect_err("should reject");
            assert!(err.contains("relative"), "got: {err}");
        });
    }

    #[test]
    fn read_run_file_rejects_dotdot_components() {
        with_home_dir(|home| {
            seed_vault_run(home, "run-up", &[("0-inputs/note.md", "hello")]);
            let err = read_run_file(
                "run-up".into(),
                "../../escape-target.md".into(),
            )
            .expect_err("should reject");
            assert!(err.contains("ParentDir") || err.contains(".."), "got: {err}");
        });
    }

    #[test]
    fn read_run_file_rejects_symlink_escape_via_canonicalize() {
        // Symlink inside the docs/ dir pointing at $HOME/escape-target.md
        // — `0-inputs/escape.md` looks innocent, but canonicalize()
        // resolves it outside docs/. The starts_with(canon_root) check
        // is what catches this.
        with_home_dir(|home| {
            seed_vault_run(home, "run-sym", &[]);
            let docs = home
                .join(".basevault").join("jobs")
                .join("full-pipeline").join("run-sym")
                .join("stages").join(stage_layout::INGESTION).join("documents");
            std::fs::create_dir_all(&docs).unwrap();
            let target = home.join("escape-target.md");
            let link = docs.join("escape.md");
            #[cfg(unix)]
            std::os::unix::fs::symlink(&target, &link).unwrap();
            #[cfg(not(unix))]
            return; // skip on non-Unix platforms
            let err = read_run_file("run-sym".into(), "0-inputs/escape.md".into())
                .expect_err("symlink escape should be rejected");
            assert!(err.contains("escapes its root"), "got: {err}");
        });
    }

    #[test]
    fn read_run_file_returns_err_when_run_dir_missing() {
        with_home_dir(|_home| {
            let err = read_run_file("nonexistent-run".into(), "any.md".into())
                .expect_err("should error when no vault dir");
            assert!(err.contains("not found"), "got: {err}");
        });
    }

    #[test]
    fn read_run_file_returns_friendly_error_when_target_file_missing() {
        // The fact-source link click-through used to surface the raw
        // `canonicalize "/Users/.../documents/README.md": No such file
        // or directory (os error 2)` shape — leaks the absolute path
        // and reads as a crash. The friendly form is what the React
        // pane renders verbatim after `Couldn't read file: {error}`.
        with_home_dir(|home| {
            seed_vault_run(home, "run-miss", &[]);
            let docs = home
                .join(".basevault").join("jobs")
                .join("full-pipeline").join("run-miss")
                .join("stages").join(stage_layout::INGESTION).join("documents");
            std::fs::create_dir_all(&docs).unwrap();
            // documents/ exists (so the root canonicalize succeeds)
            // but README.md is NOT staged. Pre-fix this returned
            // `canonicalize <abs path>: No such file or directory`.
            let err = read_run_file("run-miss".into(), "0-inputs/README.md".into())
                .expect_err("missing target should error");
            assert!(
                err.starts_with("file not available: "),
                "expected friendly form, got: {err}",
            );
            assert!(err.contains("README.md"), "should name the file: {err}");
            // No raw canonicalize / debug-formatted path leak.
            assert!(!err.contains("canonicalize"), "should not leak canonicalize: {err}");
            assert!(!err.contains("os error"), "should not leak os error: {err}");
        });
    }

    #[test]
    fn read_run_file_only_serves_0_inputs() {
        // read_run_file is now a thin pass-through for 0-inputs/* —
        // every other view is rendered in React from structured data
        // returned by the per-stage commands (read_run_facts_for_topic
        // etc.). Non-0-inputs paths return an explanatory error.
        with_home_dir(|home| {
            seed_vault_run(home, "run-r", &[]);
            let err = read_run_file("run-r".into(), "1-facts/work.md".into())
                .expect_err("non-0-inputs paths should be rejected");
            assert!(err.contains("0-inputs/*"), "got: {err}");
        });
    }

    #[test]
    fn read_run_facts_for_topic_returns_dicts_from_jsonl() {
        with_home_dir(|home| {
            seed_vault_run(home, "run-facts", &[]);
            let facts_dir = home
                .join(".basevault").join("jobs")
                .join("full-pipeline").join("run-facts")
                .join("stages").join(stage_layout::EXTRACTION).join("facts");
            std::fs::create_dir_all(&facts_dir).unwrap();
            let line1 = serde_json::json!({
                "type": "fact",
                "summary": "Alice signed",
                "topics": ["work"],
                "confidence": 0.9,
            });
            let line2 = serde_json::json!({
                "type": "event",
                "summary": "Alice met Bob",
                "topics": ["work"],
                "confidence": 0.8,
            });
            std::fs::write(
                facts_dir.join("work.jsonl"),
                format!("{}\n{}\n", line1, line2),
            ).unwrap();
            let out = read_run_facts_for_topic("run-facts".into(), "work".into());
            assert_eq!(out.len(), 2);
            assert_eq!(out[0]["summary"], "Alice signed");
            assert_eq!(out[1]["type"], "event");
        });
    }

    /// The facts reader yields the rows the engine numbers: the shared
    /// item-numbers fixture lists them (python/engine/item_numbers.py
    /// and the page's ordering are held to the same file).
    #[test]
    fn facts_reader_yields_the_shared_fixture_rows() {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../python/engine/tests/fixtures/item_numbers");
        let expected: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(fixture.join("expected.json")).unwrap(),
        ).unwrap();
        let rows = expected["fact_rows"].as_object().unwrap();
        assert!(!rows.is_empty());
        for (topic, want) in rows {
            let got: Vec<serde_json::Value> = facts_for_topic_at(&fixture.join("stages"), topic)
                .iter()
                .map(|f| f.get("id").cloned().unwrap_or(serde_json::Value::Null))
                .collect();
            assert_eq!(&serde_json::Value::Array(got), want, "topic {topic}");
        }
    }

    #[test]
    fn read_run_facts_for_topic_empty_when_topic_missing() {
        with_home_dir(|home| {
            seed_vault_run(home, "run-empty", &[]);
            let out = read_run_facts_for_topic("run-empty".into(), "health".into());
            assert!(out.is_empty());
        });
    }

    #[test]
    fn read_run_llm_stats_returns_null_when_missing() {
        with_home_dir(|home| {
            seed_vault_run(home, "run-stats-missing", &[]);
            let v = read_run_llm_stats("run-stats-missing".into());
            assert!(v.is_null(), "no llm-stats.json on disk should yield null");
        });
    }

    #[test]
    fn read_run_llm_stats_returns_null_for_unknown_run() {
        with_home_dir(|home| {
            // No vault seed → run_log_dir() returns None.
            let _ = home;
            let v = read_run_llm_stats("never-existed".into());
            assert!(v.is_null());
        });
    }

    #[test]
    fn read_run_llm_stats_returns_payload_when_present() {
        with_home_dir(|home| {
            seed_vault_run(home, "run-stats-ok", &[]);
            // Drop a synthetic llm-stats.json in the run dir (the
            // materializer writes there; we mimic that on-disk shape).
            let run_dir = home
                .join(".basevault").join("jobs")
                .join("full-pipeline").join("run-stats-ok");
            std::fs::create_dir_all(&run_dir).unwrap();
            let payload = serde_json::json!({
                "schema": "llm-stats/v1",
                "run_id": "run-stats-ok",
                "totals": {
                    "calls": 3,
                    "outcomes": {
                        "success": 1, "success_empty": 2, "blanked": 0,
                        "parse_error": 0, "timeout": 0, "other_failure": 0,
                    },
                },
                "per_stage": {
                    "patterns": {
                        "calls_total": 3,
                        "calls_cached": 0,
                        "outcomes": {
                            "success": 1, "success_empty": 2, "blanked": 0,
                            "parse_error": 0, "timeout": 0, "other_failure": 0,
                        },
                    },
                },
                "calls": [
                    // Two calls: 0001 has a cache file present, 0002 doesn't.
                    // The cached_now stamp on the read should be true / false
                    // respectively — the live filesystem check, not the
                    // historical `cached` field.
                    {"call_id": "0001", "stage": "patterns", "outcome": "success",
                     "template_hash": "abc123abcdef",
                     "cache_key": "key-aaa", "cached": true},
                    {"call_id": "0002", "stage": "patterns", "outcome": "success",
                     "template_hash": "abc123abcdef",
                     "cache_key": "key-bbb", "cached": false},
                ],
            });
            std::fs::write(run_dir.join("llm-stats.json"), payload.to_string()).unwrap();
            // Seed the cache layer: only key-aaa has a file on disk.
            let cache_bucket = cache_root().join("patterns");
            std::fs::create_dir_all(&cache_bucket).unwrap();
            std::fs::write(cache_bucket.join("key-aaa.json"), "cached body").unwrap();

            let v = read_run_llm_stats("run-stats-ok".into());
            assert!(!v.is_null(), "llm-stats.json present should yield non-null");
            assert_eq!(v["schema"], "llm-stats/v1");
            assert_eq!(v["totals"]["calls"], 3);
            assert_eq!(v["per_stage"]["patterns"]["outcomes"]["success_empty"], 2);
            assert_eq!(v["calls"][0]["template_hash"], "abc123abcdef");
            assert_eq!(v["calls"][0]["outcome"], "success");
            // cached_now: live filesystem check stamps each call.
            assert_eq!(v["calls"][0]["cached_now"], true,
                "0001's cache file is on disk → cached_now must be true");
            assert_eq!(v["calls"][1]["cached_now"], false,
                "0002's cache file is missing → cached_now must be false");
        });
    }

    #[test]
    fn read_run_llm_stats_resolves_a_chat_convo_dir_and_surfaces_tool_diag() {
        // #1185: a chat job (a conversation dir under chats/, no config.json)
        // renders its LLM calls through the SAME reader pipeline runs use.
        // The engine host writes the identical llm-calls/v1 stream there, so
        // calls_log_dir must fall back to chats_root(). The per-hop tool
        // diagnostics ride on `request_extras.chat_diag` and must survive
        // materialization to the call record verbatim.
        with_home_dir(|home| {
            clear_derive_cache_for_tests();
            let convo = home
                .join(".basevault").join("chats")
                .join("2026-07-20T00-00-00Z-abcd");
            std::fs::create_dir_all(&convo).unwrap();
            // Current: the app marks every conversation it creates or saves.
            std::fs::write(convo.join(".single-vault"), "").unwrap();
            let events = [
                serde_json::json!({
                    "event": "begin", "call_id": "0001", "stage": "chat",
                    "model": "glm-5-2", "started_at_iso": "2026-07-20T00:00:01.000Z",
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0001", "success": true,
                    "duration_ms": 900, "prompt_tokens": 40, "completion_tokens": 20,
                }),
                serde_json::json!({
                    "event": "begin", "call_id": "0002", "stage": "web_search",
                    "model": "", "started_at_iso": "2026-07-20T00:00:02.000Z",
                    "request_extras": {"chat_diag": {"tool": "web_search",
                        "web_results": 0, "web_error": "missing_key"}},
                }),
                serde_json::json!({
                    "event": "end", "call_id": "0002", "success": false,
                    "duration_ms": 5, "error": {"class": "missing_key",
                        "message": "web search failed soft: missing_key"},
                }),
            ];
            let body = events
                .iter()
                .map(|e| serde_json::to_string(e).unwrap())
                .collect::<Vec<_>>()
                .join("\n") + "\n";
            std::fs::write(convo.join("llm-calls.jsonl"), body).unwrap();

            let v = read_run_llm_stats("2026-07-20T00-00-00Z-abcd".into());
            assert!(!v.is_null(), "chat convo dir with a calls log must resolve");
            let calls = v["calls"].as_array().expect("calls array");
            assert_eq!(calls.len(), 2, "both the LLM call and the tool row surface");
            // The web_search tool row carries its degraded-tool reason so a
            // missing-key fail-soft is legible, distinct from a real empty.
            let web = calls.iter()
                .find(|c| c["stage"] == "web_search")
                .expect("web_search row present");
            assert_eq!(web["success"], false);
            assert_eq!(web["request_extras"]["chat_diag"]["web_error"], "missing_key");
        });
    }

    #[test]
    fn a_conversation_from_before_the_single_vault_has_no_calls_to_read() {
        // Hidden everywhere else (never listed, never opened), so its
        // calls log is not read either, even when one is on disk.
        with_home_dir(|home| {
            clear_derive_cache_for_tests();
            let convo = home.join(".basevault").join("chats").join("2026-06-02T12-00-00Z-chat");
            std::fs::create_dir_all(&convo).unwrap();
            std::fs::write(
                convo.join("transcript.json"),
                r#"{"turns":[{"id":1,"q":"Who?","a":"Him.","runId":"2026-06-01T10-00-00Z-ab12"}]}"#,
            )
            .unwrap();
            std::fs::write(
                convo.join("llm-calls.jsonl"),
                "{\"event\":\"begin\",\"call_id\":\"0001\",\"stage\":\"chat\"}\n",
            )
            .unwrap();
            assert!(read_run_llm_stats("2026-06-02T12-00-00Z-chat".into()).is_null());
        });
    }

    #[test]
    fn read_run_llm_stats_rejects_traversal_outside_chats_root() {
        // A client-supplied run id must not escape chats_root(). Cover every
        // branch of the guard: forward slash, backslash, a bare `..` segment,
        // and empty — none may resolve to a calls log.
        with_home_dir(|_home| {
            clear_derive_cache_for_tests();
            for bad in ["../../etc/passwd", "..", "a\\..\\b", "sub/dir", ""] {
                let v = read_run_llm_stats(bad.into());
                assert!(v.is_null(), "traversal id {bad:?} must not resolve");
            }
        });
    }

    #[test]
    fn read_run_entity_returns_canonical_record_verbatim() {
        // Post-Stage-2 single-line canonical: returned as-is so the
        // panel renders description / role / aliases / evidence_fact_refs
        // unchanged.
        with_home_dir(|home| {
            seed_vault_run(home, "run-ent-canon", &[]);
            let ents = home
                .join(".basevault").join("jobs")
                .join("full-pipeline").join("run-ent-canon")
                .join("stages").join(stage_layout::ENTITIES).join("entities");
            std::fs::create_dir_all(&ents).unwrap();
            let canonical = serde_json::json!({
                "canonical_id": "alice",
                "canonical_name": "Alice",
                "entity_type": "person",
                "role": "subject",
                "description": "Author of the journal.",
                "aliases": ["A.", "Al"],
                "mention_count": 12,
                "evidence_fact_refs": [["work", 0], ["work", 3]],
            });
            std::fs::write(
                ents.join("alice.jsonl"),
                canonical.to_string() + "\n",
            ).unwrap();
            let v = read_run_entity("run-ent-canon".into(), "alice".into());
            assert_eq!(v["canonical_id"], "alice");
            assert_eq!(v["canonical_name"], "Alice");
            assert_eq!(v["mention_count"], 12);
            assert_eq!(v["aliases"][0], "A.");
            assert_eq!(v["evidence_fact_refs"].as_array().unwrap().len(), 2);
            assert!(v.get("_state").is_none(),
                "canonical record must not carry the consolidating discriminator");
        });
    }

    #[test]
    fn read_run_entity_synthesizes_consolidating_view_for_mention_stream() {
        // Mid-Stage-1 multi-line mention stream — the bug from #146.
        // Pre-fix, returning only the LAST line gave the panel a single
        // mention dict missing canonical_name / mention_count / refs,
        // and the heading rendered "0 mentions" while the run tree's
        // count badge already showed N. Pin the contract: the synthesized
        // shape carries mention_count = line count (matching the tree)
        // and mentions[] = the live stream.
        with_home_dir(|home| {
            seed_vault_run(home, "run-ent-stream", &[]);
            let ents = home
                .join(".basevault").join("jobs")
                .join("full-pipeline").join("run-ent-stream")
                .join("stages").join(stage_layout::ENTITIES).join("entities");
            std::fs::create_dir_all(&ents).unwrap();
            let mention1 = serde_json::json!({
                "name": "Author",
                "entity_type": "person",
                "role": "subject",
                "topic": "work",
                "topics": ["work"],
                "fact_summary": "Author drafted chapter 3.",
            });
            let mention2 = serde_json::json!({
                "name": "Author",
                "entity_type": "person",
                "role": "subject",
                "topic": "health",
                "topics": ["health"],
                "fact_summary": "Author skipped breakfast.",
            });
            let mention3 = serde_json::json!({
                "name": "Author",
                "entity_type": "person",
                "role": "subject",
                "topic": "work",
                "topics": ["work"],
                "fact_summary": "Author met with editor.",
            });
            std::fs::write(
                ents.join("author.jsonl"),
                format!("{}\n{}\n{}\n", mention1, mention2, mention3),
            ).unwrap();

            let v = read_run_entity("run-ent-stream".into(), "author".into());
            assert_eq!(v["_state"], "consolidating",
                "mention stream must surface the consolidating discriminator");
            assert_eq!(v["canonical_name"], "Author");
            assert_eq!(v["entity_type"], "person");
            assert_eq!(v["mention_count"], 3,
                "mention_count must match the on-disk line count");
            assert_eq!(v["mentions"].as_array().unwrap().len(), 3);
            assert_eq!(v["mentions"][0]["fact_summary"], "Author drafted chapter 3.");
            // Topics deduplicated across mentions, order preserved.
            let topics: Vec<&str> = v["topics"].as_array().unwrap()
                .iter().filter_map(|x| x.as_str()).collect();
            assert_eq!(topics, vec!["work", "health"]);
            // Empty arrays for canonical-only fields → panel's section
            // gates skip rendering canonical-only sections instead of
            // crashing on undefined.
            assert!(v["evidence_fact_refs"].as_array().unwrap().is_empty());
            assert!(v["aliases"].as_array().unwrap().is_empty());
        });
    }

    #[test]
    fn read_run_entity_handles_single_line_mention_stream() {
        // Edge case: an entity tagged in exactly one fact during Stage 1.
        // The first line still lacks `canonical_name` so we synthesize
        // a consolidating view with mention_count = 1 (matches the tree
        // node's "(1)" badge for the same file).
        with_home_dir(|home| {
            seed_vault_run(home, "run-ent-one", &[]);
            let ents = home
                .join(".basevault").join("jobs")
                .join("full-pipeline").join("run-ent-one")
                .join("stages").join(stage_layout::ENTITIES).join("entities");
            std::fs::create_dir_all(&ents).unwrap();
            let mention = serde_json::json!({
                "name": "Hand",
                "entity_type": "concept",
                "topic": "work",
            });
            std::fs::write(
                ents.join("hand.jsonl"),
                mention.to_string() + "\n",
            ).unwrap();
            let v = read_run_entity("run-ent-one".into(), "hand".into());
            assert_eq!(v["_state"], "consolidating");
            assert_eq!(v["mention_count"], 1);
            assert_eq!(v["canonical_name"], "Hand");
        });
    }

    #[test]
    fn read_run_entity_returns_null_for_missing_or_empty() {
        with_home_dir(|home| {
            seed_vault_run(home, "run-ent-miss", &[]);
            // No file on disk → null.
            let v = read_run_entity("run-ent-miss".into(), "ghost".into());
            assert!(v.is_null());
            // File exists but has no non-empty parseable lines → null
            // (no first record to derive shape from).
            let ents = home
                .join(".basevault").join("jobs")
                .join("full-pipeline").join("run-ent-miss")
                .join("stages").join(stage_layout::ENTITIES).join("entities");
            std::fs::create_dir_all(&ents).unwrap();
            std::fs::write(ents.join("empty.jsonl"), "\n  \n").unwrap();
            let v = read_run_entity("run-ent-miss".into(), "empty".into());
            assert!(v.is_null());
        });
    }

    #[test]
    fn tree_entity_count_matches_read_run_entity_mention_count() {
        // Visible-vs-readable invariant from #146: the count badge in
        // the run tree (Entities → "Author (1174)") and the panel's
        // mention_count surface MUST agree for the same on-disk file,
        // regardless of phase. Both numbers derive from the same source
        // post-fix; this test pins that contract for both shapes.
        with_home_dir(|home| {
            let stages = seed_stages(home, "run-pin");
            let ents = stages.join(stage_layout::ENTITIES).join("entities");
            std::fs::create_dir_all(&ents).unwrap();
            // Mention-stream file: 4 lines.
            let m = serde_json::json!({"name": "Author", "entity_type": "person"})
                .to_string();
            std::fs::write(
                ents.join("author.jsonl"),
                format!("{}\n{}\n{}\n{}\n", m, m, m, m),
            ).unwrap();
            // Canonical file: 7 evidence refs.
            std::fs::write(
                ents.join("alice.jsonl"),
                serde_json::json!({
                    "canonical_id": "alice",
                    "canonical_name": "Alice",
                    "mention_count": 7,
                    "evidence_fact_refs": [
                        ["work", 0], ["work", 1], ["work", 2],
                        ["work", 3], ["health", 0], ["health", 1],
                        ["health", 2],
                    ],
                }).to_string() + "\n",
            ).unwrap();

            let tree = list_run_tree("run-pin".into());
            let entities_node = tree.iter().find(|n| n.name.starts_with("Entities"))
                .expect("Entities node");
            let leaf_names: std::collections::HashSet<&str> =
                entity_leaves(entities_node).iter()
                    .map(|n| n.name.as_str())
                    .collect();
            // Tree side (leaves now nest under per-type group dirs).
            assert!(leaf_names.contains("Author (4)"),
                "got tree leaves: {:?}", leaf_names);
            assert!(leaf_names.contains("Alice (7)"),
                "got tree leaves: {:?}", leaf_names);

            // Panel side. Both must agree on the count visible in the
            // tree badge — that's the whole point of the fix.
            let author = read_run_entity("run-pin".into(), "author".into());
            assert_eq!(author["mention_count"], 4,
                "mention-stream panel count must match tree's '(4)' badge");
            let alice = read_run_entity("run-pin".into(), "alice".into());
            assert_eq!(alice["mention_count"], 7,
                "canonical panel mention_count must match tree's '(7)' badge");
        });
    }

    #[test]
    fn read_run_entities_returns_payload_or_null() {
        with_home_dir(|home| {
            seed_vault_run(home, "run-ent", &[]);
            // Missing → null.
            let v = read_run_entities("run-ent".into());
            assert!(v.is_null());
            // Present → payload returned verbatim.
            let stages = home
                .join(".basevault").join("jobs")
                .join("full-pipeline").join("run-ent")
                .join("stages").join(stage_layout::ENTITIES);
            std::fs::create_dir_all(&stages).unwrap();
            let payload = serde_json::json!({
                "subject": {"canonical_id": "alice", "display": "Alice"},
                "entities": [{"canonical_id": "alice", "canonical_name": "Alice"}],
                "relations": [],
            });
            std::fs::write(stages.join("phase_3_marker.json"), payload.to_string()).unwrap();
            let v = read_run_entities("run-ent".into());
            assert_eq!(v["subject"]["canonical_id"], "alice");
            assert_eq!(v["entities"][0]["canonical_name"], "Alice");
        });
    }

    #[test]
    fn list_run_tree_synthesizes_from_stages_with_counts() {
        with_home_dir(|home| {
            let stages = seed_stages(home, "run-tree");
            // 0-inputs/note.md
            let docs = stages.join(stage_layout::INGESTION).join("documents");
            std::fs::create_dir_all(&docs).unwrap();
            std::fs::write(docs.join("note.md"), "n").unwrap();
            // 1-facts/work.jsonl with 3 facts
            let facts = stages.join(stage_layout::EXTRACTION).join("facts");
            std::fs::create_dir_all(&facts).unwrap();
            std::fs::write(facts.join("work.jsonl"),
                "{\"summary\":\"a\"}\n{\"summary\":\"b\"}\n{\"summary\":\"c\"}\n").unwrap();
            std::fs::write(facts.join("health.jsonl"),
                "{\"summary\":\"x\"}\n").unwrap();
            // 2-entities/alice.jsonl with 5 evidence_fact_refs (canonical
            // post-Stage-2 shape — single line).
            let ents = stages.join(stage_layout::ENTITIES).join("entities");
            std::fs::create_dir_all(&ents).unwrap();
            std::fs::write(
                ents.join("alice.jsonl"),
                serde_json::json!({
                    "canonical_name": "Alice",
                    "entity_type": "person",
                    "evidence_fact_refs": [["work", 0], ["work", 1], ["work", 2],
                                            ["health", 0], ["health", 1]],
                }).to_string() + "\n",
            ).unwrap();
            // 4-insights with payload of 2 cross + 1 critical
            let ins = stages.join(stage_layout::INSIGHTS);
            std::fs::create_dir_all(&ins).unwrap();
            std::fs::write(
                ins.join("phase_1_marker.json"),
                serde_json::json!({
                    "cross_domain": [{}, {}],
                    "critical": [{}],
                }).to_string(),
            ).unwrap();

            let tree = list_run_tree("run-tree".into());
            let names: Vec<&str> = tree.iter().map(|n| n.name.as_str()).collect();
            // Top-level: counts wired in, .md / prefix dropped, no index.md.
            assert_eq!(
                names,
                vec!["Inputs (1)", "Facts (4)", "Entities (1)", "Insights (3)"],
            );
            // Inputs: file display drops extension + title-cases.
            assert_eq!(tree[0].children[0].name, "Note");
            assert_eq!(tree[0].children[0].rel_path, "0-inputs/note.md");
            // Facts: children sorted by count desc (work=3 then health=1).
            assert_eq!(tree[1].children[0].name, "Work (3)");
            assert_eq!(tree[1].children[0].rel_path, "1-facts/work.md");
            assert_eq!(tree[1].children[1].name, "Health (1)");
            // Entities: one per-`entity_type` group dir, then the
            // canonical leaf under it (canonical_name from JSON,
            // citations as count, leaf rel_path unchanged).
            assert_eq!(tree[2].children[0].name, "Person (1)");
            assert!(tree[2].children[0].is_dir);
            assert_eq!(tree[2].children[0].rel_path, "2-entities/__type__/person");
            assert_eq!(tree[2].children[0].children[0].name, "Alice (5)");
            assert_eq!(tree[2].children[0].children[0].rel_path, "2-entities/alice.md");
        });
    }

    #[test]
    fn list_run_tree_skips_input_dotfiles() {
        with_home_dir(|home| {
            let stages = seed_stages(home, "run-dot");
            let docs = stages.join(stage_layout::INGESTION).join("documents");
            std::fs::create_dir_all(&docs).unwrap();
            std::fs::write(docs.join("note.md"), "n").unwrap();
            std::fs::write(docs.join(".DS_Store"), "").unwrap();
            let tree = list_run_tree("run-dot".into());
            // 0-inputs/ should surface only note.md, not .DS_Store.
            let inputs = tree.iter().find(|n| n.name == "Inputs (1)").unwrap();
            assert_eq!(inputs.children.len(), 1);
            assert_eq!(inputs.children[0].name, "Note");
        });
    }

    #[test]
    fn list_run_tree_attaches_size_bytes_only_to_input_leaves() {
        with_home_dir(|home| {
            let stages = seed_stages(home, "run-sizes");
            // 0-inputs/big.md — non-trivial size to assert against.
            let docs = stages.join(stage_layout::INGESTION).join("documents");
            std::fs::create_dir_all(&docs).unwrap();
            std::fs::write(docs.join("big.md"), vec![b'x'; 4096]).unwrap();
            // 1-facts/work.jsonl — should NOT carry size_bytes (its
            // count badge is the relevant signal, not byte size).
            let facts = stages.join(stage_layout::EXTRACTION).join("facts");
            std::fs::create_dir_all(&facts).unwrap();
            std::fs::write(facts.join("work.jsonl"), "{\"summary\":\"a\"}\n").unwrap();
            let tree = list_run_tree("run-sizes".into());
            let inputs = tree.iter().find(|n| n.name.starts_with("Inputs")).unwrap();
            assert_eq!(inputs.size_bytes, None, "parent dir carries no size");
            assert_eq!(inputs.children[0].size_bytes, Some(4096));
            let facts_node = tree.iter().find(|n| n.name.starts_with("Facts")).unwrap();
            assert_eq!(facts_node.size_bytes, None);
            assert_eq!(facts_node.children[0].size_bytes, None);
        });
    }

    #[test]
    fn list_run_tree_entities_mention_stream_counts_lines() {
        // Stage 1 Phase 2 streams per-fact mentions into
        // 04-entities/entities/<slug>.jsonl. Tree discriminates by the
        // `canonical_name` field (only canonical post-Stage-2 records
        // have it). A single-line mention file would otherwise be
        // misread as a canonical with empty evidence_fact_refs and
        // shown as (0). Pin both shapes.
        with_home_dir(|home| {
            let stages = seed_stages(home, "run-stream");
            let ents = stages.join(stage_layout::ENTITIES).join("entities");
            std::fs::create_dir_all(&ents).unwrap();
            // Multi-line mention stream: 3 mentions of "London".
            let mention = serde_json::json!({
                "name": "London",
                "entity_type": "place",
                "fact_summary": "Trip to London.",
            }).to_string();
            std::fs::write(
                ents.join("london.jsonl"),
                format!("{}\n{}\n{}\n", mention, mention, mention),
            ).unwrap();
            // Single-line mention stream (entity tagged once during
            // Stage 1) — pre-fix this rendered as (0).
            std::fs::write(
                ents.join("hand.jsonl"),
                serde_json::json!({"name": "Hand", "entity_type": "concept"})
                    .to_string() + "\n",
            ).unwrap();
            // Canonical post-Stage-2 record with 5 evidence refs.
            std::fs::write(
                ents.join("alice.jsonl"),
                serde_json::json!({
                    "canonical_name": "Alice",
                    "evidence_fact_refs": [["t", 0], ["t", 1], ["t", 2],
                                            ["t", 3], ["t", 4]],
                }).to_string() + "\n",
            ).unwrap();

            let tree = list_run_tree("run-stream".into());
            let entities = tree.iter().find(|n| n.name.starts_with("Entities"))
                .expect("Entities node");
            let names: std::collections::HashSet<&str> =
                entity_leaves(entities).iter()
                    .map(|n| n.name.as_str())
                    .collect();
            assert!(names.contains("Alice (5)"), "got {:?}", names);
            assert!(names.contains("London (3)"), "got {:?}", names);
            assert!(names.contains("Hand (1)"), "got {:?}", names);
        });
    }

    #[test]
    fn list_run_tree_entities_grouped_by_type() {
        // #603: entities nest under a per-`entity_type` group dir, the
        // same shape facts get under per-topic dirs — group dir →
        // "<Type> (n)" → leaves. Pins: bucket from `entity_type` on
        // either on-disk shape; missing/blank → "other"; per-type count
        // = #entities of that type; groups and leaves both sort
        // count-desc-then-name; leaf rel_path stays `2-entities/<id>.md`
        // so the React entity router is untouched; group dir rel_path is
        // the synthetic non-navigable key.
        with_home_dir(|home| {
            let stages = seed_stages(home, "run-by-type");
            let ents = stages.join(stage_layout::ENTITIES).join("entities");
            std::fs::create_dir_all(&ents).unwrap();
            // person ×2: Alice (canonical, 3 refs) + Bob (mention
            // stream, 5 lines).
            std::fs::write(
                ents.join("alice.jsonl"),
                serde_json::json!({
                    "canonical_name": "Alice",
                    "entity_type": "person",
                    "evidence_fact_refs": [["t", 0], ["t", 1], ["t", 2]],
                }).to_string() + "\n",
            ).unwrap();
            let bob = serde_json::json!({"name": "Bob", "entity_type": "person"})
                .to_string();
            std::fs::write(
                ents.join("bob.jsonl"),
                format!("{}\n{}\n{}\n{}\n{}\n", bob, bob, bob, bob, bob),
            ).unwrap();
            // place ×1: London (mention stream, 2 lines).
            let london = serde_json::json!({"name": "London", "entity_type": "place"})
                .to_string();
            std::fs::write(
                ents.join("london.jsonl"),
                format!("{}\n{}\n", london, london),
            ).unwrap();
            // concept ×1: Freedom (canonical, 1 ref).
            std::fs::write(
                ents.join("freedom.jsonl"),
                serde_json::json!({
                    "canonical_name": "Freedom",
                    "entity_type": "concept",
                    "evidence_fact_refs": [["t", 0]],
                }).to_string() + "\n",
            ).unwrap();
            // No entity_type → defaults to the "other" bucket
            // (canonical, 4 refs).
            std::fs::write(
                ents.join("ghost.jsonl"),
                serde_json::json!({
                    "canonical_name": "Ghost",
                    "evidence_fact_refs": [["t", 0], ["t", 1], ["t", 2], ["t", 3]],
                }).to_string() + "\n",
            ).unwrap();

            let tree = list_run_tree("run-by-type".into());
            let entities = tree.iter().find(|n| n.name.starts_with("Entities"))
                .expect("Entities node");
            // Parent: total entity count, unchanged dir rel_path.
            assert_eq!(entities.name, "Entities (5)");
            assert!(entities.is_dir);
            assert_eq!(entities.rel_path, "2-entities");
            // Group dirs sort count-desc then name: person=2 first,
            // then the count-1 trio alphabetical by full label.
            let group_names: Vec<&str> =
                entities.children.iter().map(|n| n.name.as_str()).collect();
            assert_eq!(
                group_names,
                vec!["Person (2)", "Concept (1)", "Other (1)", "Place (1)"],
            );
            let person = &entities.children[0];
            assert!(person.is_dir, "type group is a non-navigable dir");
            assert_eq!(person.rel_path, "2-entities/__type__/person");
            // Leaves within the type sort count-desc then name: Bob(5)
            // before Alice(3); leaf rel_path keeps the bare-id form.
            let person_leaves: Vec<(&str, &str)> = person.children.iter()
                .map(|n| (n.name.as_str(), n.rel_path.as_str()))
                .collect();
            assert_eq!(
                person_leaves,
                vec![
                    ("Bob (5)", "2-entities/bob.md"),
                    ("Alice (3)", "2-entities/alice.md"),
                ],
            );
            // Untyped entity landed in the "other" bucket, leaf intact.
            let other = entities.children.iter()
                .find(|n| n.name == "Other (1)").expect("Other group");
            assert_eq!(other.rel_path, "2-entities/__type__/other");
            assert_eq!(other.children[0].name, "Ghost (4)");
            assert_eq!(other.children[0].rel_path, "2-entities/ghost.md");
        });
    }

    #[test]
    fn list_run_tree_empty_run_returns_empty_tree() {
        with_home_dir(|home| {
            seed_stages(home, "run-empty");
            // Empty stages/ → empty tree (no virtual entries to surface).
            // index.md was deleted in this commit.
            let tree = list_run_tree("run-empty".into());
            assert!(tree.is_empty(), "expected empty tree, got {} nodes", tree.len());
        });
    }

    #[test]
    fn list_source_tree_merges_stages_new_as_paired_new_roots() {
        with_home_dir(|home| {
            // Last successful: 2 facts. In-progress overlay: 3 facts +
            // a patterns stage the old run never produced.
            seed_source_facts(home, "file-notes.md", "stages", 2);
            seed_source_facts(home, "file-notes.md", "stages-new", 3);
            let pats = home.join(".basevault").join("vault")
                .join("file-notes.md").join("stages-new")
                .join(stage_layout::PATTERNS).join("patterns");
            std::fs::create_dir_all(&pats).unwrap();
            std::fs::write(pats.join("work.json"),
                serde_json::json!([{}]).to_string()).unwrap();

            let tree = list_source_tree("file:file-notes.md".into());
            let got: Vec<(String, bool)> = tree.iter()
                .map(|n| (n.name.clone(), n.is_new)).collect();
            // Paired: base root, then its (new) twin; overlay-only roots
            // keep stage order. Resolved-view contract: the "(new)"
            // label is folded into `name` HERE (the frontend renders it
            // verbatim); an overlay-only root with no base twin has no
            // delta to contrast against, so it renders black
            // (black-on-first-run; merge_overlay_tree unmarks it).
            assert_eq!(got, vec![
                ("Facts (2)".to_string(), false),
                ("Facts (new) (3)".to_string(), true),
                ("Patterns (1)".to_string(), false),
            ]);
            // Newness is stamped on descendants too, and the resolved
            // addressing rides every node: base reads via the source
            // token, overlay via `new:`-prefixed, keys newness-qualified
            // — minted here, never synthesized by the frontend.
            assert!(tree[1].children.iter().all(|c| c.is_new));
            assert_eq!(tree[0].source, "file:file-notes.md");
            assert_eq!(tree[0].state_key, "1-facts");
            assert_eq!(tree[1].source, "new:file:file-notes.md");
            assert_eq!(tree[1].state_key, "new:1-facts");
            assert!(tree[1].children.iter()
                .all(|c| c.source == "new:file:file-notes.md"
                     && c.state_key.starts_with("new:")));
            // The overlay-only Patterns root has no base twin: it renders
            // black and is ADDRESSED as base (source and key), the address
            // it keeps once promoted. Its click-through still reaches the
            // overlay although a promoted `stages/` exists (without a
            // patterns stage): the per-stage reader resolution covers it.
            assert!(!tree[2].is_new);
            assert_eq!(tree[2].source, "file:file-notes.md");
            assert_eq!(tree[2].state_key, "3-patterns");
            assert_eq!(read_source_patterns_for_topic(tree[2].source.clone(), "work".into()).len(), 1);
            // The paired twin stays distinct: base reads base, (new) reads new.
            assert_eq!(read_source_facts_for_topic(tree[0].source.clone(), "work".into()).len(), 2);
            assert_eq!(read_source_facts_for_topic(tree[1].source.clone(), "work".into()).len(), 3);
        });
    }

    #[test]
    fn overlay_only_root_keeps_its_address_through_promote_and_next_overlay() {
        with_home_dir(|home| {
            let dir = home.join(".basevault").join("vault").join("file-notes.md");
            // First run: only the overlay exists. The user expands the
            // Facts root and opens its topic, at the address the tree minted.
            seed_source_facts(home, "file-notes.md", "stages-new", 3);
            let before = list_source_tree("file:file-notes.md".into());
            let (root, topic) = (&before[0], &before[0].children[0]);
            let selected = (topic.source.clone(), topic.rel_path.clone());
            assert_eq!(read_source_facts_for_topic(selected.0.clone(), "work".into()).len(), 3);

            // Promote: the overlay becomes `stages/`. Same row address and
            // expand key → still selected and still open, same records.
            std::fs::rename(dir.join("stages-new"), dir.join("stages")).unwrap();
            let after = list_source_tree("file:file-notes.md".into());
            assert_eq!(after[0].state_key, root.state_key);
            assert_eq!((after[0].children[0].source.clone(), after[0].children[0].rel_path.clone()), selected);
            assert_eq!(read_source_facts_for_topic(selected.0.clone(), "work".into()).len(), 3);

            // The next ingest opens a new overlay (5 records). The selected
            // row is now the black base root, still at the same address and
            // still reading the promoted records; the in-progress ones get
            // their own "(new)" twin address.
            seed_source_facts(home, "file-notes.md", "stages-new", 5);
            let next = list_source_tree("file:file-notes.md".into());
            assert_eq!(next[0].state_key, root.state_key);
            assert_eq!((next[0].children[0].source.clone(), next[0].children[0].rel_path.clone()), selected);
            assert_eq!(read_source_facts_for_topic(selected.0.clone(), "work".into()).len(), 3);
            assert_eq!(next[1].source, "new:file:file-notes.md");
            assert_eq!(read_source_facts_for_topic(next[1].source.clone(), "work".into()).len(), 5);
        });
    }

    #[test]
    fn reader_and_tree_agree_on_a_marker_only_promoted_stage() {
        with_home_dir(|home| {
            // Promoted `stages/` holds an extraction stage with only a phase
            // marker (no fact buckets → no Facts root); the overlay has facts.
            let dir = home.join(".basevault").join("vault").join("file-notes.md");
            let ex = dir.join("stages").join(stage_layout::EXTRACTION);
            std::fs::create_dir_all(&ex).unwrap();
            std::fs::write(ex.join("phase_1_marker.json"), "{}").unwrap();
            seed_source_facts(home, "file-notes.md", "stages-new", 3);
            let tree = list_source_tree("file:file-notes.md".into());
            assert_eq!(tree.len(), 1);
            assert!(!tree[0].is_new); // unpaired → black, base-addressed
            assert_eq!(tree[0].source, "file:file-notes.md");
            assert_eq!(tree[0].name, "Facts (3)");
            assert_eq!(read_source_facts_for_topic(tree[0].source.clone(), "work".into()).len(), 3);
        });
    }

    #[test]
    fn reader_and_tree_agree_on_an_empty_promoted_documents_dir() {
        with_home_dir(|home| {
            // Promoted `stages/` has an EMPTY documents dir (no Inputs root);
            // the overlay holds the document.
            let dir = home.join(".basevault").join("vault").join("file-notes.md");
            std::fs::create_dir_all(dir.join("stages").join(stage_layout::INGESTION).join("documents")).unwrap();
            let docs = dir.join("stages-new").join(stage_layout::INGESTION).join("documents");
            std::fs::create_dir_all(&docs).unwrap();
            std::fs::write(docs.join("notes.md"), "# Notes\nbody").unwrap();
            let tree = list_source_tree("file:file-notes.md".into());
            assert_eq!(tree.len(), 1);
            assert_eq!(tree[0].rel_path, "0-inputs");
            assert!(!tree[0].is_new);
            let leaf = &tree[0].children[0];
            assert_eq!(leaf.source, "file:file-notes.md");
            let text = read_source_file(leaf.source.clone(), leaf.rel_path.clone()).unwrap();
            assert!(text.contains("body"));
        });
    }

    #[test]
    fn root_presence_agrees_with_the_root_builders() {
        // The readers' cheap presence check and the tree's root builders
        // share one membership rule; pin that they agree on every stage
        // across the edge shapes (missing, empty, wrong extension,
        // dot-files only, marker-only, real content).
        let tmp = tempfile::tempdir().unwrap();
        let stages = tmp.path().join("stages");
        let check = |label: &str| {
            for (stage, root) in STAGE_ROOTS.iter() {
                assert_eq!(stage_has_root(&stages, stage), root(&stages).is_some(),
                           "{label}: {stage}");
            }
        };
        check("missing");
        for (stage, sub) in [(stage_layout::EXTRACTION, "facts"),
                             (stage_layout::ENTITIES, "entities"),
                             (stage_layout::PATTERNS, "patterns")] {
            std::fs::create_dir_all(stages.join(stage).join(sub)).unwrap();
        }
        let docs = stages.join(stage_layout::INGESTION).join("documents");
        std::fs::create_dir_all(&docs).unwrap();
        check("empty dirs");
        std::fs::write(docs.join(".hidden"), "x").unwrap();
        std::fs::write(stages.join(stage_layout::EXTRACTION).join("facts").join("notes.txt"), "x").unwrap();
        std::fs::write(stages.join(stage_layout::PATTERNS).join("patterns").join("work.jsonl"), "x").unwrap();
        std::fs::write(stages.join(stage_layout::EXTRACTION).join("phase_1_marker.json"), "{}").unwrap();
        check("ineligible entries only");
        std::fs::write(docs.join("notes.md"), "x").unwrap();
        std::fs::write(stages.join(stage_layout::EXTRACTION).join("facts").join("work.jsonl"), "").unwrap();
        std::fs::write(stages.join(stage_layout::ENTITIES).join("entities").join("alice.jsonl"), "{}\n").unwrap();
        std::fs::write(stages.join(stage_layout::PATTERNS).join("patterns").join("work.json"), "[]").unwrap();
        for stage in [stage_layout::INSIGHTS, stage_layout::ACTIONS] {
            std::fs::create_dir_all(stages.join(stage)).unwrap();
            std::fs::write(stages.join(stage).join("phase_1_marker.json"), "{}").unwrap();
        }
        check("eligible entries");
        assert!(STAGE_ROOTS.iter().all(|(stage, _)| stage_has_root(&stages, stage)));
    }

    #[test]
    fn list_source_tree_without_overlay_is_unchanged() {
        with_home_dir(|home| {
            seed_source_facts(home, "file-notes.md", "stages", 2);
            let tree = list_source_tree("file:file-notes.md".into());
            assert_eq!(tree.len(), 1);
            assert_eq!(tree[0].name, "Facts (2)");
            assert!(!tree[0].is_new);
        });
    }

    #[test]
    fn source_availability_counts_only_what_the_store_can_search() {
        with_home_dir(|home| {
            let base = home.join(".basevault");
            std::fs::create_dir_all(&base).unwrap();
            std::fs::write(
                base.join("config.json"),
                serde_json::json!({ "sets": { "vault": ["/in/a.md", "/in/b.md"] } }).to_string(),
            )
            .unwrap();
            let fact = |s: &str| {
                format!(
                    "{{\"summary\":\"{s}\",\"evidence\":[{{\"file_path\":\"/in/a.md\",\"file_offset\":0,\"file_length\":4}}]}}\n"
                )
            };
            let facts = |stages: &Path, topic: &str, n: usize| {
                let d = stages.join(stage_layout::EXTRACTION).join("facts");
                std::fs::create_dir_all(&d).unwrap();
                std::fs::write(d.join(format!("{topic}.jsonl")), (0..n).map(|i| fact(&format!("f{i}"))).collect::<String>()).unwrap();
            };
            let mk = |d: &Path, stage: &str| std::fs::create_dir_all(d.join(stage)).unwrap();
            // A stage's marker or pattern file, with `n` records.
            let put = |d: &Path, stage: &str, name: &str, doc: serde_json::Value| {
                mk(d, stage);
                std::fs::write(d.join(stage).join(name), doc.to_string()).unwrap();
            };
            let ents = |d: &Path, n: usize| {
                let list: Vec<_> = (0..n).map(|i| serde_json::json!({ "canonical_name": format!("e{i}") })).collect();
                put(d, stage_layout::ENTITIES, "phase_3_marker.json", serde_json::json!({ "entities": list }));
            };
            // A file job's embeddings, listing the entity rows it wrote into
            // the vault.
            let embed = |d: &Path, entities: &[&str]| {
                put(d, stage_layout::EMBEDDINGS, "phase_1_marker.json",
                    serde_json::json!({ "counts": { "fact": 3 }, "vault_entities": entities }));
            };
            // A file job's entities as grouping writes them: one file each.
            let file_ents = |d: &Path| {
                mk(&d.join(stage_layout::ENTITIES), "entities");
                put(d, stage_layout::ENTITIES, "entities/marisol.jsonl", serde_json::json!({
                    "canonical_id": "marisol", "canonical_name": "Marisol Okafor",
                    "entity_type": "person", "mention_count": 2,
                }));
            };
            let pats = |d: &Path, n: usize| {
                let list: Vec<_> = (0..n).map(|i| serde_json::json!({ "name": format!("p{i}") })).collect();
                mk(&d.join(stage_layout::PATTERNS), "patterns");
                put(d, stage_layout::PATTERNS, "patterns/work.json", serde_json::json!(list));
            };
            let file = |key: &str, src: &str, stages: &str| {
                let dir = base.join("vault").join(key);
                std::fs::create_dir_all(dir.join(stages)).unwrap();
                std::fs::write(dir.join(".source.json"), serde_json::json!({ "source_path": src }).to_string()).unwrap();
                dir.join(stages)
            };
            let vault = || source_availability("set:vault");

            // No member has anything: nothing.
            assert_eq!(vault(), SourceAvailability::default());

            // a's text is in.
            let a = file("file-a.md", "/in/a.md", "stages");
            mk(&a, stage_layout::INGESTION);
            assert_eq!(vault(), SourceAvailability { text: true, ..Default::default() });

            // a's facts are extracted but not embedded yet: still text only.
            facts(&a, "logistics", 2);
            facts(&a, "finance", 1);
            file_ents(&a);
            assert_eq!(vault(), SourceAvailability { text: true, ..Default::default() });

            // Embedded by a job from before file jobs built entity rows: its
            // facts are searchable, its entities are not.
            embed(&a, &[]);
            assert_eq!(
                vault(),
                SourceAvailability { text: true, facts: true, topic: Some("logistics".into()), ..Default::default() },
            );
            assert!(read_source_entities("set:vault".into()).is_null());
            // The same for a job whose entity rows all failed to embed, or
            // an old per-file summary its job never copied into the vault.
            put(&a, stage_layout::EMBEDDINGS, "phase_1_marker.json",
                serde_json::json!({ "counts": { "fact": 3, "entity": 1 }, "vault_entities": [] }));
            put(&a, stage_layout::ENTITIES, "phase_3_marker.json",
                serde_json::json!({ "entities": [{ "canonical_id": "marisol" }] }));
            assert!(read_source_entities("set:vault".into()).is_null());
            assert!(!vault().entities);
            std::fs::remove_file(a.join(stage_layout::ENTITIES).join("phase_3_marker.json")).unwrap();
            // Embedded with its entities, whose rows the same job copied
            // into the vault.
            embed(&a, &["marisol"]);
            let pre = SourceAvailability {
                text: true, facts: true, entities: true, topic: Some("logistics".into()), ..Default::default()
            };
            assert_eq!(vault(), pre);
            // b, mid-job with more facts but none embedded, changes nothing.
            let b = file("file-b.md", "/in/b.md", "stages-new");
            mk(&b, stage_layout::INGESTION);
            facts(&b, "admin", 5);
            file_ents(&b);
            assert_eq!(vault(), pre);
            // A file picked by hand: the same, from its own stages, and its
            // entity list says so too.
            assert_eq!(source_availability("file:file-a.md"), pre);
            assert_eq!(read_source_entities("file:file-a.md".into())["entities"][0]["canonical_id"], "marisol");
            // b's entities, not embedded, count for nothing on their own.
            std::fs::remove_dir_all(a.join(stage_layout::ENTITIES)).unwrap();
            assert_eq!(vault(), SourceAvailability { entities: false, ..pre.clone() });
            file_ents(&a);

            // Consolidation mid-job (its overlay, not promoted yet, and maybe
            // cancelled): the vault's store has none of it, so nothing changes,
            // and the entity list is still the members'.
            let overlay = base.join("vault").join("set-vault").join("stages-new");
            ents(&overlay, 3);
            pats(&overlay, 2);
            assert_eq!(vault(), pre);
            assert_eq!(read_source_entities("set:vault".into())["entities"][0]["canonical_id"], "marisol");
            std::fs::remove_dir_all(&overlay).unwrap();

            // Consolidated, but every set-wide stage published empty (a
            // small vault with nothing to connect): nothing more to claim.
            let set = base.join("vault").join("set-vault").join("stages");
            ents(&set, 0);
            pats(&set, 0);
            put(&set, stage_layout::INSIGHTS, "phase_1_marker.json", serde_json::json!({ "cross_domain": [], "critical": [] }));
            put(&set, stage_layout::ACTIONS, "phase_1_marker.json", serde_json::json!({ "actions": [] }));
            // (Consolidation replaced the files' entity rows with its own:
            // none.)
            assert_eq!(vault(), SourceAvailability { entities: false, ..pre.clone() });
            // With records: entities, patterns, and the set-wide layer.
            ents(&set, 4);
            pats(&set, 1);
            let full = SourceAvailability { entities: true, patterns: true, synthesis: true, ..pre.clone() };
            assert_eq!(vault(), full);
            // A citation of an entity the set's own layer doesn't name (a
            // file that finished after it) opens from the file that
            // embedded it.
            assert!(!read_source_entity("set:vault".into(), "marisol".into()).is_null());
            assert!(read_source_entity("set:vault".into(), "nobody".into()).is_null());
            // Insights alone are set-wide too, without claiming patterns.
            pats(&set, 0);
            put(&set, stage_layout::INSIGHTS, "phase_1_marker.json", serde_json::json!({ "cross_domain": [{}], "critical": [] }));
            assert_eq!(vault(), SourceAvailability { patterns: false, ..full });

            // Facts and their topic follow current membership: b embedded
            // outweighs a, until b leaves the vault.
            mk(&b, stage_layout::EMBEDDINGS);
            assert_eq!(vault().topic.as_deref(), Some("admin"));
            std::fs::write(
                base.join("config.json"),
                serde_json::json!({ "sets": { "vault": ["/in/a.md"] } }).to_string(),
            )
            .unwrap();
            assert_eq!(vault().topic.as_deref(), Some("logistics"));
        });
    }

    #[test]
    fn set_without_own_data_serves_provisional_member_aggregate() {
        with_home_dir(|home| {
            let base = home.join(".basevault");
            std::fs::create_dir_all(&base).unwrap();
            std::fs::write(
                base.join("config.json"),
                serde_json::json!({
                    "sets": { "vault": ["/in/a.md", "/in/b.md"] }
                })
                .to_string(),
            )
            .unwrap();
            // Member a: promoted stages, 2 work facts + one entity
            // (mention stream). Member b: stages-new ONLY (mid-fast) —
            // exercises the promoted-else-overlay member resolution.
            seed_source_facts(home, "file-a.md", "stages", 2);
            seed_source_facts(home, "file-b.md", "stages-new", 3);
            for (dir, src) in [("file-a.md", "/in/a.md"), ("file-b.md", "/in/b.md")] {
                std::fs::write(
                    base.join("vault").join(dir).join(".source.json"),
                    serde_json::json!({ "source_path": src }).to_string(),
                )
                .unwrap();
            }
            let ents = base.join("vault").join("file-a.md").join("stages")
                .join(stage_layout::ENTITIES).join("entities");
            std::fs::create_dir_all(&ents).unwrap();
            std::fs::write(
                ents.join("alice.jsonl"),
                "{\"name\":\"alice\",\"entity_type\":\"person\"}\n\
                 {\"name\":\"alice\",\"entity_type\":\"person\"}\n",
            )
            .unwrap();

            // No set-vault stages at all → the provisional aggregate.
            let tree = list_source_tree("set:vault".into());
            let names: Vec<&str> = tree.iter().map(|n| n.name.as_str()).collect();
            assert_eq!(names, vec![
                "Facts (5) · provisional",
                "Entities (1) · provisional",
            ]);
            assert!(tree.iter().all(|n| !n.is_new));
            // Click-through resolves through the same set source. (The
            // raw-dict topic reader — seed facts carry no evidence, so
            // the evidence-filtered FactRecord reader isn't probed here.)
            assert_eq!(read_source_facts_for_topic("set:vault".into(), "work".into()).len(), 5);
            let ent = read_source_entity("set:vault".into(), "alice".into());
            assert!(!ent.is_null());
            // The entity list: a file job with no entity summaries wrote no
            // marker, so its entities are listed from its entity files, once
            // its embeddings (which copied them into the vault) are out.
            assert!(read_source_entities("set:vault".into()).is_null());
            let emb = base.join("vault/file-a.md/stages").join(stage_layout::EMBEDDINGS);
            std::fs::create_dir_all(&emb).unwrap();
            std::fs::write(emb.join("phase_1_marker.json"), r#"{"vault_entities":["alice"]}"#).unwrap();
            let listed = read_source_entities("set:vault".into());
            assert_eq!(listed["entities"].as_array().map(|a| a.len()), Some(1));
            assert_eq!(listed["entities"][0], ent);
            // The moment the set has ANY own data, the provisional view
            // yields to the set's real (overlay-paired) tree.
            let set_new = base.join("vault").join("set-vault").join("stages-new")
                .join(stage_layout::EXTRACTION).join("facts");
            std::fs::create_dir_all(&set_new).unwrap();
            std::fs::write(set_new.join("work.jsonl"), "{\"summary\":\"c\"}\n").unwrap();
            let tree = list_source_tree("set:vault".into());
            assert_eq!(tree.len(), 1);
            assert_eq!(tree[0].name, "Facts (1)");
            assert_eq!(read_source_facts_for_topic("set:vault".into(), "work".into()).len(), 1);
        });
    }

    #[test]
    fn new_source_token_reads_the_overlay() {
        with_home_dir(|home| {
            seed_source_facts(home, "file-notes.md", "stages", 2);
            seed_source_facts(home, "file-notes.md", "stages-new", 3);
            // The `new:`-prefixed token resolves to stages-new — the
            // whole reader family (facts, entities, docs) rides this.
            let overlay = list_source_tree("new:file:file-notes.md".into());
            assert_eq!(overlay.len(), 1);
            assert_eq!(overlay[0].name, "Facts (3)");
            let base = list_source_tree("file:file-notes.md".into());
            assert_eq!(base.len(), 2); // merged pair when read unprefixed
        });
    }

    #[test]
    fn overlay_only_root_is_black_on_first_run() {
        with_home_dir(|home| {
            // Only the in-progress overlay exists (first run — no promoted
            // base). With no base twin there is no delta, so it must render
            // black, not blue "(new)".
            seed_source_facts(home, "file-notes.md", "stages-new", 3);
            let tree = list_source_tree("file:file-notes.md".into());
            assert_eq!(tree.len(), 1);
            assert_eq!(tree[0].name, "Facts (3)");
            assert!(!tree[0].is_new, "first/only version must not be blue new");
        });
    }

    #[test]
    fn overlay_paired_with_base_stays_new_delta() {
        with_home_dir(|home| {
            seed_source_facts(home, "file-notes.md", "stages", 2); // base (black)
            seed_source_facts(home, "file-notes.md", "stages-new", 3); // overlay
            let tree = list_source_tree("file:file-notes.md".into());
            assert_eq!(tree.len(), 2);
            assert!(!tree[0].is_new); // base row, black
            assert!(tree[1].is_new); // overlay twin — a real delta → blue
        });
    }

    #[test]
    fn title_case_helper() {
        assert_eq!(title_case("work"), "Work");
        assert_eq!(title_case("daily-insights"), "Daily Insights");
        assert_eq!(title_case("work_log"), "Work Log");
        // Already-cased input stays cased (no force-lowercase).
        assert_eq!(title_case("Pepys-diary"), "Pepys Diary");
    }

    #[test]
    fn read_run_preprocessed_inputs_returns_md_files_keyed_by_file_id() {
        with_home_dir(|home| {
            let jobs = home.join(".basevault").join("jobs");
            write_config_json(
                &jobs,
                "run-pre",
                serde_json::json!({"status": "completed", "agent": "app"}),
            );
            let docs = jobs
                .join("full-pipeline")
                .join("run-pre")
                .join("stages")
                .join(stage_layout::INGESTION)
                .join("documents");
            std::fs::create_dir_all(&docs).unwrap();
            std::fs::write(docs.join("note.md"), "# hello").unwrap();
            // Subdir + non-md file: subdir traversal works, non-md ignored.
            std::fs::create_dir_all(docs.join("nested")).unwrap();
            std::fs::write(docs.join("nested").join("inner.md"), "inner body").unwrap();
            std::fs::write(docs.join("skip.txt"), "ignored").unwrap();

            let v = read_run_preprocessed_inputs("run-pre".into());
            let m = v.as_object().expect("object");
            assert_eq!(m.get("note").and_then(|x| x.as_str()), Some("# hello"));
            assert_eq!(
                m.get("nested/inner").and_then(|x| x.as_str()),
                Some("inner body"),
            );
            assert!(m.get("skip").is_none());
            assert_eq!(m.len(), 2);
        });
    }

    #[test]
    fn read_run_preprocessed_inputs_empty_when_run_missing() {
        with_home_dir(|_home| {
            let v = read_run_preprocessed_inputs("nonexistent".into());
            let m = v.as_object().expect("object");
            assert!(m.is_empty());
        });
    }

    #[test]
    fn read_source_preprocessed_inputs_reads_set_stage_documents() {
        with_home_dir(|home| {
            // Seed a consolidated set's ingestion documents under the vault
            // state root, then read them through the `set:<id>` source token.
            let docs = home
                .join(".basevault").join("vault").join("set-vault")
                .join("stages").join(stage_layout::INGESTION).join("documents");
            std::fs::create_dir_all(&docs).unwrap();
            std::fs::write(docs.join("note.md"), "# hello").unwrap();
            std::fs::write(docs.join("skip.txt"), "ignored").unwrap();

            let v = read_source_preprocessed_inputs("set:vault".into());
            let m = v.as_object().expect("object");
            assert_eq!(m.get("note").and_then(|x| x.as_str()), Some("# hello"));
            assert!(m.get("skip").is_none());
            assert_eq!(m.len(), 1);
        });
    }
}
