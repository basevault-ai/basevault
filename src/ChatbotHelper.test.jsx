import { describe, it, expect, beforeEach, vi, afterEach } from "vitest";
import { render, cleanup, fireEvent, screen, waitFor, act } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { openUrl } from "@tauri-apps/plugin-opener";
import ChatbotHelper, {
  renumberCitations,
  citedRefsForHistory,
  renderAnswerWithRefs,
  runRefDate,
  buildReplyCopyText,
  labelForRun,
  convoLastDate,
  msgTime,
  chatSnippet,
  chatTurnId,
  inexactQuoteNote,
} from "./ChatbotHelper";
import { prettyDate, prettyDateTime } from "./dateFormat";
import { readFileSync } from "node:fs";
import { join } from "node:path";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn() }));
vi.mock("@tauri-apps/api/event", () => ({ listen: vi.fn() }));

// Chat is now a permanent panel — open on mount. Older tests opened it
// by clicking the corner pill first; that's now a no-op unless the panel
// was explicitly collapsed. Tolerant: click the pill only when present.
function openChatPanel() {
  const pill = screen.queryByTestId("chatbot-helper-pill");
  if (pill) fireEvent.click(pill);
}

// Render the panel and capture the `chatbot-event` handler the component
// subscribes to. Tests drive the component by calling the captured
// handler with synthetic payloads — same pattern App.test.jsx uses for
// `pipeline-progress`.
async function renderAndGetHandler(props = {}) {
  let handler = null;
  vi.mocked(listen).mockImplementation(async (evt, fn) => {
    if (evt === "chatbot-event") handler = fn;
    return () => {};
  });
  vi.mocked(invoke).mockImplementation(convoMock());
  const utils = render(<ChatbotHelper {...props} />);
  // Chat is now a permanent panel — it's open on mount, so the event
  // subscription is live without opening the pill first. Older behavior
  // started collapsed; click the pill only if it's still showing.
  const pill = screen.queryByTestId("chatbot-helper-pill");
  if (pill) fireEvent.click(pill);
  await waitFor(() => expect(handler).toBeTruthy());
  return { handler, ...utils };
}

// Args of the most recent invoke() for a specific command. The chat
// now persists the pending user message immediately on send (req 1),
// so a `chatbot_save_transcript` fires right after the `chatbot` call —
// `toHaveBeenLastCalledWith("chatbot", …)` would see the save as the
// last invoke. These assertions only care about the last *chatbot*
// call's payload, so scope to that command.
function lastInvokeArgs(cmd) {
  const calls = vi.mocked(invoke).mock.calls.filter((c) => c[0] === cmd);
  return calls.length ? calls[calls.length - 1][1] : undefined;
}

// #565 turned the single transcript into one-dir-per-conversation. The
// wiring contract these tests pin is unchanged in spirit — load/save a
// transcript, rehydrate/resume on mount — so this shim adapts a legacy
// (transcript-based) invoke impl to the conversation commands: list →
// one conversation, load_conversation → the old chatbot_load_transcript
// payload, save_conversation → the old save, set_active → ok. Tests
// keep expressing intent in `chatbot_load_transcript` terms; the
// component drives the real #565 commands underneath (jsdom =
// wiring-guard only, never acceptance — that is the packaged .app).
const CONVO = {
  // #568: identity is the immutable ISO-Z prefix, not the dir name.
  id: "2026-05-02T13-30-11Z",
  created: "2026-05-02T13-30-11Z",
  label: "conversation-1",
  name: "2026-05-02T13-30-11Z-conversation-1",
};
function convoMock(impl = async () => undefined) {
  return async (cmd, args) => {
    if (cmd === "chatbot_list_conversations") return [CONVO];
    if (cmd === "chatbot_set_active_conversation") return undefined;
    if (cmd === "chatbot_load_conversation")
      return impl("chatbot_load_transcript", args);
    if (cmd === "chatbot_save_conversation")
      return impl("chatbot_save_transcript", args);
    return impl(cmd, args);
  };
}

beforeEach(() => {
  vi.clearAllMocks();
});

afterEach(() => {
  cleanup();
});

describe("ChatbotHelper — async-listener cleanup race (doubled-output bug)", () => {
  it("tears down a subscription whose listen() resolves after unmount", async () => {
    let resolveListen;
    const unlistenSpy = vi.fn();
    // The panel is open on mount now, so the open-effect calls
    // refreshRuns() → invoke("chatbot_list_runs"); mock invoke so that
    // promise chain doesn't throw (this test is about listener teardown).
    vi.mocked(invoke).mockResolvedValue(undefined);
    vi.mocked(listen).mockImplementation(
      () =>
        new Promise((res) => {
          resolveListen = () => res(unlistenSpy);
        }),
    );
    const { unmount } = render(<ChatbotHelper />);
    unmount();
    await act(async () => {
      resolveListen();
    });
    expect(unlistenSpy).toHaveBeenCalledTimes(1);
  });

  it("does not double-append deltas under a single live subscription", async () => {
    let handler = null;
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      if (evt === "chatbot-event") handler = fn;
      return () => {};
    });
    vi.mocked(invoke).mockResolvedValue(undefined);
    render(<ChatbotHelper />);
    openChatPanel();
    await waitFor(() => expect(handler).toBeTruthy());
    const user = userEvent.setup();
    await user.type(screen.getByTestId("chatbot-helper-input"), "q");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => { handler({ payload: { event: "chatbot_chunk", delta: "Hello" } }); });
    expect(screen.getByTestId("chatbot-helper-a").textContent).toBe("Hello▌");
  });
});

describe("ChatbotHelper — collapsed/expanded toggle", () => {
  it("starts minimized (pill); openSignal pops the panel open", () => {
    vi.mocked(listen).mockResolvedValue(() => {});
    // Empty-vault first-run: chat is minimized to the corner pill.
    const { rerender } = render(<ChatbotHelper openSignal={0} />);
    expect(screen.getByTestId("chatbot-helper-pill")).toBeTruthy();
    expect(screen.queryByTestId("chatbot-helper-panel")).toBeNull();
    // App bumps openSignal once the first file is fast-ingested → open.
    rerender(<ChatbotHelper openSignal={1} />);
    expect(screen.getByTestId("chatbot-helper-panel")).toBeTruthy();
    expect(screen.queryByTestId("chatbot-helper-pill")).toBeNull();
  });

  it("collapsing to the pill, then clicking it re-expands the panel", () => {
    vi.mocked(listen).mockResolvedValue(() => {});
    render(<ChatbotHelper />);
    // Starts minimized — open it first.
    fireEvent.click(screen.getByTestId("chatbot-helper-pill"));
    expect(screen.getByTestId("chatbot-helper-panel")).toBeTruthy();
    // Collapse → pill, then re-open.
    fireEvent.click(screen.getByTestId("chatbot-helper-close"));
    expect(screen.queryByTestId("chatbot-helper-panel")).toBeNull();
    fireEvent.click(screen.getByTestId("chatbot-helper-pill"));
    expect(screen.getByTestId("chatbot-helper-panel")).toBeTruthy();
  });

  it("clicking close collapses back to the pill", () => {
    vi.mocked(listen).mockResolvedValue(() => {});
    render(<ChatbotHelper />);
    openChatPanel();
    fireEvent.click(screen.getByTestId("chatbot-helper-close"));
    expect(screen.queryByTestId("chatbot-helper-panel")).toBeNull();
    expect(screen.getByTestId("chatbot-helper-pill")).toBeTruthy();
  });

  it("the minimize control reads as collapse, not close (_ + label)", () => {
    vi.mocked(listen).mockResolvedValue(() => {});
    render(<ChatbotHelper />);
    openChatPanel();
    const btn = screen.getByTestId("chatbot-helper-close");
    expect(btn.textContent).toBe("_");
    expect(btn.getAttribute("aria-label")).toBe("Collapse chat");
  });

  it("clicking the header bar (non-interactive area) collapses", () => {
    vi.mocked(listen).mockResolvedValue(() => {});
    const { container } = render(<ChatbotHelper />);
    openChatPanel();
    // The title is a plain, non-interactive part of the black bar —
    // clicking it must collapse, same as the _ button.
    fireEvent.click(container.querySelector(".chatbot-helper-title"));
    expect(screen.queryByTestId("chatbot-helper-panel")).toBeNull();
    expect(screen.getByTestId("chatbot-helper-pill")).toBeTruthy();
  });

  it("a click on an interactive control in the bar does not collapse", () => {
    vi.mocked(listen).mockResolvedValue(() => {});
    const { container } = render(<ChatbotHelper />);
    openChatPanel();
    // Drive the header's click handler directly with a synthetic
    // target inside an interactive element: the hit-target guard must
    // bail out so the bar-click does NOT collapse. (The _ button's own
    // handler still collapses on a real click — covered above; this
    // isolates the guard so a future in-bar control — #533 / human
    // additions — can't accidentally minimize the panel.)
    const header = container.querySelector(".chatbot-helper-header");
    const probe = document.createElement("button");
    header.appendChild(probe);
    fireEvent.click(probe);
    expect(screen.getByTestId("chatbot-helper-panel")).toBeTruthy();
  });
});

describe("ChatbotHelper — send flow", () => {
  it("send fires the chatbot invoke with the query and empty history", async () => {
    const user = userEvent.setup();
    await renderAndGetHandler();
    await user.type(screen.getByTestId("chatbot-helper-input"), "what did I do?");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    expect(invoke).toHaveBeenCalledWith("chatbot", {
      convoTurnId: expect.any(Number),
      query: "what did I do?",
      history: [],
    });
  });

  it("Send is disabled until something non-blank is typed", async () => {
    const user = userEvent.setup();
    await renderAndGetHandler();
    const send = screen.getByTestId("chatbot-helper-send");
    expect(send.disabled).toBe(true);
    await user.type(screen.getByTestId("chatbot-helper-input"), "  ");
    expect(send.disabled).toBe(true);
    await user.type(screen.getByTestId("chatbot-helper-input"), "q");
    expect(send.disabled).toBe(false);
  });

  it("Send becomes a Stop control while streaming", async () => {
    const user = userEvent.setup();
    await renderAndGetHandler();
    await user.type(screen.getByTestId("chatbot-helper-input"), "q");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    // The send button is gone; a Stop control takes its place.
    expect(screen.queryByTestId("chatbot-helper-send")).toBeNull();
    expect(screen.getByTestId("chatbot-helper-stop")).toBeTruthy();
  });

  it("clicking Stop terminates generation (invokes chatbot_cancel), not just UI", async () => {
    const user = userEvent.setup();
    const { handler } = await renderAndGetHandler();
    await user.type(screen.getByTestId("chatbot-helper-input"), "q");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => { handler({ payload: { event: "chatbot_chunk", delta: "partial" } }); });
    await user.click(screen.getByTestId("chatbot-helper-stop"));
    // The actual server-side cancellation must be requested.
    expect(invoke).toHaveBeenCalledWith("chatbot_cancel");
    // Partial answer is retained; streaming ends (Stop → Send back).
    expect(screen.getByTestId("chatbot-helper-a").textContent).toContain("partial");
    expect(screen.getByTestId("chatbot-helper-send")).toBeTruthy();
  });

  it("chatbot_stopped from the sidecar leaves streaming with the partial answer", async () => {
    const user = userEvent.setup();
    const { handler } = await renderAndGetHandler();
    await user.type(screen.getByTestId("chatbot-helper-input"), "q");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => { handler({ payload: { event: "chatbot_chunk", delta: "half an answer" } }); });
    act(() => { handler({ payload: { event: "chatbot_stopped" } }); });
    expect(screen.getByTestId("chatbot-helper-a").textContent).toContain("half an answer");
    expect(screen.getByTestId("chatbot-helper-send")).toBeTruthy();
  });

  it("renames the surface to Chat About Your Data", async () => {
    vi.mocked(listen).mockResolvedValue(() => {});
    render(<ChatbotHelper />);
    // Starts minimized — the collapsed pill carries the label...
    expect(screen.getByTestId("chatbot-helper-pill").textContent)
      .toBe("Chat About Your Data");
    // ...and the open panel title shows the same label.
    fireEvent.click(screen.getByTestId("chatbot-helper-pill"));
    expect(screen.getByText("Chat About Your Data")).toBeTruthy();
  });

  it("chatbot_bound shows the bound corpus run as grey subtext under the title", async () => {
    const { handler } = await renderAndGetHandler();
    // No binding announced yet → no subtext (nothing to mislead about).
    expect(screen.queryByTestId("chatbot-helper-boundrun")).toBeNull();
    act(() => {
      handler({ payload: { event: "chatbot_bound", run: "personal-os" } });
    });
    const sub = screen.getByTestId("chatbot-helper-boundrun");
    expect(sub.textContent).toContain("personal-os");
    // A null run (no processed corpus) clears it rather than showing a
    // stale/blank binding.
    act(() => {
      handler({ payload: { event: "chatbot_bound", run: null } });
    });
    expect(screen.queryByTestId("chatbot-helper-boundrun")).toBeNull();
  });

  it("renders the run selector with human labels and rebinds on pick (#507)", async () => {
    let handler = null;
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      if (evt === "chatbot-event") handler = fn;
      return () => {};
    });
    // The backend label is the corpus SUBJECT ONLY — the time is never
    // baked into it server-side (that string would be UTC, ahead of the
    // run view for any non-UTC user, #984). The time rides on
    // `created_at` and is rendered client-side in local tz.
    const rows = [
      {
        run_id: "2026-05-16T03-14-54Z-xttq",
        label: "personal-os.txt",
        created_at: "2026-05-16T03:14:54Z",
        store_path: "/s/x",
        bound: true,
      },
      {
        run_id: "2026-05-16T01-14-42Z-f66s",
        label: "barbellion-disappointed-man.txt",
        created_at: "2026-05-16T01:14:42Z",
        store_path: "/s/f",
        bound: false,
      },
    ];
    vi.mocked(invoke).mockImplementation(async (cmd) =>
      cmd === "chatbot_list_runs" ? rows : undefined,
    );
    render(<ChatbotHelper />);
    openChatPanel();
    await waitFor(() => expect(handler).toBeTruthy());

    // The shared dropdown's collapsed toggle shows the backend-marked
    // bound run by its human label; the opaque slug never surfaces.
    const toggle = await screen.findByTestId("chatbot-helper-runtoggle");
    expect(toggle.textContent).toContain("personal-os.txt");
    expect(toggle.textContent).not.toContain("xttq");
    // The time is the LOCAL-tz render of `created_at` (test tz is NYC,
    // UTC−4: 03:14 UTC → 11:14 PM the PREVIOUS day), NOT the UTC
    // wall-clock the old server-side label embedded (#984).
    expect(toggle.textContent).toContain(prettyDateTime("2026-05-16T03:14:54Z"));
    expect(toggle.textContent).toContain("May 15, 11:14 PM");
    expect(toggle.textContent).not.toContain("May 16, 03:14");
    // Opening the menu lists every run by its human label.
    fireEvent.click(toggle);
    const menu = await screen.findByTestId("chatbot-helper-runmenu");
    expect(menu.textContent).toContain("personal-os.txt");
    expect(menu.textContent).toContain("barbellion-disappointed-man.txt");
    // Each row's time is the local-tz render of its own `created_at`.
    expect(menu.textContent).toContain(prettyDateTime("2026-05-16T03:14:54Z"));
    expect(menu.textContent).toContain(prettyDateTime("2026-05-16T01:14:42Z"));

    // Picking the other run rebinds the chat via chatbot_select_run.
    fireEvent.click(
      screen.getByTestId(
        "chatbot-helper-runrow-name-2026-05-16T01-14-42Z-f66s",
      ),
    );
    expect(invoke).toHaveBeenCalledWith("chatbot_select_run", {
      runId: "2026-05-16T01-14-42Z-f66s",
    });
    // The fresh session's chatbot_bound keeps the picked run current
    // (the collapsed toggle now reads the picked run's label).
    act(() => {
      handler({
        payload: {
          event: "chatbot_bound",
          run: "2026-05-16T01-14-42Z-f66s",
          selection: "user",
        },
      });
    });
    await waitFor(() =>
      expect(
        screen.getByTestId("chatbot-helper-runtoggle").textContent,
      ).toContain("barbellion-disappointed-man.txt"),
    );
  });

  it("choosing the source the chat is on by default makes it a hand pick; a hand pick is not re-sent", async () => {
    let handler = null;
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      if (evt === "chatbot-event") handler = fn;
      return () => {};
    });
    const rows = [
      { run_id: "set:vault", label: "Vault - everything", created_at: "2026-05-16T03:14:54Z", store_path: "/v", bound: false },
      { run_id: "file:file-a.md", label: "a.md", created_at: "2026-05-16T01:14:42Z", store_path: "/a", bound: true },
    ];
    vi.mocked(invoke).mockImplementation(async (cmd) =>
      cmd === "chatbot_list_runs" ? rows : undefined,
    );
    render(<ChatbotHelper />);
    openChatPanel();
    await waitFor(() => expect(handler).toBeTruthy());
    const pickA = async () => {
      fireEvent.click(await screen.findByTestId("chatbot-helper-runtoggle"));
      fireEvent.click(await screen.findByTestId("chatbot-helper-runrow-name-file:file-a.md"));
    };
    const picks = () =>
      vi.mocked(invoke).mock.calls.filter((c) => c[0] === "chatbot_select_run");

    // On the file by default (after its ingest): choosing it is a pick.
    act(() => {
      handler({ payload: { event: "chatbot_bound", run: "file:file-a.md", selection: "default" } });
    });
    await pickA();
    expect(picks()).toEqual([["chatbot_select_run", { runId: "file:file-a.md" }]]);

    // Already a hand pick: choosing it again changes nothing.
    act(() => {
      handler({ payload: { event: "chatbot_bound", run: "file:file-a.md", selection: "user" } });
    });
    await pickA();
    expect(picks()).toHaveLength(1);
  });

  it("shows the run's name (rename, else 4-letter id) alongside the label (#531)", async () => {
    vi.mocked(listen).mockImplementation(async () => () => {});
    const rows = [
      {
        run_id: "2026-05-16T14-11-07Z-cp9y",
        label: "personal-os.txt",
        created_at: "2026-05-16T14:11:07Z",
        store_path: "/s/c",
        bound: true,
      },
      {
        run_id: "2026-05-16T01-14-42Z-f66s",
        label: "barbellion-disappointed-man.txt",
        created_at: "2026-05-16T01:14:42Z",
        store_path: "/s/f",
        bound: false,
      },
    ];
    vi.mocked(invoke).mockImplementation(async (cmd) =>
      cmd === "chatbot_list_runs" ? rows : undefined,
    );
    // Mirror App's resolver: rename when set, else the 4-letter id.
    const resolveRunName = (id) =>
      id === "2026-05-16T01-14-42Z-f66s"
        ? "my-journal"
        : id === "2026-05-16T14-11-07Z-cp9y"
          ? "cp9y"
          : "";
    render(<ChatbotHelper resolveRunName={resolveRunName} />);
    openChatPanel();

    const toggle = await screen.findByTestId("chatbot-helper-runtoggle");
    // Collapsed toggle: 4-letter id appended to the bound run's subject
    // label; the time is the local-tz render of `created_at` (NYC, UTC−4:
    // 14:11 UTC → 10:11 AM), never the UTC server string (#984).
    expect(toggle.textContent).toContain("personal-os.txt");
    expect(toggle.textContent).toContain("cp9y");
    expect(toggle.textContent).toContain(prettyDateTime("2026-05-16T14:11:07Z"));
    expect(toggle.textContent).toContain("May 16, 10:11 AM");
    fireEvent.click(toggle);
    const menu = await screen.findByTestId("chatbot-helper-runmenu");
    // The rename (not the dir-name slug) for the renamed run.
    expect(menu.textContent).toContain(
      "barbellion-disappointed-man.txt",
    );
    expect(menu.textContent).toContain("my-journal");
    expect(menu.textContent).not.toContain("f66s");
  });

  it("a selector rebind does not yank the transcript when scrolled up", async () => {
    const user = userEvent.setup();
    const { handler } = await renderAndGetHandler();
    // One in-flight turn so the rebind has a turn to cancel.
    await user.type(screen.getByTestId("chatbot-helper-input"), "hi");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => {
      handler({ payload: { event: "chatbot_chunk", delta: "answer" } });
    });

    // jsdom has no layout — synthesize a tall, scrolled-up pane.
    const pane = document.querySelector(".chatbot-helper-body");
    let st = 0;
    Object.defineProperty(pane, "scrollHeight", {
      value: 1000,
      configurable: true,
    });
    Object.defineProperty(pane, "clientHeight", {
      value: 300,
      configurable: true,
    });
    Object.defineProperty(pane, "scrollTop", {
      configurable: true,
      get: () => st,
      set: (v) => {
        st = v;
      },
    });
    // User scrolls up to read scrollback (far from the bottom).
    st = 0;
    fireEvent.scroll(pane);

    // A selector pick rebinds → the sidecar cancels the in-flight turn
    // → chatbot_stopped patches the transcript. It must STAY where the
    // user left it, not jump to the bottom (the reported bug).
    act(() => {
      handler({ payload: { event: "chatbot_stopped" } });
    });
    expect(st).toBe(0);

    // Sanity: the user's OWN new message still comes into view.
    await user.type(screen.getByTestId("chatbot-helper-input"), "next");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    expect(st).toBe(1000);
  });

  it("Enter without Shift sends; Shift+Enter inserts a newline", async () => {
    const user = userEvent.setup();
    await renderAndGetHandler();
    const input = screen.getByTestId("chatbot-helper-input");
    await user.type(input, "line1");
    await user.keyboard("{Shift>}{Enter}{/Shift}");
    await user.type(input, "line2");
    // Shift+Enter must not SEND (the run-list fetch on panel open is a
    // separate invoke and expected).
    expect(invoke).not.toHaveBeenCalledWith("chatbot", expect.anything());
    expect(input.value).toBe("line1\nline2");
    await user.keyboard("{Enter}");
    expect(invoke).toHaveBeenCalledWith("chatbot", {
      convoTurnId: expect.any(Number),
      query: "line1\nline2",
      history: [],
    });
  });
});

describe("ChatbotHelper — multi-turn transcript", () => {
  it("appends chatbot_chunk deltas into the in-flight turn's answer", async () => {
    const user = userEvent.setup();
    const { handler } = await renderAndGetHandler();
    await user.type(screen.getByTestId("chatbot-helper-input"), "q");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => { handler({ payload: { event: "chatbot_chunk", delta: "Hello" } }); });
    act(() => { handler({ payload: { event: "chatbot_chunk", delta: " world" } }); });
    expect(screen.getByTestId("chatbot-helper-a").textContent).toContain("Hello world");
  });

  it("chatbot_replace overwrites the bubble — #845 mixed-shape wipe", async () => {
    // The sidecar leaks the prose preamble around an embedded JSON
    // tool call as ordinary chunks, then emits chatbot_replace with
    // empty text once parse_tool_call extracts the call. The reducer
    // must REPLACE the turn's `a` (not append), so the persisted
    // transcript carries the clean text and the user sees the wipe.
    // textContent may also carry the trailing streaming caret (▌);
    // strip it before equality checks on the empty-bubble state.
    const user = userEvent.setup();
    const { handler } = await renderAndGetHandler();
    await user.type(screen.getByTestId("chatbot-helper-input"), "q");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => { handler({ payload: { event: "chatbot_chunk", delta: 'Looking now... {"tool":' } }); });
    // Pre-wipe: the leak is visible.
    expect(screen.getByTestId("chatbot-helper-a").textContent).toContain('"tool"');
    act(() => { handler({ payload: { event: "chatbot_replace", text: "" } }); });
    // Post-wipe: the JSON / preamble is gone (caret may remain).
    const wiped =
      screen.getByTestId("chatbot-helper-a").textContent.replace("▌", "");
    expect(wiped).toBe("");
    // Next-hop grounded answer streams normally on top of the wipe.
    act(() => { handler({ payload: { event: "chatbot_chunk", delta: "Clean answer." } }); });
    expect(screen.getByTestId("chatbot-helper-a").textContent).toContain("Clean answer.");
    expect(screen.getByTestId("chatbot-helper-a").textContent).not.toContain("tool");
    expect(screen.getByTestId("chatbot-helper-a").textContent).not.toContain("Looking now");
  });

  it("retains the prior turn and feeds it back as history on the next send", async () => {
    const user = userEvent.setup();
    const { handler } = await renderAndGetHandler();
    const input = screen.getByTestId("chatbot-helper-input");
    await user.type(input, "first question");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => { handler({ payload: { event: "chatbot_chunk", delta: "first answer" } }); });
    act(() => { handler({ payload: { event: "chatbot_done", resources: null } }); });

    await user.type(input, "follow up");
    await user.click(screen.getByTestId("chatbot-helper-send"));

    // Both turns are on screen — nothing was wiped.
    const questions = screen.getAllByTestId("chatbot-helper-q");
    expect(questions.map((q) => q.textContent)).toEqual([
      "first question",
      "follow up",
    ]);
    // The completed prior turn is fed back as conversation history.
    expect(lastInvokeArgs("chatbot")).toEqual({
      convoTurnId: expect.any(Number),
      query: "follow up",
      history: [
        { role: "user", content: "first question" },
        { role: "assistant", content: "first answer" },
      ],
    });
  });

  it("keeps a cancelled turn's user message in history (the name-recall bug)", async () => {
    // Human's root-caused defect: "my name is alex" → response
    // Stopped → "what's my name" must still send "my name is alex" to
    // the model. History must include EVERY user message since the
    // last successful answer, not just completed user→assistant pairs.
    const user = userEvent.setup();
    const { handler } = await renderAndGetHandler();
    const input = screen.getByTestId("chatbot-helper-input");
    await user.type(input, "my name is alex");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    // Cancel before any answer streams (assistant slot stays empty).
    await user.click(screen.getByTestId("chatbot-helper-stop"));
    await user.type(input, "what's my name");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    expect(lastInvokeArgs("chatbot")).toEqual({
      convoTurnId: expect.any(Number),
      query: "what's my name",
      history: [{ role: "user", content: "my name is alex" }],
    });
  });

  it("keeps the partial assistant text of a cancelled turn in history", async () => {
    const user = userEvent.setup();
    const { handler } = await renderAndGetHandler();
    const input = screen.getByTestId("chatbot-helper-input");
    await user.type(input, "tell me a long story");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => { handler({ payload: { event: "chatbot_chunk", delta: "Once upon a" } }); });
    act(() => { handler({ payload: { event: "chatbot_stopped" } }); });
    await user.type(input, "continue");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    expect(lastInvokeArgs("chatbot")).toEqual({
      convoTurnId: expect.any(Number),
      query: "continue",
      history: [
        { role: "user", content: "tell me a long story" },
        { role: "assistant", content: "Once upon a" },
      ],
    });
  });

  it("drops a refused turn's assistant text from history (#834)", async () => {
    // The no-corpus refusal chunk lands in the turn's `a` field via
    // the same chatbot_chunk path as any other reply. The sidecar
    // signals this case with `refused: true` on chatbot_done so the
    // UI marks the turn and EXCLUDES its assistant slot from the
    // history fed into the next send. Without this, the deterministic
    // refusal text round-tripped through the prompt and the model
    // learned to mimic it as prose on every follow-up turn even after
    // a corpus was bound — the #834 history-poisoning loop.
    const user = userEvent.setup();
    const { handler } = await renderAndGetHandler();
    const input = screen.getByTestId("chatbot-helper-input");
    await user.type(input, "first question");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => { handler({ payload: { event: "chatbot_chunk", delta: "Nothing is in your vault yet — add a file, and this chat will search it as soon as its text is ready." } }); });
    act(() => { handler({ payload: { event: "chatbot_done", resources: null, run: null, refused: true } }); });
    await user.type(input, "again");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    // The refused turn's user message survives (existing contract for
    // partial / errored turns); its assistant slot is dropped.
    expect(lastInvokeArgs("chatbot")).toEqual({
      convoTurnId: expect.any(Number),
      query: "again",
      history: [{ role: "user", content: "first question" }],
    });
  });

  it("sends each answer's citations with the source that answered it", async () => {
    // The host looks the ids up in the store it is bound to now, and
    // seeds them only when that is the answer's own source and each
    // record still has the cited fingerprint.
    const user = userEvent.setup();
    const { handler } = await renderAndGetHandler();
    const input = screen.getByTestId("chatbot-helper-input");
    await user.type(input, "who asked me?");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => { handler({ payload: { event: "chatbot_chunk", delta: "Marta did [1]." } }); });
    act(() => {
      handler({ payload: {
        event: "chatbot_done",
        resources: [{ index: 1, kind: "fact", record_id: "garden:0", preview: "p", fingerprint: "fp0" }],
        run: "file:file-a.md",
        selection: "default",
      } });
    });
    await user.type(input, "tell me more about [1]");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    expect(lastInvokeArgs("chatbot").history[1]).toMatchObject({
      role: "assistant",
      cited_refs: [{ kind: "fact", record_id: "garden:0", fingerprint: "fp0" }],
      cited_run: "file:file-a.md",
    });
  });

  it("sends an answer's citations in the order they are shown, so a follow-up's [1] is the [1] on screen", async () => {
    // The model numbered the sources 2 and 5 but mentioned 5 first, so
    // the screen shows the "5" source as [1]. The host seats cited_refs
    // at [1..K] in the order sent, so they must go in that on-screen
    // order, not the host's ascending one.
    const user = userEvent.setup();
    const { handler } = await renderAndGetHandler();
    const input = screen.getByTestId("chatbot-helper-input");
    await user.type(input, "what changed most recently?");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => { handler({ payload: { event: "chatbot_chunk", delta: "Prices fell in November [5]. Back in June you switched [2]." } }); });
    act(() => {
      handler({ payload: {
        event: "chatbot_done",
        resources: [
          { index: 2, kind: "fact", record_id: "finance:1", preview: "june", fingerprint: "fpJune" },
          { index: 5, kind: "fact", record_id: "finance:2", preview: "nov", fingerprint: "fpNov" },
        ],
        run: "set:vault",
        selection: "default",
      } });
    });
    expect(screen.getByText("Prices fell in November", { exact: false }).textContent)
      .toContain("[1]");
    await user.type(input, "tell me more about [1]");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    expect(lastInvokeArgs("chatbot").history[1].cited_refs).toEqual([
      { kind: "fact", record_id: "finance:2", fingerprint: "fpNov" },
      { kind: "fact", record_id: "finance:1", fingerprint: "fpJune" },
    ]);
  });

  it("keeps the assistant slot of a non-refused completion in history", async () => {
    // Sister-case to the refusal-drop test above: a turn that completes
    // without `refused: true` (or with it explicitly false) MUST keep
    // its assistant slot in history. Confirms the filter is narrow —
    // only refused turns lose their content.
    const user = userEvent.setup();
    const { handler } = await renderAndGetHandler();
    const input = screen.getByTestId("chatbot-helper-input");
    await user.type(input, "tell me about work");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => { handler({ payload: { event: "chatbot_chunk", delta: "Here is what I found." } }); });
    act(() => { handler({ payload: { event: "chatbot_done", resources: null, run: "run-A", refused: false } }); });
    await user.type(input, "more");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    expect(lastInvokeArgs("chatbot")).toEqual({
      convoTurnId: expect.any(Number),
      query: "more",
      history: [
        { role: "user", content: "tell me about work" },
        { role: "assistant", content: "Here is what I found." },
      ],
    });
  });

  it("resolves resources to titled labels that open in the big window", async () => {
    const user = userEvent.setup();
    const onOpenResource = vi.fn();
    // Parent resolver: raw {index,kind,record_id} → real anchor + a
    // legible label. The component patches the turn with the result.
    const resolveResource = vi.fn(async (r) => ({
      relPath: "1-facts/work",
      anchor: "emotion-2",
      label: `fact · work · title ${r.record_id}`,
    }));
    const { handler } = await renderAndGetHandler({
      onOpenResource, resolveResource,
    });
    // Which corpus run this session answers from — resolution + the
    // click must carry it so the main window opens the right run.
    act(() => {
      handler({ payload: { event: "chatbot_bound", run: "run-xyz" } });
    });
    await user.type(screen.getByTestId("chatbot-helper-input"), "what did I note?");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => {
      handler({ payload: { event: "chatbot_retrieving", query: "my notes" } });
    });
    expect(screen.getByTestId("chatbot-helper-retrieving").textContent)
      .toContain("Searching your data");
    act(() => { handler({ payload: { event: "chatbot_chunk", delta: "Per [1]" } }); });
    const res1 = { index: 1, kind: "fact", record_id: "work:2" };
    act(() => {
      handler({
        payload: {
          event: "chatbot_done",
          resources: [
            res1,
            { index: 3, kind: "fact", record_id: "work:5" },
          ],
        },
      });
    });
    expect(screen.queryByTestId("chatbot-helper-retrieving")).toBeNull();
    expect(screen.getByTestId("chatbot-helper-resources")).toBeTruthy();
    // Resolver ran per resource with the bound run.
    await waitFor(() =>
      expect(resolveResource).toHaveBeenCalledWith(res1, "run-xyz"));
    // The row shows the resolved title, not the opaque record_id, and
    // there is no inline-expand preview. The display label uses NBSP
    // around middots (U+00A0·U+00A0) so separators never lead/trail a
    // wrapped line — the stored label and copy text keep plain spaces.
    await waitFor(() =>
      expect(screen.getByTestId("chatbot-helper-resource-1").textContent)
        .toContain("fact · work · title work:2"));
    expect(screen.queryByTestId("chatbot-helper-resource-preview-1")).toBeNull();
    // Clicking opens the cited item in the big window via the parent,
    // carrying the resolved target (relPath/anchor) + the bound run.
    await user.click(screen.getByTestId("chatbot-helper-resource-open-1"));
    expect(onOpenResource).toHaveBeenCalledWith(
      expect.objectContaining({
        index: 1, relPath: "1-facts/work", anchor: "emotion-2",
      }),
      "run-xyz",
    );
  });

  it("web citations: distinct search label, no store resolution, click opens the browser", async () => {
    const user = userEvent.setup();
    const onOpenResource = vi.fn();
    const resolveResource = vi.fn(async () => ({ relPath: "x", label: "y" }));
    const { handler } = await renderAndGetHandler({
      onOpenResource, resolveResource,
    });
    await user.type(screen.getByTestId("chatbot-helper-input"), "capital of france?");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    // A web hop labels the live status as a WEB search — the user-visible
    // signal that this query text is leaving the machine.
    act(() => {
      handler({ payload: {
        event: "chatbot_retrieving", query: "capital of france",
        tool: "web_search",
      } });
    });
    expect(screen.getByTestId("chatbot-helper-retrieving").textContent)
      .toContain("Searching the web for “capital of france”");
    act(() => { handler({ payload: { event: "chatbot_chunk", delta: "Paris [1]" } }); });
    const webRes = {
      index: 1, kind: "web", record_id: "https://x.example/paris",
      url: "https://x.example/paris", title: "Paris page",
      preview: "(web) Paris page — Paris is the capital.",
    };
    act(() => {
      handler({ payload: { event: "chatbot_done", resources: [webRes] } });
    });
    // All-web reply: heading says the web, not "your data".
    expect(screen.getByTestId("chatbot-helper-resources").textContent)
      .toContain("Sources from the web");
    // Web rows resolve locally (title · host) — the store resolver is
    // never asked about a URL it can't know.
    expect(resolveResource).not.toHaveBeenCalled();
    // NBSP-wrapped middot in the rendered label (ResourceItem's
    // wrap-safe separator) — assert the parts, not the separator.
    await waitFor(() => {
      const label = screen.getByTestId("chatbot-helper-resource-1").textContent;
      expect(label).toContain("Paris page");
      expect(label).toContain("x.example");
    });
    // Clicking opens the page in the system browser, not the vault.
    await user.click(screen.getByTestId("chatbot-helper-resource-open-1"));
    expect(openUrl).toHaveBeenCalledWith("https://x.example/paris");
    expect(onOpenResource).not.toHaveBeenCalled();
  });

  it("a chat citation labels by convo + message snippet and clicking opens that conversation", async () => {
    const user = userEvent.setup();
    const onOpenResource = vi.fn();
    const resolveResource = vi.fn(async () => ({ relPath: "x", label: "y" }));
    const { handler } = await renderAndGetHandler({
      onOpenResource, resolveResource,
    });
    await user.type(screen.getByTestId("chatbot-helper-input"), "what did we say about Alice?");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => { handler({ payload: { event: "chatbot_chunk", delta: "You said [1]" } }); });
    const chatRes = {
      index: 1, kind: "chat", record_id: "chat:2026-07-20T01-36-34Z@2",
      cid: "2026-07-20T01-36-34Z", title: "cli-chat-3", turn_index: 2,
      preview: "User: who is Alice\nAssistant: your cousin",
    };
    act(() => {
      handler({ payload: { event: "chatbot_done", resources: [chatRes] } });
    });
    // Chat rows resolve locally — the store resolver is never asked (chat
    // isn't a run-tree record).
    expect(resolveResource).not.toHaveBeenCalled();
    // Label carries the message snippet (the user's question), so two
    // citations to different messages of the same convo aren't identical.
    // The cited conversation isn't in this list (it holds only the open
    // one), so its name reads as a plain "Conversation", dated by its id.
    await waitFor(() => {
      const label = screen.getByTestId("chatbot-helper-resource-1").textContent;
      expect(label).toContain("Conversation\u00a0·\u00a0who is Alice");
    });
    expect(screen.getByTestId("chatbot-helper-resource-date-1").textContent)
      .toBe(prettyDate("2026-07-20T01:36:34Z"));
    // Clicking cites back to the source conversation — switches to it
    // (loads its turns), doesn't route to the vault file tree.
    await user.click(screen.getByTestId("chatbot-helper-resource-open-1"));
    expect(lastInvokeArgs("chatbot_load_conversation"))
      .toEqual({ id: "2026-07-20T01-36-34Z" });
    expect(onOpenResource).not.toHaveBeenCalled();
  });

  it("chat citation navigation supports Back/Forward across conversations", async () => {
    const user = userEvent.setup();
    const { handler } = await renderAndGetHandler();
    // Wait for mount-init to bind the active conversation (so the first
    // navigation can seed the current location for Back).
    await waitFor(() =>
      expect(lastInvokeArgs("chatbot_load_conversation")).toEqual({ id: CONVO.id }));
    // No history yet → both disabled (same as the content pane on load).
    expect(screen.getByTestId("chatbot-helper-nav-back").disabled).toBe(true);
    expect(screen.getByTestId("chatbot-helper-nav-forward").disabled).toBe(true);

    await user.type(screen.getByTestId("chatbot-helper-input"), "recall?");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => { handler({ payload: { event: "chatbot_chunk", delta: "see [1]" } }); });
    const chatRes = {
      index: 1, kind: "chat", record_id: "chat:2026-07-20T01-36-34Z@2",
      cid: "2026-07-20T01-36-34Z", title: "cli-chat-3", turn_index: 2,
      preview: "User: q\nAssistant: a",
    };
    act(() => {
      handler({ payload: { event: "chatbot_done", resources: [chatRes] } });
    });

    // Click the citation → navigate to the cited conversation. Back turns
    // on, Forward stays off (we're at the tip).
    await user.click(screen.getByTestId("chatbot-helper-resource-open-1"));
    expect(lastInvokeArgs("chatbot_load_conversation"))
      .toEqual({ id: "2026-07-20T01-36-34Z" });
    await waitFor(() =>
      expect(screen.getByTestId("chatbot-helper-nav-back").disabled).toBe(false));
    expect(screen.getByTestId("chatbot-helper-nav-forward").disabled).toBe(true);

    // Back → returns to the conversation we came from.
    await user.click(screen.getByTestId("chatbot-helper-nav-back"));
    expect(lastInvokeArgs("chatbot_load_conversation")).toEqual({ id: CONVO.id });
    await waitFor(() =>
      expect(screen.getByTestId("chatbot-helper-nav-forward").disabled).toBe(false));

    // Forward → returns to the cited conversation.
    await user.click(screen.getByTestId("chatbot-helper-nav-forward"));
    expect(lastInvokeArgs("chatbot_load_conversation"))
      .toEqual({ id: "2026-07-20T01-36-34Z" });
  });

  it("empty states name the tool that came up empty (web vs vault vs both)", async () => {
    const user = userEvent.setup();
    const { handler } = await renderAndGetHandler();
    // Web-only turn that found nothing: the empty state is a WEB miss.
    await user.type(screen.getByTestId("chatbot-helper-input"), "obscure thing?");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => {
      handler({ payload: {
        event: "chatbot_retrieving", query: "obscure", tool: "web_search",
      } });
    });
    act(() => { handler({ payload: { event: "chatbot_chunk", delta: "Nothing found." } }); });
    act(() => { handler({ payload: { event: "chatbot_done", resources: [] } }); });
    expect(screen.getByTestId("chatbot-helper-resources-empty").textContent)
      .toBe("The web search returned no results.");
    // Mixed turn (vault + web): wording covers both.
    await user.type(screen.getByTestId("chatbot-helper-input"), "again?");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => {
      handler({ payload: { event: "chatbot_retrieving", query: "v", tool: "search" } });
    });
    act(() => {
      handler({ payload: {
        event: "chatbot_retrieving", query: "w", tool: "web_search",
      } });
    });
    act(() => { handler({ payload: { event: "chatbot_chunk", delta: "Still nothing." } }); });
    act(() => { handler({ payload: { event: "chatbot_done", resources: [] } }); });
    const empties = screen.getAllByTestId("chatbot-helper-resources-empty");
    expect(empties[empties.length - 1].textContent)
      .toBe("No matching resources in your data or from the web.");
  });

  it("pins the answering run on the turn; a later rebind does NOT re-target old refs (#558)", async () => {
    // The chat window can hold messages about different runs. A ref
    // must resolve against the run THAT message was answered with, not
    // whatever the session is currently bound to. Pre-fix the click
    // passed the live `boundRun`, so switching runs mis-targeted (or,
    // post-restart with no bind yet, killed) every old ref.
    const user = userEvent.setup();
    const onOpenResource = vi.fn();
    const resolveResource = vi.fn(async (r, runId) => ({
      relPath: `1-facts/${runId}`,
      anchor: "emotion-2",
      label: `fact ${r.record_id} @ ${runId}`,
    }));
    const { handler } = await renderAndGetHandler({
      onOpenResource, resolveResource,
    });
    // Session bound to run-A; the answer is stamped run-A.
    act(() => {
      handler({ payload: { event: "chatbot_bound", run: "run-A" } });
    });
    await user.type(screen.getByTestId("chatbot-helper-input"), "what did I note?");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    const res1 = { index: 1, kind: "fact", record_id: "work:2" };
    act(() => {
      handler({
        payload: { event: "chatbot_done", resources: [res1], run: "run-A" },
      });
    });
    // Resolved against the stamped run, not just "the bound run".
    await waitFor(() =>
      expect(resolveResource).toHaveBeenCalledWith(res1, "run-A"));
    // The user switches the globally-selected run (a rebind → a fresh
    // session emits chatbot_bound for run-B).
    act(() => {
      handler({ payload: { event: "chatbot_bound", run: "run-B" } });
    });
    // Clicking the OLD turn's ref still opens run-A — its pinned run —
    // never the now-current run-B.
    await user.click(screen.getByTestId("chatbot-helper-resource-open-1"));
    expect(onOpenResource).toHaveBeenCalledWith(
      expect.objectContaining({ index: 1, relPath: "1-facts/run-A" }),
      "run-A",
    );
    expect(onOpenResource).not.toHaveBeenCalledWith(
      expect.anything(),
      "run-B",
    );
  });

  it("a finished job relabels the open turns, so a renumbered item shows its new number", async () => {
    // A reconsolidation can move an insight from 1 to 2 on its page.
    // The label comes from the page, so an open turn re-reads it when
    // the job ends (`runs-changed`), not on each progress tick.
    const user = userEvent.setup();
    let number = 1;
    const resolveResource = vi.fn(async (r, runId) => ({
      relPath: "insights", label: `Insight ${number} · Routine @ ${runId}`,
    }));
    const on = {};
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      on[evt] = fn;
      return () => {};
    });
    vi.mocked(invoke).mockImplementation(convoMock());
    render(<ChatbotHelper onOpenResource={vi.fn()} resolveResource={resolveResource} />);
    openChatPanel();
    await waitFor(() => expect(on["chatbot-event"]).toBeTruthy());
    await user.type(screen.getByTestId("chatbot-helper-input"), "what links my routines?");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => {
      on["chatbot-event"]({ payload: {
        event: "chatbot_done", run: "set:vault",
        resources: [{ index: 1, kind: "insight", record_id: "cross_domain:0" }],
      } });
    });
    const row = () => screen.getByTestId("chatbot-helper-resource-open-1").textContent;
    await waitFor(() => expect(row()).toContain("Insight 1"));
    number = 2;
    on["pipeline-progress"]?.({ payload: {} });
    await act(async () => { on["runs-changed"]({ payload: "job-1" }); });
    await waitFor(() => expect(row()).toContain("Insight 2"));
    expect(row()).toContain("@ set:vault");
  });

  it("renders the explicit empty state when the tool matched nothing", async () => {
    const user = userEvent.setup();
    const { handler } = await renderAndGetHandler();
    await user.type(screen.getByTestId("chatbot-helper-input"), "anything on X?");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => {
      handler({ payload: { event: "chatbot_retrieving", query: "X" } });
    });
    act(() => {
      handler({
        payload: {
          event: "chatbot_chunk",
          delta: "I don't have anything in your data about that.",
        },
      });
    });
    // Tool ran and matched nothing → resources is [].
    act(() => { handler({ payload: { event: "chatbot_done", resources: [] } }); });
    expect(screen.getByTestId("chatbot-helper-resources-empty").textContent)
      .toContain("No matching resources in your data.");
    expect(screen.queryByTestId("chatbot-helper-resources")).toBeNull();
  });

  it("renders NO resources block for a pure-conversation turn", async () => {
    // Refusal-coherence at the UI: a turn with no lookup (resources
    // null) shows neither a resources list nor the empty state — the
    // block reflects actual tool returns, not inline answer tokens.
    const user = userEvent.setup();
    const { handler } = await renderAndGetHandler();
    await user.type(screen.getByTestId("chatbot-helper-input"), "let's brainstorm");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => {
      handler({ payload: { event: "chatbot_chunk", delta: "Sure — here's a thought." } });
    });
    act(() => { handler({ payload: { event: "chatbot_done", resources: null } }); });
    expect(screen.getByTestId("chatbot-helper-a").textContent)
      .toContain("Sure — here's a thought.");
    expect(screen.queryByTestId("chatbot-helper-resources")).toBeNull();
    expect(screen.queryByTestId("chatbot-helper-resources-empty")).toBeNull();
  });

  it("renders the error state on chatbot_error", async () => {
    const user = userEvent.setup();
    const { handler } = await renderAndGetHandler();
    await user.type(screen.getByTestId("chatbot-helper-input"), "q");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => {
      handler({ payload: { event: "chatbot_error", message: "boom" } });
    });
    expect(screen.getByTestId("chatbot-helper-error").textContent).toContain("boom");
  });

  it("has no wipe/clear control — the session transcript is persistent", async () => {
    const user = userEvent.setup();
    const { handler } = await renderAndGetHandler();
    await user.type(screen.getByTestId("chatbot-helper-input"), "q1");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => { handler({ payload: { event: "chatbot_chunk", delta: "a1" } }); });
    act(() => { handler({ payload: { event: "chatbot_done", resources: null } }); });
    // No "new conversation" / clear affordance exists at all.
    expect(screen.queryByTestId("chatbot-helper-new")).toBeNull();
    // And the turn stays in the transcript (closing/reopening keeps it).
    fireEvent.click(screen.getByTestId("chatbot-helper-close"));
    openChatPanel();
    expect(screen.getByTestId("chatbot-helper-q").textContent).toBe("q1");
    expect(screen.getByTestId("chatbot-helper-a").textContent).toContain("a1");
  });
});

describe("citedRefsForHistory", () => {
  it("sends a hole where a bracket with no source took a number, so no source moves", () => {
    // On screen: [1] is the stray, B is [2], A is [3]. Compacting to
    // B, A would seat A at [2]; the empty entry makes the host seed
    // nothing from this answer instead.
    const a = { index: 1, kind: "fact", record_id: "a", fingerprint: "fpA" };
    const b = { index: 2, kind: "fact", record_id: "b", fingerprint: "fpB" };
    expect(citedRefsForHistory("Stray [99]. B [2]. A [1].", [a, b])).toEqual([
      {},
      { kind: "fact", record_id: "b", fingerprint: "fpB" },
      { kind: "fact", record_id: "a", fingerprint: "fpA" },
    ]);
  });
});

describe("renumberCitations", () => {
  // The model cites by retrieved-context-row position; the surfaced
  // subset is sparse ([1][3][7]). This is a pure relabel: both the
  // answer markers and the resource list go through one shared map,
  // first-appearance order, nothing dropped.
  it("renumbers sparse cited rows to 1..K in answer-appearance order", () => {
    const out = renumberCitations(
      "Per [7] and [3], also [7] again, and [13].",
      [{ index: 3 }, { index: 7 }, { index: 13 }],
    );
    // First appearance order: 7→1, 3→2, 13→3.
    expect(out.answer).toBe("Per [1] and [2], also [1] again, and [3].");
    expect(out.resources.map((r) => r.index)).toEqual([1, 2, 3]);
  });

  it("keeps >5 citations (no post-hoc drop)", () => {
    const idx = [2, 4, 6, 8, 10, 12, 14];
    const answer = idx.map((n) => `[${n}]`).join(" ");
    const out = renumberCitations(answer, idx.map((index) => ({ index })));
    expect(out.resources).toHaveLength(7);
    expect(out.resources.map((r) => r.index)).toEqual([1, 2, 3, 4, 5, 6, 7]);
    expect(out.answer).toBe("[1] [2] [3] [4] [5] [6] [7]");
  });

  it("preserves enriched fields and appends an uncited resource stably", () => {
    const out = renumberCitations(
      "Only [5] is cited.",
      [
        { index: 5, label: "fact · a", relPath: "1-facts/a", anchor: "x-1" },
        { index: 9, label: "entity · b", relPath: "2-entities/b", anchor: "" },
      ],
    );
    expect(out.answer).toBe("Only [1] is cited.");
    expect(out.resources).toEqual([
      { index: 1, label: "fact · a", relPath: "1-facts/a", anchor: "x-1" },
      { index: 2, label: "entity · b", relPath: "2-entities/b", anchor: "" },
    ]);
  });

  it("renumbers from the answer alone when no resources yet (mid-stream)", () => {
    // During streaming the resource list does not exist yet; the map
    // is built from the answer so the displayed number is already
    // contiguous and never flashes the raw context-row number.
    expect(renumberCitations("hello [2] world", [])).toEqual({
      answer: "hello [1] world", resources: [],
    });
    expect(renumberCitations("", null)).toEqual({ answer: "", resources: [] });
  });

  it("renumbers any closed [digits] token (looks-like-a-citation)", () => {
    // A closed [N] is unambiguously a citation token and is remapped
    // even with no resource row for it (a stray / out-of-range cite
    // the model emitted) — the ≤5/refusal discipline is the model's.
    const out = renumberCitations("cited [4], also [99].", [{ index: 4 }]);
    expect(out.answer).toBe("cited [1], also [2].");
    expect(out.resources.map((r) => r.index)).toEqual([1]);
  });

  // Streaming guard: a partial trailing citation must be withheld
  // (never flash the raw context-row number) until it resolves.
  it("withholds a lone trailing '[' until it resolves", () => {
    expect(renumberCitations("Per ", []).answer).toBe("Per ");
    expect(renumberCitations("Per [", []).answer).toBe("Per ");
  });

  it("withholds '[' + partial digits with no closing bracket", () => {
    expect(renumberCitations("Per [7", [{ index: 7 }]).answer).toBe("Per ");
    expect(renumberCitations("Per [13", []).answer).toBe("Per ");
  });

  it("emits the remapped citation once the bracket closes", () => {
    // The map is stable across the grow: 7 is the first distinct →
    // [1], regardless of how much streamed before/after.
    expect(renumberCitations("Per [7]", [{ index: 7 }]).answer)
      .toBe("Per [1]");
    expect(renumberCitations("A [9] and [4", [{ index: 9 }]).answer)
      .toBe("A [1] and ");
  });

  it("does NOT withhold a non-digit after '[' (not a citation)", () => {
    expect(renumberCitations("see arr[i", []).answer).toBe("see arr[i");
    expect(renumberCitations("note [TODO", []).answer).toBe("note [TODO");
  });

  it("does NOT withhold once the digit run exceeds 6 (not a citation)", () => {
    expect(renumberCitations("ref [1234567", []).answer).toBe("ref [1234567");
  });

  it("does NOT misread programming-syntax brackets as citations", () => {
    // ``arr[1]`` is code, not a citation — negative-lookbehind on the
    // opening ``[`` keeps it out of the citation pool (citations in
    // real prose are preceded by whitespace or punctuation, never by
    // another letter).
    expect(renumberCitations("see arr[1]", [{ index: 9 }]).answer)
      .toBe("see arr[1]");
    // Partial ``arr[1`` shouldn't be withheld either (would eat code).
    expect(renumberCitations("see arr[1", []).answer).toBe("see arr[1");
  });

  it("does NOT match non-digit bracket tokens ([TODO], [NASA])", () => {
    // Real prose tokens like [TODO], [NASA], [API] don't match the
    // ``\d+`` citation regex and pass through as literal text.
    expect(renumberCitations("note [TODO clean up]", []).answer)
      .toBe("note [TODO clean up]");
    expect(renumberCitations("ack [NASA] launch", []).answer)
      .toBe("ack [NASA] launch");
  });
});

describe("renderAnswerWithRefs — clickable in-body [N] (reuse, not parallel)", () => {
  it("a [N] with a matching resource becomes a button that fires onRef", () => {
    const r1 = { index: 1, kind: "fact", record_id: "w:1", relPath: "p" };
    const onRef = vi.fn();
    const parts = renderAnswerWithRefs(
      "Per [1] and [2] done.", [r1], onRef, "May 1",
    );
    render(<div data-testid="out">{parts}</div>);
    // textContent is byte-identical to the input (the token text is
    // still `[1]`), so the copied/visible answer reads the same.
    expect(screen.getByTestId("out").textContent).toBe(
      "Per [1] and [2] done.",
    );
    // [1] has a resource → clickable, carrying the date on its hover.
    const cite = screen.getByTestId("chatbot-helper-cite-1");
    expect(cite.tagName).toBe("BUTTON");
    expect(cite.getAttribute("title")).toContain("May 1");
    fireEvent.click(cite);
    expect(onRef).toHaveBeenCalledWith(r1);
    // [2] has no resource → inert text, no button.
    expect(screen.queryByTestId("chatbot-helper-cite-2")).toBeNull();
  });

  it("no resources / empty answer → plain text, no buttons", () => {
    render(<div data-testid="o2">{renderAnswerWithRefs("a [1] b", [])}</div>);
    expect(screen.getByTestId("o2").textContent).toBe("a [1] b");
    expect(screen.queryByTestId("chatbot-helper-cite-1")).toBeNull();
    expect(renderAnswerWithRefs("", null, vi.fn())).toEqual([]);
  });
});

describe("renderAnswerWithRefs — inexact-quote mark", () => {
  const passage = "Sleep and movement are the first to go";

  it("marks only the occurrence the engine flagged, keeping the text", () => {
    const r1 = {
      index: 1, kind: "chunk", record_id: "c:1",
      inexact_quotes: [{ at: 1, source: passage }],
    };
    render(
      <div data-testid="out">
        {renderAnswerWithRefs(
          '"sleep and movement are the first to go" [1]. Then '
            + '"movement and sleep are the last to go" [1].',
          [r1], vi.fn(), "May 1",
        )}
      </div>,
    );
    const [exact, inexact] = screen.getAllByTestId("chatbot-helper-cite-1");
    expect(exact.className).not.toContain("--inexact");
    expect(exact.getAttribute("title")).toBe("Open source · May 1");
    expect(inexact.className).toContain("chatbot-helper-cite--inexact");
    expect(inexact.getAttribute("title")).toContain("Inexact quote");
    expect(inexact.getAttribute("title")).toContain(passage);
    expect(inexact.getAttribute("title")).toContain("Open source · May 1");
    // The mark is CSS-only: the visible/copied text is unchanged.
    expect(inexact.textContent).toBe("[1]");
  });

  it("follows the renumbered index (the flag rides on the resource)", () => {
    const { answer, resources } = renumberCitations(
      '"words not in the source here" [7]',
      [{ index: 7, kind: "chunk", record_id: "c:7",
         inexact_quotes: [{ at: 0, source: "" }] }],
    );
    render(
      <div>{renderAnswerWithRefs(answer, resources, vi.fn())}</div>,
    );
    expect(screen.getByTestId("chatbot-helper-cite-1").className)
      .toContain("chatbot-helper-cite--inexact");
  });

  it("a turn saved without the field shows no mark", () => {
    render(
      <div>
        {renderAnswerWithRefs(
          '"any quote at all here" [1]',
          [{ index: 1, kind: "chunk", record_id: "c:1" }], vi.fn(),
        )}
      </div>,
    );
    expect(screen.getByTestId("chatbot-helper-cite-1").className)
      .not.toContain("--inexact");
  });

  it("the note says the quote is inexact and shows the passage", () => {
    const withSource = inexactQuoteNote({ at: 0, source: passage });
    expect(withSource).toContain("Inexact quote");
    expect(withSource).toContain(`“${passage}”`);
    expect(inexactQuoteNote({ at: 0, source: "" })).toBe(
      "Inexact quote: not word for word in the retrieved text.",
    );
  });
});

describe("runRefDate / prettyDate — date-only on references", () => {
  it("prettyDate is month-day, no time, current year dropped", () => {
    const yr = new Date().getFullYear();
    const d = prettyDate(`${yr}-05-17T09:00:00Z`);
    expect(d).toMatch(/May/);
    expect(d).not.toMatch(/\d:\d{2}/); // NO time
    expect(d).not.toMatch(new RegExp(`${yr}`)); // current year dropped
    expect(prettyDate(`${yr - 2}-05-17T09:00:00Z`)).toMatch(
      new RegExp(`${yr - 2}`),
    ); // older year kept
    expect(prettyDate("")).toBe("");
  });

  it("runRefDate maps a turn's run to its option date; '' when unknown", () => {
    const opts = [{ run_id: "r1", created_at: "2026-05-17T09:00:00Z" }];
    expect(runRefDate("r1", opts)).toBe(prettyDate("2026-05-17T09:00:00Z"));
    expect(runRefDate("nope", opts)).toBe("");
    expect(runRefDate(null, opts)).toBe("");
  });

  it("buildReplyCopyText appends the date to the source + each ref", () => {
    // The source label is the corpus subject only (no embedded date);
    // the date is appended client-side from the run's `created_at`.
    const txt = buildReplyCopyText(
      "Body [1]",
      [{ index: 1, kind: "fact", record_id: "w:1", label: "fact · w" }],
      "src",
      "May 1",
    );
    expect(txt).toContain("src · May 1");
    expect(txt).toContain("[1] fact · w · May 1");
  });

  it("buildReplyCopyText mirrors web provenance: web heading, no run source, no vault date on web rows", () => {
    const web = {
      index: 1, kind: "web", record_id: "https://x.example/p",
      url: "https://x.example/p", title: "Page",
    };
    const vault = {
      index: 2, kind: "fact", record_id: "w:1", label: "fact · w",
    };
    // All-web: web heading, run source line omitted, no date on the row.
    const allWeb = buildReplyCopyText("Body [1]", [web], "src", "May 1");
    expect(allWeb).toContain("Sources from the web");
    expect(allWeb).not.toContain("Resources from your data");
    expect(allWeb).not.toContain("src");
    expect(allWeb).toContain("[1] Page · x.example");
    expect(allWeb).not.toContain("May 1");
    // Mixed: neutral heading; date stays on vault rows only.
    const mixed = buildReplyCopyText("Body [1][2]", [web, vault], "src", "May 1");
    expect(mixed).toContain("Sources\n");
    expect(mixed).toContain("src · May 1");
    expect(mixed).toContain("[1] Page · x.example");
    expect(mixed).not.toContain("x.example · May 1");
    expect(mixed).toContain("[2] fact · w · May 1");
  });

  it("buildReplyCopyText labels a chat citation as '<conversation> · <message snippet> · <its date>'", () => {
    // A chat citation cites back to ONE message: the label is the
    // conversation's name as the picker shows it + a snippet of that
    // message, so two messages of the same convo aren't identical rows
    // (#1181). The date is the conversation's, not the run's (#1349).
    const chat = {
      index: 1, kind: "chat", record_id: "chat:2026-07-20T01-36-34Z@2",
      cid: "2026-07-20T01-36-34Z", title: "kq7d",
      preview: "User: who is Alice\nAssistant: your cousin",
    };
    const day = prettyDate("2026-07-20T01:36:34Z");
    const conv = (alias) => [{ id: "2026-07-20T01-36-34Z", alias, display_label: "Conversation 3", name: "x" }];
    expect(buildReplyCopyText("Body [1]", [chat], "src", "May 1", conv("")))
      .toContain(`[1] Conversation 3 · who is Alice · ${day}`);
    expect(buildReplyCopyText("Body [1]", [chat], "src", "May 1", conv("Alice notes")))
      .toContain(`[1] Conversation “Alice notes” · who is Alice · ${day}`);
    // A conversation the list doesn't hold still reads as one.
    expect(buildReplyCopyText("Body [1]", [chat], "src", "May 1", []))
      .toContain(`[1] Conversation · who is Alice · ${day}`);
  });
});

describe("ChatbotHelper — chat citation helpers", () => {
  it("chatSnippet shows the LAST user question, collapses + truncates", () => {
    expect(chatSnippet("User: who is Alice\nAssistant: your cousin"))
      .toBe("who is Alice");
    expect(chatSnippet("no role prefix here")).toBe("no role prefix here");
    // A consolidated turn carries several questions; show the last (the
    // one that was actually answered), not the earlier unanswered ones.
    expect(chatSnippet("User: first try\nUser: what I actually asked\nAssistant: x"))
      .toBe("what I actually asked");
    expect(chatSnippet("User: who won the cup\nUser: who won the cup\nAssistant: x"))
      .toBe("who won the cup");
    expect(chatSnippet("")).toBe("");
    const long = `User: ${"x".repeat(100)}`;
    expect(chatSnippet(long).endsWith("…")).toBe(true);
    expect(chatSnippet(long).length).toBeLessThanOrEqual(64);
  });

  it("chatTurnId reads turn_index, else parses @<turn> (ignoring #<chunk>)", () => {
    expect(chatTurnId({ turn_index: 5 })).toBe(5);
    expect(chatTurnId({ record_id: "chat:2026-07-20T01-36-34Z@3" })).toBe(3);
    expect(chatTurnId({ record_id: "chat:2026-07-20T01-36-34Z@3#1" })).toBe(3);
    expect(chatTurnId({ record_id: "nope" })).toBe(null);
  });
});

describe("ChatbotHelper — in-body [N] reuses the chip ref-click path", () => {
  it("clicking an in-body [N] opens the SAME resolved target + pinned run as the chip", async () => {
    const user = userEvent.setup();
    const onOpenResource = vi.fn();
    const resolveResource = vi.fn(async (r) => ({
      ...r, relPath: "1-facts/work", anchor: "emotion-2",
    }));
    const runs = [{
      run_id: "run-xyz", label: "notes.txt",
      store_path: "/s", bound: true,
      created_at: "2026-05-01T09:00:00Z", short_id: "ab3k",
    }];
    const { handler } = await renderAndGetHandler({
      onOpenResource,
      resolveResource,
      resolveRunName: () => "",
    });
    vi.mocked(invoke).mockImplementation(
      convoMock(async (cmd) =>
        cmd === "chatbot_list_runs" ? runs : undefined),
    );
    act(() => {
      handler({ payload: { event: "chatbot_bound", run: "run-xyz" } });
    });
    await user.type(screen.getByTestId("chatbot-helper-input"), "q?");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => { handler({ payload: { event: "chatbot_chunk", delta: "Per [1]" } }); });
    const res1 = { index: 1, kind: "fact", record_id: "work:2" };
    act(() => {
      handler({
        payload: {
          event: "chatbot_done", run: "run-xyz", resources: [res1],
        },
      });
    });
    // Resolved row carries the date-only (no time) of the cited source.
    await waitFor(() =>
      expect(
        screen.getByTestId("chatbot-helper-resource-date-1").textContent,
      ).toBe(prettyDate("2026-05-01T09:00:00Z")));
    expect(
      screen.getByTestId("chatbot-helper-resource-date-1").textContent,
    ).not.toMatch(/\d:\d{2}/);
    // Click the in-body [1] (not the chip): same resolved target +
    // same pinned run as the chip path — one shared handler.
    await user.click(screen.getByTestId("chatbot-helper-cite-1"));
    expect(onOpenResource).toHaveBeenCalledWith(
      expect.objectContaining({
        index: 1, relPath: "1-facts/work", anchor: "emotion-2",
      }),
      "run-xyz",
    );
    const inBodyCall = onOpenResource.mock.calls.at(-1);
    onOpenResource.mockClear();
    await user.click(screen.getByTestId("chatbot-helper-resource-open-1"));
    // Chip click === in-body click (same resource object + run).
    expect(onOpenResource.mock.calls.at(-1)).toEqual(inBodyCall);
  });
});

describe("ChatbotHelper — transcript persistence across window destroy", () => {
  // The window (and its WKWebView) is destroyed on Cmd/Ctrl+W and
  // rebuilt fresh on reopen — a brand-new component mount, not a
  // close/open of the panel. These tests model that as a full
  // unmount→remount and assert the conversation is reloaded from the
  // persisted store rather than wiped.

  it("rehydrates the saved transcript on a fresh mount (destroy→reopen)", async () => {
    const saved = [
      {
        id: 1,
        q: "my name is alex",
        a: "Nice to meet you, Alex.",
        status: "done",
        retrieving: false,
        retrievingQuery: "",
        resources: null,
      },
    ];
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(
      convoMock(async (cmd) =>
        cmd === "chatbot_load_transcript" ? saved : undefined,
      ),
    );
    render(<ChatbotHelper />);
    openChatPanel();
    await waitFor(() =>
      expect(screen.getByTestId("chatbot-helper-q").textContent).toBe(
        "my name is alex",
      ),
    );
    expect(screen.getByTestId("chatbot-helper-a").textContent).toContain(
      "Nice to meet you, Alex.",
    );
  });

  it("restored refs resolve + click against the turn's pinned run with ZERO new queries / no rebind (#558)", async () => {
    // The exact #558 symptom in wiring form: after a restart the
    // session has NOT re-bound (no chatbot_bound event) and no new
    // query is sent. Pre-fix, restored refs resolved/clicked against
    // the null live bind → dead until a new answer incidentally
    // repopulated it. Post-fix the turn carries its own run_id, so
    // resolution + click work immediately, standalone.
    const onOpenResource = vi.fn();
    const resolveResource = vi.fn(async (r, runId) => ({
      relPath: `1-facts/${runId}`,
      anchor: "emotion-2",
      label: `fact ${r.record_id} @ ${runId}`,
    }));
    const saved = {
      open: true,
      turns: [
        {
          id: 1,
          q: "what did I note?",
          a: "Per [1]",
          status: "done",
          retrieving: false,
          retrievingQuery: "",
          runId: "run-A",
          resources: [{ index: 1, kind: "fact", record_id: "work:2" }],
        },
      ],
    };
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(
      convoMock(async (cmd) =>
        cmd === "chatbot_load_transcript" ? saved : undefined,
      ),
    );
    const user = userEvent.setup();
    render(
      <ChatbotHelper
        onOpenResource={onOpenResource}
        resolveResource={resolveResource}
      />,
    );
    openChatPanel();
    // Re-resolved against the turn's OWN pinned run — no chatbot_bound
    // was ever emitted, no query sent.
    await waitFor(() =>
      expect(resolveResource).toHaveBeenCalledWith(
        expect.objectContaining({ record_id: "work:2" }),
        "run-A",
      ),
    );
    // No new query went to the sidecar.
    expect(
      vi.mocked(invoke).mock.calls.some((c) => c[0] === "chatbot"),
    ).toBe(false);
    await user.click(screen.getByTestId("chatbot-helper-resource-open-1"));
    expect(onOpenResource).toHaveBeenCalledWith(
      expect.objectContaining({ relPath: "1-facts/run-A" }),
      "run-A",
    );
  });

  it("two restored turns about different runs each resolve to their OWN pinned run (#558 multi-run)", async () => {
    const onOpenResource = vi.fn();
    const resolveResource = vi.fn(async (r, runId) => ({
      relPath: `1-facts/${runId}`,
      anchor: "a",
      label: `${r.record_id} @ ${runId}`,
    }));
    const saved = {
      open: true,
      turns: [
        {
          id: 1, q: "about run A", a: "Per [1]", status: "done",
          retrieving: false, retrievingQuery: "", runId: "run-A",
          resources: [{ index: 1, kind: "fact", record_id: "a:1" }],
        },
        {
          id: 2, q: "about run B", a: "Per [1]", status: "done",
          retrieving: false, retrievingQuery: "", runId: "run-B",
          resources: [{ index: 1, kind: "fact", record_id: "b:1" }],
        },
      ],
    };
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(
      convoMock(async (cmd) =>
        cmd === "chatbot_load_transcript" ? saved : undefined,
      ),
    );
    const user = userEvent.setup();
    render(
      <ChatbotHelper
        onOpenResource={onOpenResource}
        resolveResource={resolveResource}
      />,
    );
    openChatPanel();
    await waitFor(() =>
      expect(resolveResource).toHaveBeenCalledWith(
        expect.objectContaining({ record_id: "a:1" }), "run-A"));
    await waitFor(() =>
      expect(resolveResource).toHaveBeenCalledWith(
        expect.objectContaining({ record_id: "b:1" }), "run-B"));
    const opens = screen.getAllByTestId("chatbot-helper-resource-open-1");
    await user.click(opens[0]);
    await user.click(opens[1]);
    expect(onOpenResource).toHaveBeenCalledWith(
      expect.objectContaining({ relPath: "1-facts/run-A" }), "run-A");
    expect(onOpenResource).toHaveBeenCalledWith(
      expect.objectContaining({ relPath: "1-facts/run-B" }), "run-B");
  });

  it("a turn interrupted mid-generation RESUMES on reopen and completes under its own question (req 1)", async () => {
    // Window closed mid-answer → the turn was persisted `streaming`
    // with only a stale partial. On reopen it must NOT freeze as a
    // truncated answer — it must resume against the warm sidecar and
    // complete, threaded to its question.
    const saved = {
      open: true,
      turns: [
        {
          id: 1,
          q: "tell me a story",
          a: "Once upon a ti",
          status: "streaming",
          retrieving: false,
          retrievingQuery: "",
          resources: null,
        },
      ],
    };
    let handler = null;
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      if (evt === "chatbot-event") handler = fn;
      return () => {};
    });
    vi.mocked(invoke).mockImplementation(
      convoMock(async (cmd) =>
        cmd === "chatbot_load_transcript" ? saved : undefined,
      ),
    );
    render(<ChatbotHelper />);
    // The interrupted query is re-issued to the sidecar (no prior
    // turns → empty history), the stale partial discarded.
    await waitFor(() =>
      expect(lastInvokeArgs("chatbot")).toEqual({
        convoTurnId: expect.any(Number),
        query: "tell me a story",
        history: [],
      }),
    );
    await waitFor(() => expect(handler).toBeTruthy());
    // It's in-flight again (not frozen): completing it threads the
    // full answer under THE SAME (only) turn.
    act(() => {
      handler({ payload: { event: "chatbot_chunk", delta: "Here is the complete story." } });
    });
    act(() => { handler({ payload: { event: "chatbot_done", resources: null } }); });
    const as = screen.getAllByTestId("chatbot-helper-a");
    expect(as).toHaveLength(1);
    expect(as[0].textContent).toContain("Here is the complete story.");
    // Stale partial discarded — not concatenated in front of the
    // resumed answer.
    expect(as[0].textContent).not.toContain("Once upon a ti");
  });

  it("a still-running pre-close generation cannot concatenate onto the resumed turn (round-4 reviewer regression)", async () => {
    // The window was closed mid-gen and the user reopens BEFORE the
    // un-cancelled gen-N finishes. gen-N's tail and the resumed
    // gen-N+1 both carry the same client queryId, so the listener
    // guard alone cannot separate them. The fix cancels gen-N first
    // and holds the guard disarmed across the cancel; only after the
    // kill+respawn resolves is it armed for the re-issue. Assert: a
    // stale event during that window is DROPPED, the final answer is
    // the re-issued answer only (no concatenation), one terminal done.
    const saved = {
      open: true,
      turns: [
        { id: 1, q: "name three colors", a: "Red, gr", status: "streaming",
          retrieving: false, retrievingQuery: "", resources: null },
      ],
    };
    let handler = null;
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      if (evt === "chatbot-event") handler = fn;
      return () => {};
    });
    let releaseCancel;
    const cancelGate = new Promise((r) => { releaseCancel = r; });
    vi.mocked(invoke).mockImplementation(
      convoMock(async (cmd) => {
        if (cmd === "chatbot_load_transcript") return saved;
        if (cmd === "chatbot_cancel") return cancelGate; // gen-N "still killing"
        return undefined;
      }),
    );
    render(<ChatbotHelper />);
    await waitFor(() => expect(handler).toBeTruthy());
    // chatbot_cancel issued, NOT yet resolved → guard still disarmed.
    await waitFor(() =>
      expect(
        vi.mocked(invoke).mock.calls.some((c) => c[0] === "chatbot_cancel"),
      ).toBe(true),
    );
    // gen-N's stale tail arrives now (the exact reviewer scenario):
    // must be dropped, not appended.
    act(() => {
      handler({ payload: { event: "chatbot_chunk", delta: "STALE-N-TAIL" } });
      handler({ payload: { event: "chatbot_done", resources: null } });
    });
    // Resolve the cancel → re-arm + the resumed re-issue fires.
    await act(async () => { releaseCancel(); });
    await waitFor(() =>
      expect(
        vi.mocked(invoke).mock.calls.some((c) => c[0] === "chatbot"),
      ).toBe(true),
    );
    // Resumed gen-N+1 streams cleanly.
    act(() => {
      handler({ payload: { event: "chatbot_chunk", delta: "Red, blue, ochre." } });
      handler({ payload: { event: "chatbot_done", resources: null } });
    });
    const as = screen.getAllByTestId("chatbot-helper-a");
    expect(as).toHaveLength(1);
    expect(as[0].textContent).toContain("Red, blue, ochre.");
    // No concatenation of the stale gen-N tail or the stale partial.
    expect(as[0].textContent).not.toContain("STALE-N-TAIL");
    expect(as[0].textContent).not.toContain("Red, gr");
  });

  it("turn_id fence: a stale lower-turn_id event cannot duplicate the resumed turn (round-6 greeting-twice regression)", async () => {
    // The binding-gate defect: on a fast close→reopen the original
    // greeting generation can still emit; with a queryId-only,
    // generation-blind guard its tail rendered as a SECOND identical
    // greeting. The `chatbot` command now returns a process-global
    // monotonic turn_id; the resume pins it and the listener drops any
    // event whose turn_id differs. A stale pre-respawn event carries a
    // LOWER id and is structurally rejected — exactly once, by id.
    const saved = {
      open: true,
      turns: [
        { id: 1, q: "hi", a: "Hey! Good to s", status: "streaming",
          retrieving: false, retrievingQuery: "", resources: null },
      ],
    };
    let handler = null;
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      if (evt === "chatbot-event") handler = fn;
      return () => {};
    });
    vi.mocked(invoke).mockImplementation(
      convoMock(async (cmd) => {
        if (cmd === "chatbot_load_transcript") return saved;
        if (cmd === "chatbot_cancel") return undefined;
        if (cmd === "chatbot") return 7; // resumed generation's turn_id
        return undefined;
      }),
    );
    render(<ChatbotHelper />);
    await waitFor(() => expect(handler).toBeTruthy());
    // Wait until the resume's re-issue resolved and pinned turn_id=7
    // (the chatbot mock returned 7).
    await waitFor(() =>
      expect(
        vi.mocked(invoke).mock.calls.some((c) => c[0] === "chatbot"),
      ).toBe(true),
    );
    await act(async () => {}); // flush the .then that pins expected=7
    // The ORIGINAL greeting generation (pre-respawn, turn_id=1) is
    // still draining — it must NOT render a second greeting.
    act(() => {
      handler({ payload: { event: "chatbot_chunk", delta: "Hey! Good to see you. Anything on your mind, or just checking in?", turn_id: 1 } });
      handler({ payload: { event: "chatbot_done", resources: null, turn_id: 1 } });
    });
    // The resumed generation (turn_id=7) is the only one that lands.
    act(() => {
      handler({ payload: { event: "chatbot_chunk", delta: "Hey, good to see you again!", turn_id: 7 } });
      handler({ payload: { event: "chatbot_done", resources: null, turn_id: 7 } });
    });
    const as = screen.getAllByTestId("chatbot-helper-a");
    expect(as).toHaveLength(1);
    expect(as[0].textContent).toContain("Hey, good to see you again!");
    // The stale turn_id=1 greeting was dropped — it appears ZERO times,
    // so the greeting is not rendered twice.
    expect(as[0].textContent).not.toContain("just checking in?");
  });

  // Last { open, turns } passed to chatbot_save_conversation (#565 —
  // one transcript per conversation dir).
  function lastSavedState() {
    const calls = vi
      .mocked(invoke)
      .mock.calls.filter((c) => c[0] === "chatbot_save_conversation");
    return calls.length ? calls[calls.length - 1][1].state : null;
  }

  it("persists the transcript once a turn settles (done)", async () => {
    const user = userEvent.setup();
    const { handler } = await renderAndGetHandler();
    await user.type(screen.getByTestId("chatbot-helper-input"), "q1");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => { handler({ payload: { event: "chatbot_chunk", delta: "a1" } }); });
    await act(async () => {
      handler({ payload: { event: "chatbot_done", resources: null } });
    });
    const persisted = lastSavedState().turns;
    expect(persisted).toHaveLength(1);
    expect(persisted[0]).toMatchObject({ q: "q1", a: "a1", status: "done" });
  });

  it("records on each turn whether its source was picked by hand", async () => {
    const user = userEvent.setup();
    const { handler } = await renderAndGetHandler();
    const input = screen.getByTestId("chatbot-helper-input");
    await user.type(input, "q1");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    await act(async () => {
      handler({ payload: { event: "chatbot_done", resources: null, run: "file:file-a.md", selection: "default" } });
    });
    await user.type(input, "q2");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    await act(async () => {
      handler({ payload: { event: "chatbot_done", resources: null, run: "file:file-a.md", selection: "user" } });
    });
    expect(lastSavedState().turns.map((t) => [t.runId, t.runPicked])).toEqual([
      ["file:file-a.md", false],
      ["file:file-a.md", true],
    ]);
  });

  it("persists the pending user message immediately on send, before the answer (req 1)", async () => {
    const user = userEvent.setup();
    await renderAndGetHandler();
    await user.type(screen.getByTestId("chatbot-helper-input"), "who am i?");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    // No chatbot_done yet — the answer is still pending. The user's
    // message must already be on disk (as a streaming turn) so a
    // window close right now doesn't lose it.
    const state = lastSavedState();
    expect(state.turns).toHaveLength(1);
    expect(state.turns[0]).toMatchObject({
      q: "who am i?",
      status: "streaming",
    });
  });

  it("an in-flight turn rehydrates threaded to ITS question, not after the prior answer (req 1)", async () => {
    const saved = {
      open: true,
      turns: [
        { id: 1, q: "first q", a: "first answer", status: "done",
          retrieving: false, retrievingQuery: "", resources: null },
        { id: 2, q: "second q", a: "partial sec", status: "streaming",
          retrieving: false, retrievingQuery: "", resources: null },
      ],
    };
    let handler = null;
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      if (evt === "chatbot-event") handler = fn;
      return () => {};
    });
    vi.mocked(invoke).mockImplementation(
      convoMock(async (cmd) =>
        cmd === "chatbot_load_transcript" ? saved : undefined,
      ),
    );
    render(<ChatbotHelper />);
    await waitFor(() =>
      expect(screen.getAllByTestId("chatbot-helper-q")).toHaveLength(2),
    );
    expect(
      screen.getAllByTestId("chatbot-helper-q").map((n) => n.textContent),
    ).toEqual(["first q", "second q"]);
    // The interrupted 2nd turn is RESUMED — re-issued with the prior
    // turn as history, NOT frozen with its stale "partial sec".
    await waitFor(() =>
      expect(lastInvokeArgs("chatbot")).toEqual({
        convoTurnId: expect.any(Number),
        query: "second q",
        history: [
          { role: "user", content: "first q" },
          { role: "assistant", content: "first answer" },
        ],
      }),
    );
    await waitFor(() => expect(handler).toBeTruthy());
    act(() => {
      handler({ payload: { event: "chatbot_chunk", delta: "the resumed full answer" } });
    });
    act(() => { handler({ payload: { event: "chatbot_done", resources: null } }); });
    const as = screen.getAllByTestId("chatbot-helper-a").map((n) => n.textContent);
    // Completed answer threads under the 2nd turn; the 1st answer is
    // untouched — never concatenated, never reordered, stale partial
    // discarded.
    expect(as[0]).toContain("first answer");
    expect(as[0]).not.toContain("the resumed full answer");
    expect(as[0]).not.toContain("partial sec");
    expect(as[1]).toContain("the resumed full answer");
    expect(as[1]).not.toContain("partial sec");
  });

  it("a resumed turn's history carries the prior answer's citations in on-screen order", async () => {
    const saved = {
      open: true,
      turns: [
        { id: 1, q: "what changed?", a: "Prices fell [5]. Earlier you switched [2].",
          status: "done", retrieving: false, retrievingQuery: "", runId: "set:vault",
          resources: [
            { index: 2, kind: "fact", record_id: "finance:1", fingerprint: "fpJune" },
            { index: 5, kind: "fact", record_id: "finance:2", fingerprint: "fpNov" },
          ] },
        { id: 2, q: "tell me more about [1]", a: "partial", status: "streaming",
          retrieving: false, retrievingQuery: "", resources: null },
      ],
    };
    vi.mocked(listen).mockImplementation(async () => () => {});
    vi.mocked(invoke).mockImplementation(
      convoMock(async (cmd) =>
        cmd === "chatbot_load_transcript" ? saved : undefined,
      ),
    );
    render(<ChatbotHelper />);
    await waitFor(() =>
      expect(lastInvokeArgs("chatbot")?.query).toBe("tell me more about [1]"),
    );
    expect(lastInvokeArgs("chatbot").history[1].cited_refs).toEqual([
      { kind: "fact", record_id: "finance:2", fingerprint: "fpNov" },
      { kind: "fact", record_id: "finance:1", fingerprint: "fpJune" },
    ]);
  });

  it("restores the chat panel OPEN when it was open before close (req 2)", async () => {
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(
      convoMock(async (cmd) =>
        cmd === "chatbot_load_transcript"
          ? { open: true, turns: [] }
          : undefined,
      ),
    );
    render(<ChatbotHelper />);
    // No pill click — the panel must come up open on its own.
    await waitFor(() =>
      expect(screen.getByTestId("chatbot-helper-panel")).toBeTruthy(),
    );
    expect(screen.queryByTestId("chatbot-helper-pill")).toBeNull();
  });

  it("stays collapsed when it was closed before (req 2)", async () => {
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(
      convoMock(async (cmd) =>
        cmd === "chatbot_load_transcript"
          ? { open: false, turns: [] }
          : undefined,
      ),
    );
    render(<ChatbotHelper />);
    await act(async () => {});
    expect(screen.getByTestId("chatbot-helper-pill")).toBeTruthy();
    expect(screen.queryByTestId("chatbot-helper-panel")).toBeNull();
  });

  it("persists the panel open state when the user opens it (req 2)", async () => {
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(convoMock());
    render(<ChatbotHelper />);
    await act(async () => {});
    openChatPanel();
    await waitFor(() => expect(lastSavedState()).toBeTruthy());
    expect(lastSavedState().open).toBe(true);
  });

  it("a failed load does NOT persist an empty transcript over a good file", async () => {
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(
      convoMock(async (cmd) => {
        if (cmd === "chatbot_load_transcript")
          throw new Error("backend down");
        return undefined;
      }),
    );
    render(<ChatbotHelper />);
    openChatPanel();
    // Give the rejected load + any effects a tick to flush.
    await act(async () => {});
    expect(
      vi
        .mocked(invoke)
        .mock.calls.some((c) => c[0] === "chatbot_save_conversation"),
    ).toBe(false);
  });
});

describe("ChatbotHelper — 'Thinking…' indicator is sidecar-event-driven", () => {
  // The indicator is driven solely by the per-turn `chatbot_thinking`
  // event, which the sidecar emits at the start of EVERY turn (the
  // decision turn is always buffered). Shown for ALL responses
  // regardless of reasoning. It is never UI-inferred, so absent the
  // event nothing renders (defensive for old/future sidecars).

  it("shows 'Thinking…' on a chatbot_thinking event, cleared by the first chunk", async () => {
    const { handler } = await renderAndGetHandler();
    const user = userEvent.setup();
    await user.type(screen.getByTestId("chatbot-helper-input"), "q");
    await user.click(screen.getByTestId("chatbot-helper-send"));

    // Every turn: the sidecar announces the buffered gap.
    act(() => {
      handler({ payload: { event: "chatbot_thinking" } });
    });
    const thinking = screen.getByTestId("chatbot-helper-thinking");
    expect(thinking.textContent).toContain("Thinking…");
    expect(screen.queryByTestId("chatbot-helper-a")).toBeNull();

    // First content delta ends the gap → indicator gone, answer shows.
    act(() => {
      handler({ payload: { event: "chatbot_chunk", delta: "Hi" } });
    });
    expect(screen.queryByTestId("chatbot-helper-thinking")).toBeNull();
    expect(screen.getByTestId("chatbot-helper-a").textContent).toBe("Hi▌");
  });

  it("renders nothing until the event arrives (purely event-driven, never UI-inferred)", async () => {
    const { handler } = await renderAndGetHandler();
    const user = userEvent.setup();
    // Send → the turn is briefly in-flight with no content. The
    // indicator is NOT UI-inferred from that state: it appears only
    // once the sidecar's chatbot_thinking event arrives, then clears
    // on the first chunk. (The sidecar emits the event for every turn;
    // this pins that the UI never fabricates it on its own.)
    await user.type(screen.getByTestId("chatbot-helper-input"), "q");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    expect(screen.queryByTestId("chatbot-helper-thinking")).toBeNull();
    act(() => {
      handler({ payload: { event: "chatbot_thinking" } });
    });
    expect(screen.getByTestId("chatbot-helper-thinking")).toBeTruthy();
    act(() => {
      handler({ payload: { event: "chatbot_chunk", delta: "answer" } });
    });
    expect(screen.queryByTestId("chatbot-helper-thinking")).toBeNull();
    expect(screen.getByTestId("chatbot-helper-a").textContent).toBe("answer▌");
  });

  it("clears 'Thinking…' when retrieval starts instead of a chunk", async () => {
    const { handler } = await renderAndGetHandler();
    const user = userEvent.setup();
    await user.type(screen.getByTestId("chatbot-helper-input"), "q");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => {
      handler({ payload: { event: "chatbot_thinking" } });
    });
    expect(screen.getByTestId("chatbot-helper-thinking")).toBeTruthy();
    act(() => {
      handler({ payload: { event: "chatbot_retrieving", query: "x" } });
    });
    expect(screen.queryByTestId("chatbot-helper-thinking")).toBeNull();
    expect(screen.getByTestId("chatbot-helper-retrieving")).toBeTruthy();
  });
});

describe("labelForRun — the single source of the run label", () => {
  const opts = [
    { run_id: "run-A", label: "journal.txt — May 16, 01:14" },
    { run_id: "run-B", label: "work.txt — May 16, 14:11" },
  ];
  const resolveRunName = (id) =>
    id === "run-A" ? "my-journal" : id === "run-B" ? "" : "";

  it("in-list run with a name → 'label · name' (the selector's exact string)", () => {
    expect(labelForRun("run-A", opts, resolveRunName)).toBe(
      "journal.txt — May 16, 01:14 · my-journal",
    );
  });
  it("in-list run with no name → just the label", () => {
    expect(labelForRun("run-B", opts, resolveRunName)).toBe(
      "work.txt — May 16, 14:11",
    );
  });
  it("run not in the list → resolved name, else the raw id (no-list degradation)", () => {
    expect(labelForRun("run-X", opts, (id) => (id === "run-X" ? "old" : "")))
      .toBe("old");
    expect(labelForRun("run-X", opts, () => "")).toBe("run-X");
    expect(labelForRun("run-X", [], () => "")).toBe("run-X");
  });
  it("no run → '' (caller omits the label)", () => {
    expect(labelForRun(null, opts, resolveRunName)).toBe("");
    expect(labelForRun(undefined, opts, resolveRunName)).toBe("");
  });
});

describe("ChatbotHelper — per-message copy button (wiring)", () => {
  // Drive clicks with fireEvent (not userEvent) here: userEvent.setup()
  // installs its OWN navigator.clipboard stub, which would detach this
  // spy. The copy path is a plain onClick → navigator.clipboard.
  let writeText;
  beforeEach(() => {
    writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", {
      value: { writeText },
      configurable: true,
    });
  });

  it("copy lives ONLY on the reply, and copies THAT reply's own text", async () => {
    const saved = {
      open: true,
      turns: [
        {
          id: 1, q: "first question",
          a: "first answer.", status: "done",
          retrieving: false, retrievingQuery: "", resources: null,
        },
        {
          id: 2, q: "second question",
          a: "second answer.", status: "done",
          retrieving: false, retrievingQuery: "", resources: null,
        },
      ],
    };
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(
      convoMock(async (cmd) =>
        cmd === "chatbot_load_transcript" ? saved : undefined,
      ),
    );
    render(<ChatbotHelper />);
    openChatPanel();
    await screen.findByText("second question");

    // No copy button on the user's own messages — only on replies.
    expect(screen.queryAllByTestId("chatbot-helper-copy-q")).toHaveLength(0);
    const aCopies = screen.getAllByTestId("chatbot-helper-copy-a");
    expect(aCopies).toHaveLength(2);
    // Each reply's copy → that turn's OWN answer.
    fireEvent.click(aCopies[1]);
    expect(writeText).toHaveBeenLastCalledWith("second answer.");
    fireEvent.click(aCopies[0]);
    expect(writeText).toHaveBeenLastCalledWith("first answer.");
  });

  it("a grounded reply copies the renumbered answer WITH its references + source", async () => {
    const rows = [
      { run_id: "run-A", label: "journal.txt — May 16, 01:14",
        store_path: "/s/a", bound: false },
    ];
    const resolveRunName = (id) => (id === "run-A" ? "my-journal" : "");
    const saved = {
      open: true,
      turns: [
        {
          id: 1, q: "q", a: "See [7] and [3].", status: "done",
          retrieving: false, retrievingQuery: "", runId: "run-A",
          resources: [
            { index: 7, kind: "fact", record_id: "x:1",
              label: "fact · work · raise" },
            { index: 3, kind: "entity", record_id: "e:2",
              label: "entity · people · Sam" },
          ],
        },
      ],
    };
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(
      convoMock(async (cmd) =>
        cmd === "chatbot_load_transcript"
          ? saved
          : cmd === "chatbot_list_runs"
            ? rows
            : undefined,
      ),
    );
    render(<ChatbotHelper resolveRunName={resolveRunName} />);
    openChatPanel();
    await screen.findByTestId("chatbot-helper-copy-a");
    fireEvent.click(screen.getByTestId("chatbot-helper-copy-a"));
    // Sparse [7]/[3] renumber to [1]/[2] in first-appearance order;
    // the copied text carries the SAME markers AND the reference
    // list (so the markers stay meaningful) plus this turn's source
    // label.
    expect(writeText).toHaveBeenLastCalledWith(
      "See [1] and [2].\n\n" +
        "Resources from your data\n" +
        "journal.txt — May 16, 01:14 · my-journal\n" +
        "[1] fact · work · raise\n" +
        "[2] entity · people · Sam",
    );
  });

  it("a non-grounded reply copies just the answer (no references section)", async () => {
    const saved = {
      open: true,
      turns: [
        {
          id: 1, q: "hi", a: "Just chatting, no lookup.",
          status: "done", retrieving: false, retrievingQuery: "",
          resources: null,
        },
      ],
    };
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(
      convoMock(async (cmd) =>
        cmd === "chatbot_load_transcript" ? saved : undefined,
      ),
    );
    render(<ChatbotHelper />);
    openChatPanel();
    await screen.findByTestId("chatbot-helper-copy-a");
    fireEvent.click(screen.getByTestId("chatbot-helper-copy-a"));
    expect(writeText).toHaveBeenLastCalledWith("Just chatting, no lookup.");
  });

  it("the copy button sits at the very bottom — AFTER the references — when grounded", async () => {
    const saved = {
      open: true,
      turns: [
        {
          id: 1, q: "q", a: "Per [1].", status: "done",
          retrieving: false, retrievingQuery: "", runId: "run-A",
          resources: [{ index: 1, kind: "fact", record_id: "x:1" }],
        },
      ],
    };
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(
      convoMock(async (cmd) =>
        cmd === "chatbot_load_transcript" ? saved : undefined,
      ),
    );
    render(<ChatbotHelper />);
    openChatPanel();
    const copyBtn = await screen.findByTestId("chatbot-helper-copy-a");
    const resources = screen.getByTestId("chatbot-helper-resources");
    // DOM order within the turn: resources block precedes the copy.
    expect(
      resources.compareDocumentPosition(copyBtn) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
  });

});

describe("ChatbotHelper — resources block labeled with the turn's own source (wiring)", () => {
  it("two turns from different sources each show their OWN selector-matching source label", async () => {
    const rows = [
      { run_id: "run-A", label: "journal.txt — May 16, 01:14",
        store_path: "/s/a", bound: false },
      { run_id: "run-B", label: "work.txt — May 16, 14:11",
        store_path: "/s/b", bound: false },
    ];
    const resolveRunName = (id) =>
      id === "run-A" ? "my-journal" : id === "run-B" ? "cp9y" : "";
    const saved = {
      open: true,
      turns: [
        {
          id: 1, q: "about A", a: "Per [1]",
          status: "done", retrieving: false, retrievingQuery: "",
          runId: "run-A",
          resources: [{ index: 1, kind: "fact", record_id: "a:1" }],
        },
        {
          id: 2, q: "about B", a: "Per [1]",
          status: "done", retrieving: false, retrievingQuery: "",
          runId: "run-B",
          resources: [{ index: 1, kind: "fact", record_id: "b:1" }],
        },
      ],
    };
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(
      convoMock(async (cmd) =>
        cmd === "chatbot_load_transcript"
          ? saved
          : cmd === "chatbot_list_runs"
            ? rows
            : undefined,
      ),
    );
    render(<ChatbotHelper resolveRunName={resolveRunName} />);
    openChatPanel();
    await screen.findByText("about B");

    const labels = await waitFor(() => {
      const els = screen.getAllByTestId("chatbot-helper-refs-source");
      expect(els).toHaveLength(2);
      return els;
    });
    // Each block names its OWN source, by the exact string the
    // "talking about" selector uses for that run — and they differ.
    expect(labels[0].textContent).toBe("journal.txt — May 16, 01:14 · my-journal");
    expect(labels[1].textContent).toBe("work.txt — May 16, 14:11 · cp9y");
    // The shared run dropdown lists the same source strings (one
    // labelForRun, so a message's source can't drift from the picker).
    fireEvent.click(screen.getByTestId("chatbot-helper-runtoggle"));
    const menu = screen.getByTestId("chatbot-helper-runmenu");
    expect(menu.textContent).toContain("journal.txt — May 16, 01:14 · my-journal");
    expect(menu.textContent).toContain("work.txt — May 16, 14:11 · cp9y");
  });

  it("a legacy turn with no pinned run shows the resources but no source label", async () => {
    const saved = {
      open: true,
      turns: [
        {
          id: 1, q: "legacy", a: "Per [1]", status: "done",
          retrieving: false, retrievingQuery: "",
          resources: [{ index: 1, kind: "fact", record_id: "x:1" }],
        },
      ],
    };
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(
      convoMock(async (cmd) =>
        cmd === "chatbot_load_transcript" ? saved : undefined,
      ),
    );
    render(<ChatbotHelper resolveRunName={() => ""} />);
    openChatPanel();
    await screen.findByTestId("chatbot-helper-resources");
    expect(screen.queryByTestId("chatbot-helper-refs-source")).toBeNull();
  });
});

describe("ChatbotHelper — conversation/thread picker (#565)", () => {
  // Two conversations + a per-id transcript map. Wiring-guard only:
  // proves the picker drives the #565 commands and reuses the app's
  // one confirm modal. Real render/restart/delete acceptance is the
  // packaged WebKit .app, never jsdom.
  // #568: identity is the immutable ISO-Z prefix (`id`/`created`);
  // `label` is free-text (renamable); `name` is the current dir.
  // Model A (#574): the dir IS `<iso>-<short_id>` (the perma-id is the
  // name); a human name is the cosmetic `alias`. The picker titles a
  // row with `alias || short_id`.
  const C1 = {
    id: "2026-05-01T10-00-00Z",
    created: "2026-05-01T10-00-00Z",
    label: "conversation-1",
    name: "2026-05-01T10-00-00Z-qx7m",
    short_id: "qx7m",
    alias: "conversation-1",
  };
  const C2 = {
    id: "2026-05-02T11-00-00Z",
    created: "2026-05-02T11-00-00Z",
    label: "conversation-2",
    name: "2026-05-02T11-00-00Z-k4tp",
    short_id: "k4tp",
    alias: "conversation-2",
  };

  function multiConvoInvoke(transcripts, list = [C2, C1]) {
    return async (cmd, args) => {
      if (cmd === "chatbot_list_conversations") return list;
      if (cmd === "chatbot_load_conversation")
        return transcripts[args.id] || { open: true, turns: [] };
      return undefined;
    };
  }

  it("renders the picker under the talking-about runbar, most-recent active", async () => {
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(multiConvoInvoke({}));
    render(<ChatbotHelper />);
    openChatPanel();
    const toggle = await screen.findByTestId(
      "chatbot-helper-threadtoggle",
    );
    // Active = the newest conversation (C2), zero persisted pointer.
    // Toggle shows the human label + the LAST-ACTIVITY date (no
    // verbose creation timestamp, not the raw ISO dir name).
    expect(toggle.textContent).toContain(C2.label);
    expect(toggle.textContent).toContain(convoLastDate(C2));
    expect(toggle.textContent).not.toContain(C2.name);
    // The thread bar sits AFTER the talking-about runbar in the DOM.
    const panel = screen.getByTestId("chatbot-helper-panel");
    const runbar = panel.querySelector(".chatbot-helper-runbar");
    const threadbar = panel.querySelector(".chatbot-helper-threadbar");
    expect(
      runbar.compareDocumentPosition(threadbar) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    // The menu lists the conversations newest-first, each row with a
    // red-X delete control.
    fireEvent.click(toggle);
    const menu = await screen.findByTestId("chatbot-helper-threadmenu");
    expect(menu.firstChild).toBe(
      screen.getByTestId(`chatbot-helper-threadrow-${C2.id}`),
    );
    expect(
      screen.getByTestId(`chatbot-helper-threaddel-${C1.id}`),
    ).toBeTruthy();
    expect(
      screen.getByTestId(`chatbot-helper-threaddel-${C2.id}`),
    ).toBeTruthy();
  });

  it("renders an unrenamed conversation's date client-side in local tz, not the UTC creation date baked into display_label (#984)", async () => {
    // The sibling of the run-label skew: `derive_display_label` used to
    // bake `Conversation N · <Mon Day>` from the UTC ISO prefix. For a
    // NYC (UTC−4) user a convo created 02:00 UTC is the PREVIOUS local
    // day, so the picker disagreed with the client-rendered local date.
    // Now `display_label` is the ordinal only and the date rides on the
    // client-side `convoLastDate` (local).
    const unrenamed = {
      id: "2026-05-16T02-00-00Z",
      created: "2026-05-16T02-00-00Z",
      label: "ab3k",
      name: "2026-05-16T02-00-00Z-ab3k",
      short_id: "ab3k",
      alias: "", // unrenamed → title falls back to display_label
      display_label: "Conversation 1", // ordinal only, no baked date
      last_ts: null, // no turns yet → date falls back to creation
    };
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(
      multiConvoInvoke({}, [unrenamed]),
    );
    render(<ChatbotHelper />);
    openChatPanel();
    const toggle = await screen.findByTestId("chatbot-helper-threadtoggle");
    // Ordinal title, no embedded server date.
    expect(toggle.textContent).toContain("Conversation 1");
    // The date is the LOCAL-tz render of the creation instant (02:00 UTC
    // → 10:00 PM the PREVIOUS day in NYC), NOT the UTC "May 16" the old
    // display_label baked in.
    expect(toggle.textContent).toContain(convoLastDate(unrenamed));
    expect(toggle.textContent).toContain("May 15, 10:00 PM");
    expect(toggle.textContent).not.toContain("May 16");
  });

  it("re-fetches the (activity-ordered) list every time the picker opens", async () => {
    // The reported bug: ordering is recomputed server-side at list
    // time, but the popover showed the stale mount-time order — a
    // just-used thread never floated to the top. Opening the picker
    // must re-query so the live order is reflected.
    let order = [C1, C2]; // mount-time order
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(async (cmd) => {
      if (cmd === "chatbot_list_conversations") return order;
      if (cmd === "chatbot_load_conversation")
        return { open: true, turns: [] };
      return undefined;
    });
    render(<ChatbotHelper />);
    openChatPanel();
    const toggle = await screen.findByTestId(
      "chatbot-helper-threadtoggle",
    );
    const listCalls = () =>
      vi
        .mocked(invoke)
        .mock.calls.filter((c) => c[0] === "chatbot_list_conversations")
        .length;
    const atMount = listCalls();
    // Server now reports a different order (C2 became most-active).
    order = [C2, C1];
    fireEvent.click(toggle); // open
    await waitFor(() => expect(listCalls()).toBeGreaterThan(atMount));
    // The popover reflects the FRESH order, not the mount snapshot:
    // first row is now C2.
    await waitFor(() => {
      const rows = screen
        .getByTestId("chatbot-helper-threadmenu")
        .querySelectorAll('[data-testid^="chatbot-helper-threadrow-"]');
      expect(rows[0].getAttribute("data-testid")).toBe(
        `chatbot-helper-threadrow-${C2.id}`,
      );
    });
  });

  it("a label read that lands after a switch never patches the other conversation's turn of the same id", async () => {
    // Turn ids restart in every conversation. A job ending starts a
    // relabel of conversation 2's turn 1; the user switches to
    // conversation 1, whose turn 1 resolves; the late read for 2 must
    // not replace 1's citation (label, and the anchor a click follows).
    const turn = (rid) => ({
      id: 1, q: "q", a: "Per [1]", status: "done", retrieving: false,
      retrievingQuery: "", runId: "set:vault",
      resources: [{ index: 1, kind: "insight", record_id: rid }],
    });
    vi.mocked(invoke).mockImplementation(multiConvoInvoke({
      [C1.id]: { open: true, turns: [turn("c1:1")] },
      [C2.id]: { open: true, turns: [turn("c2:1")] },
    }));
    const on = {};
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      on[evt] = fn;
      return () => {};
    });
    let hold = false;
    let release;
    const resolveResource = vi.fn((r) => {
      const res = { relPath: `p/${r.record_id}`, anchor: r.record_id, label: `label ${r.record_id}` };
      if (hold && r.record_id === "c2:1") {
        return new Promise((ok) => { release = () => ok(res); });
      }
      return Promise.resolve(res);
    });
    const onOpenResource = vi.fn();
    render(<ChatbotHelper resolveResource={resolveResource} onOpenResource={onOpenResource} />);
    openChatPanel();
    const row = () => screen.getByTestId("chatbot-helper-resource-open-1").textContent;
    await waitFor(() => expect(row()).toContain("label c2:1"));
    hold = true;
    await act(async () => { on["runs-changed"]({ payload: "job-1" }); });
    expect(release).toBeTypeOf("function");
    fireEvent.click(await screen.findByTestId("chatbot-helper-threadtoggle"));
    fireEvent.click(screen.getByText(C1.label));
    await waitFor(() => expect(row()).toContain("label c1:1"));
    await act(async () => { release(); });
    expect(row()).toContain("label c1:1");
    fireEvent.click(screen.getByTestId("chatbot-helper-resource-open-1"));
    expect(onOpenResource).toHaveBeenCalledWith(
      expect.objectContaining({ record_id: "c1:1", anchor: "c1:1" }), "set:vault");
  });

  it("no label read that lands while the next conversation loads saves the old transcript under the new id", async () => {
    // Switching points saves at the new conversation before its
    // transcript arrives. A label read for the old conversation landing
    // in that window (started before the switch or during it) must not
    // change the shown turns, or the persistence effect would write the
    // old transcript into the new conversation.
    const turn = (rid) => ({
      id: 1, q: "q", a: "Per [1]", status: "done", retrieving: false,
      retrievingQuery: "", runId: "set:vault",
      resources: [{ index: 1, kind: "insight", record_id: rid }],
    });
    let releaseLoad;
    vi.mocked(invoke).mockImplementation(async (cmd, args) => {
      if (cmd === "chatbot_list_conversations") return [C2, C1];
      if (cmd === "chatbot_load_conversation") {
        if (args.id === C2.id) return { open: true, turns: [turn("c2:1")] };
        return new Promise((ok) => {
          releaseLoad = () => ok({ open: true, turns: [turn("c1:1")] });
        });
      }
      return undefined;
    });
    const on = {};
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      on[evt] = fn;
      return () => {};
    });
    let hold = false;
    const releases = [];
    const resolveResource = vi.fn((r) => {
      const res = { relPath: `p/${r.record_id}`, anchor: r.record_id, label: `label ${r.record_id} v${releases.length}` };
      if (hold) return new Promise((ok) => { releases.push(() => ok(res)); });
      return Promise.resolve(res);
    });
    render(<ChatbotHelper resolveResource={resolveResource} onOpenResource={vi.fn()} />);
    openChatPanel();
    const row = () => screen.getByTestId("chatbot-helper-resource-open-1").textContent;
    await waitFor(() => expect(row()).toContain("label c2:1"));
    hold = true;
    await act(async () => { on["runs-changed"]({ payload: "job-1" }); });
    fireEvent.click(await screen.findByTestId("chatbot-helper-threadtoggle"));
    fireEvent.click(screen.getByText(C1.label));
    await waitFor(() => expect(releaseLoad).toBeTypeOf("function"));
    await act(async () => { on["runs-changed"]({ payload: "job-2" }); });
    expect(releases.length).toBe(2);
    await act(async () => { releases.forEach((r) => r()); });
    const savedTo = (id) => vi.mocked(invoke).mock.calls.filter(
      (c) => c[0] === "chatbot_save_conversation" && c[1].id === id);
    expect(savedTo(C1.id).filter((c) => JSON.stringify(c[1].state).includes("c2:1"))).toEqual([]);
    hold = false;
    await act(async () => { releaseLoad(); });
    await waitFor(() => expect(row()).toContain("label c1:1"));
    expect(savedTo(C1.id).filter((c) => JSON.stringify(c[1].state).includes("c2:1"))).toEqual([]);
  });

  it("a job ending after the next transcript loads but before it renders relabels nothing", async () => {
    // Between the load landing and the next render, the relabel callback
    // still holds the old conversation's turns. Its results must not land
    // on the new conversation's turn of the same id.
    const turn = (rid) => ({
      id: 1, q: "q", a: "Per [1]", status: "done", retrieving: false,
      retrievingQuery: "", runId: "set:vault",
      resources: [{ index: 1, kind: "insight", record_id: rid }],
    });
    const on = {};
    vi.mocked(invoke).mockImplementation((cmd, args) => {
      if (cmd === "chatbot_list_conversations") return Promise.resolve([C2, C1]);
      if (cmd === "chatbot_load_conversation") {
        const p = Promise.resolve({ open: true, turns: [turn(args.id === C2.id ? "c2:1" : "c1:1")] });
        if (args.id === C1.id) {
          // Queued behind the component's own handler for this load:
          // runs right after the transcript is applied, before React renders.
          p.then(() => Promise.resolve().then(() => on["runs-changed"]({ payload: "job-1" })));
        }
        return p;
      }
      return Promise.resolve(undefined);
    });
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      on[evt] = fn;
      return () => {};
    });
    let hold = false;
    const releases = [];
    const resolveResource = vi.fn((r) => {
      const res = { relPath: `p/${r.record_id}`, anchor: r.record_id, label: `label ${r.record_id}` };
      if (hold && r.record_id === "c2:1") return new Promise((ok) => { releases.push(() => ok(res)); });
      return Promise.resolve(res);
    });
    const onOpenResource = vi.fn();
    render(<ChatbotHelper resolveResource={resolveResource} onOpenResource={onOpenResource} />);
    openChatPanel();
    const row = () => screen.getByTestId("chatbot-helper-resource-open-1").textContent;
    await waitFor(() => expect(row()).toContain("label c2:1"));
    hold = true;
    fireEvent.click(await screen.findByTestId("chatbot-helper-threadtoggle"));
    fireEvent.click(screen.getByText(C1.label));
    await waitFor(() => expect(row()).toContain("label c1:1"));
    expect(releases.length).toBe(1);
    await act(async () => { releases.forEach((r) => r()); });
    expect(row()).toContain("label c1:1");
    fireEvent.click(screen.getByTestId("chatbot-helper-resource-open-1"));
    expect(onOpenResource).toHaveBeenCalledWith(
      expect.objectContaining({ record_id: "c1:1" }), "set:vault");
  });

  it("switching loads that conversation and re-scopes the active conversation", async () => {
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(
      multiConvoInvoke({
        [C1.id]: {
          open: true,
          turns: [
            {
              id: 1,
              q: "older thread q",
              a: "older thread a",
              status: "done",
              retrieving: false,
              retrievingQuery: "",
              runId: "run-old",
              resources: null,
            },
          ],
        },
      }),
    );
    render(<ChatbotHelper />);
    openChatPanel();
    fireEvent.click(
      await screen.findByTestId("chatbot-helper-threadtoggle"),
    );
    fireEvent.click(screen.getByText(C1.label));
    await waitFor(() =>
      expect(screen.getByTestId("chatbot-helper-q").textContent).toBe(
        "older thread q",
      ),
    );
    // Telemetry/binding re-scoped to the switched-into thread, with the
    // gate-1 Q1 default = its most-recent turn's pinned run.
    expect(lastInvokeArgs("chatbot_set_active_conversation")).toEqual({
      id: C1.id,
      runId: "run-old",
      // The turn predates the record of how its source was chosen, so it
      // may have been a hand pick: restored as one.
      runPicked: true,
    });
  });

  it("switching into a conversation whose source was never picked by hand restores it as the default", async () => {
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(
      multiConvoInvoke({
        [C1.id]: {
          open: true,
          turns: [
            { id: 1, q: "older thread q", a: "a", status: "done", runId: "file:file-a.md", runPicked: false },
          ],
        },
      }),
    );
    render(<ChatbotHelper />);
    openChatPanel();
    fireEvent.click(
      await screen.findByTestId("chatbot-helper-threadtoggle"),
    );
    fireEvent.click(screen.getByText(C1.label));
    await waitFor(() =>
      expect(lastInvokeArgs("chatbot_set_active_conversation")).toEqual({
        id: C1.id,
        runId: "file:file-a.md",
        runPicked: false,
      }),
    );
  });

  it("a conversation last answered unpicked before the vault had a source reopens on the default", async () => {
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(
      multiConvoInvoke({
        [C1.id]: {
          open: true,
          turns: [
            { id: 1, q: "older q", a: "a", status: "done", runId: "file:file-a.md" },
            { id: 2, q: "before any file", a: "a", status: "done", runId: null, runPicked: false },
          ],
        },
      }),
    );
    render(<ChatbotHelper />);
    openChatPanel();
    fireEvent.click(
      await screen.findByTestId("chatbot-helper-threadtoggle"),
    );
    fireEvent.click(screen.getByText(C1.label));
    await waitFor(() =>
      expect(lastInvokeArgs("chatbot_set_active_conversation")).toEqual({
        id: C1.id,
        runId: null,
        runPicked: false,
      }),
    );
  });

  it("'+ New' is visible without opening the picker and one click starts a fresh active thread", async () => {
    // A freshly created conversation has no alias yet — it's named by
    // its 4-letter perma-id (Model A), which is what the picker shows.
    const NEW = {
      id: "2026-05-03T12-00-00Z",
      created: "2026-05-03T12-00-00Z",
      label: "wp3k",
      name: "2026-05-03T12-00-00Z-wp3k",
      short_id: "wp3k",
      alias: "",
    };
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(async (cmd) => {
      if (cmd === "chatbot_list_conversations") return [C2, C1];
      if (cmd === "chatbot_load_conversation")
        return {
          open: true,
          turns: [
            { id: 1, q: "prior", a: "prior a", status: "done",
              retrieving: false, retrievingQuery: "", resources: null },
          ],
        };
      if (cmd === "chatbot_new_conversation") return NEW;
      return undefined;
    });
    render(<ChatbotHelper />);
    openChatPanel();
    await waitFor(() =>
      expect(screen.getByTestId("chatbot-helper-q").textContent).toBe(
        "prior",
      ),
    );
    // Reachable with the picker closed: a real button in the
    // Conversation bar, named for what it does.
    expect(screen.queryByTestId("chatbot-helper-threadmenu")).toBeNull();
    const newBtn = screen.getByRole("button", { name: "New conversation" });
    expect(newBtn).toBe(screen.getByTestId("chatbot-helper-threadnew"));
    expect(
      screen.getByTestId("chatbot-helper-threadbar").contains(newBtn),
    ).toBe(true);
    expect(newBtn.disabled).toBe(false);
    // One click, no dropdown step.
    fireEvent.click(newBtn);
    await waitFor(() =>
      expect(
        vi
          .mocked(invoke)
          .mock.calls.filter((c) => c[0] === "chatbot_new_conversation"),
      ).toHaveLength(1),
    );
    // Fresh thread is active + empty; the prior turn is gone from view
    // (not destroyed — it stays its own selectable conversation).
    await waitFor(() =>
      expect(screen.queryByTestId("chatbot-helper-q")).toBeNull(),
    );
    expect(
      screen.getByTestId("chatbot-helper-threadtoggle").textContent,
    ).toContain(NEW.label);
  });

  it("'+ New' holds a pending create: a repeat click and a send are refused, then controls recover", async () => {
    const NEW = {
      id: "2026-05-03T12-00-00Z",
      created: "2026-05-03T12-00-00Z",
      label: "wp3k",
      name: "2026-05-03T12-00-00Z-wp3k",
      short_id: "wp3k",
      alias: "",
    };
    let resolveCreate;
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(async (cmd, args) => {
      if (cmd === "chatbot_new_conversation")
        return new Promise((r) => { resolveCreate = r; });
      if (cmd === "chatbot") return 1;
      return multiConvoInvoke({
        [C2.id]: {
          open: true,
          turns: [{ id: 1, q: "prior", a: "prior a", status: "done",
            retrieving: false, retrievingQuery: "", resources: null }],
        },
      })(cmd, args);
    });
    const callsOf = (cmd) =>
      vi.mocked(invoke).mock.calls.filter((c) => c[0] === cmd);
    render(<ChatbotHelper />);
    openChatPanel();
    await waitFor(() =>
      expect(screen.getByTestId("chatbot-helper-q").textContent).toBe("prior"),
    );
    const input = screen.getByTestId("chatbot-helper-input");
    fireEvent.change(input, { target: { value: "for the new thread" } });
    const newBtn = screen.getByTestId("chatbot-helper-threadnew");
    await waitFor(() => expect(newBtn.disabled).toBe(false));

    // Two clicks before React re-renders: only the synchronous guard can
    // stop the second one.
    act(() => {
      newBtn.click();
      newBtn.click();
    });
    expect(callsOf("chatbot_new_conversation")).toHaveLength(1);
    // While the create is pending, the thread-changing controls wait.
    expect(screen.getByTestId("chatbot-helper-threadnew").disabled).toBe(true);
    expect(screen.getByTestId("chatbot-helper-send").disabled).toBe(true);
    expect(screen.getByTestId("chatbot-helper-threadtoggle").disabled).toBe(true);
    // Enter in the composer goes through the same send path: refused.
    fireEvent.keyDown(input, { key: "Enter" });
    expect(callsOf("chatbot")).toHaveLength(0);
    // The old thread's turn is still shown untouched.
    expect(screen.getByTestId("chatbot-helper-q").textContent).toBe("prior");

    await act(async () => {
      resolveCreate(NEW);
    });
    // Exactly one conversation was minted and it is active and empty;
    // the draft the user typed is kept for it.
    expect(callsOf("chatbot_new_conversation")).toHaveLength(1);
    expect(
      screen.getByTestId("chatbot-helper-threadtoggle").textContent,
    ).toContain(NEW.label);
    expect(screen.queryByTestId("chatbot-helper-q")).toBeNull();
    expect(input.value).toBe("for the new thread");
    // Controls recover, and a send now starts the turn in the new thread
    // with no history from the old one.
    expect(screen.getByTestId("chatbot-helper-threadnew").disabled).toBe(false);
    expect(screen.getByTestId("chatbot-helper-threadtoggle").disabled).toBe(false);
    const send = screen.getByTestId("chatbot-helper-send");
    expect(send.disabled).toBe(false);
    fireEvent.click(send);
    await waitFor(() => expect(callsOf("chatbot")).toHaveLength(1));
    expect(lastInvokeArgs("chatbot").history).toEqual([]);
    expect(screen.getByTestId("chatbot-helper-q").textContent).toBe(
      "for the new thread",
    );
  });

  it("a switch with its load pending holds '+ New' off; shown turns, bind and saves stay on one id", async () => {
    const NEW = {
      id: "2026-05-03T12-00-00Z",
      created: "2026-05-03T12-00-00Z",
      label: "wp3k",
      name: "2026-05-03T12-00-00Z-wp3k",
      short_id: "wp3k",
      alias: "",
    };
    const turn = (q) => ({ id: 1, q, a: `${q} a`, status: "done",
      retrieving: false, retrievingQuery: "", resources: null });
    let resolveC1Load;
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(async (cmd, args) => {
      if (cmd === "chatbot_list_conversations") return [C2, C1];
      if (cmd === "chatbot_load_conversation") {
        if (args.id === C1.id)
          return new Promise((r) => { resolveC1Load = r; });
        return { open: true, turns: [turn("c2 q")] };
      }
      if (cmd === "chatbot_new_conversation") return NEW;
      return undefined;
    });
    const callsOf = (cmd) =>
      vi.mocked(invoke).mock.calls.filter((c) => c[0] === cmd);
    // Every save writes turns that belong to the id it saves under.
    const ownerOf = { "c2 q": C2.id, "c1 q": C1.id };
    const expectSavesAgree = () => {
      for (const [, { id, state }] of callsOf("chatbot_save_conversation")) {
        for (const t of state.turns) expect(id).toBe(ownerOf[t.q]);
      }
    };
    render(<ChatbotHelper />);
    openChatPanel();
    await waitFor(() =>
      expect(screen.getByTestId("chatbot-helper-q").textContent).toBe("c2 q"),
    );
    const newBtn = screen.getByTestId("chatbot-helper-threadnew");
    await waitFor(() => expect(newBtn.disabled).toBe(false));

    // Start switching to C1 and click New in the same tick, before the
    // re-render that disables it.
    fireEvent.click(screen.getByTestId("chatbot-helper-threadtoggle"));
    const c1Row = screen.getByText(C1.label);
    act(() => {
      c1Row.click();
      newBtn.click();
    });
    expect(callsOf("chatbot_new_conversation")).toHaveLength(0);
    expect(newBtn.disabled).toBe(true);
    expect(screen.getByTestId("chatbot-helper-threadtoggle").disabled).toBe(true);

    await act(async () => {
      resolveC1Load({ open: true, turns: [turn("c1 q")] });
    });
    // C1 is what's shown, named, bound and saved.
    expect(screen.getByTestId("chatbot-helper-q").textContent).toBe("c1 q");
    expect(
      screen.getByTestId("chatbot-helper-threadtoggle").textContent,
    ).toContain(C1.label);
    expect(lastInvokeArgs("chatbot_set_active_conversation").id).toBe(C1.id);
    expectSavesAgree();

    // With the switch settled, New works and the old turns stay with C1.
    await waitFor(() => expect(newBtn.disabled).toBe(false));
    fireEvent.click(newBtn);
    await waitFor(() =>
      expect(
        screen.getByTestId("chatbot-helper-threadtoggle").textContent,
      ).toContain(NEW.label),
    );
    expect(callsOf("chatbot_new_conversation")).toHaveLength(1);
    expect(screen.queryByTestId("chatbot-helper-q")).toBeNull();
    expectSavesAgree();
  });

  it("a chat citation clicked while '+ New' is pending does not switch threads", async () => {
    const NEW = {
      id: "2026-05-03T12-00-00Z",
      created: "2026-05-03T12-00-00Z",
      label: "wp3k",
      name: "2026-05-03T12-00-00Z-wp3k",
      short_id: "wp3k",
      alias: "",
    };
    const CITED = "2026-07-20T01-36-34Z";
    let resolveCreate;
    const { handler } = await renderAndGetHandler();
    vi.mocked(invoke).mockImplementation(convoMock(async (cmd) => {
      if (cmd === "chatbot_new_conversation")
        return new Promise((r) => { resolveCreate = r; });
      return undefined;
    }));
    const user = userEvent.setup();
    await user.type(screen.getByTestId("chatbot-helper-input"), "recall?");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => { handler({ payload: { event: "chatbot_chunk", delta: "see [1]" } }); });
    act(() => {
      handler({ payload: { event: "chatbot_done", resources: [{
        index: 1, kind: "chat", record_id: `chat:${CITED}@2`, cid: CITED,
        title: "cli-chat-3", turn_index: 2, preview: "User: q\nAssistant: a",
      }] } });
    });
    const newBtn = screen.getByTestId("chatbot-helper-threadnew");
    await waitFor(() => expect(newBtn.disabled).toBe(false));

    fireEvent.click(newBtn);
    fireEvent.click(screen.getByTestId("chatbot-helper-resource-open-1"));
    const loadedCited = () =>
      vi.mocked(invoke).mock.calls.some(
        (c) => c[0] === "chatbot_load_conversation" && c[1]?.id === CITED,
      );
    expect(loadedCited()).toBe(false);

    await act(async () => {
      resolveCreate(NEW);
    });
    expect(
      screen.getByTestId("chatbot-helper-threadtoggle").textContent,
    ).toContain(NEW.label);
    expect(screen.queryByTestId("chatbot-helper-q")).toBeNull();
    expect(loadedCited()).toBe(false);
    const saves = vi.mocked(invoke).mock.calls.filter(
      (c) => c[0] === "chatbot_save_conversation",
    );
    expect(saves[saves.length - 1][1]).toMatchObject({
      id: NEW.id,
      state: { turns: [] },
    });
  });

  it("'+ New' waits for the startup load and rebind, so neither can land over the new thread", async () => {
    let resolveLoad;
    let resolveBind;
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(async (cmd) => {
      if (cmd === "chatbot_list_conversations") return [C2, C1];
      if (cmd === "chatbot_load_conversation")
        return new Promise((r) => { resolveLoad = r; });
      if (cmd === "chatbot_set_active_conversation")
        return new Promise((r) => { resolveBind = r; });
      return undefined;
    });
    render(<ChatbotHelper />);
    openChatPanel();
    await waitFor(() => expect(resolveLoad).toBeTypeOf("function"));
    const newBtn = screen.getByTestId("chatbot-helper-threadnew");
    expect(newBtn.disabled).toBe(true);
    await act(async () => {
      resolveLoad({ open: true, turns: [] });
    });
    // Load applied, rebind still pending: still held.
    await waitFor(() => expect(resolveBind).toBeTypeOf("function"));
    expect(newBtn.disabled).toBe(true);
    await act(async () => {
      resolveBind();
    });
    await waitFor(() => expect(newBtn.disabled).toBe(false));
  });

  it("'+ New' is usable after a failed startup load", async () => {
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(async (cmd) => {
      if (cmd === "chatbot_list_conversations") throw new Error("boom");
      return undefined;
    });
    render(<ChatbotHelper />);
    openChatPanel();
    await waitFor(() =>
      expect(screen.getByTestId("chatbot-helper-threadnew").disabled).toBe(
        false,
      ),
    );
  });

  it("'+ New' is disabled while a reply streams and re-enables after", async () => {
    const user = userEvent.setup();
    const { handler } = await renderAndGetHandler();
    const newBtn = screen.getByTestId("chatbot-helper-threadnew");
    expect(newBtn.disabled).toBe(false);
    await user.type(screen.getByTestId("chatbot-helper-input"), "q");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    expect(screen.getByTestId("chatbot-helper-threadnew").disabled).toBe(true);
    act(() => {
      handler({ payload: { event: "chatbot_done" } });
    });
    await waitFor(() =>
      expect(screen.getByTestId("chatbot-helper-threadnew").disabled).toBe(
        false,
      ),
    );
  });

  it("'+ New' keeps its place in the bar at the panel's narrowest width", async () => {
    // jsdom does no layout: it cannot measure widths, overflow, or
    // whether pixels are clipped. What it CAN check is the structure and
    // the cascaded CSS that decides who gives up space: the button is a
    // direct flex child of the bar (outside the picker, so the picker's
    // overflow can't hide it), it refuses to shrink or wrap, and the
    // picker beside it is allowed to shrink. Real-pixel acceptance is
    // the running app.
    const css = readFileSync(join(__dirname, "App.css"), "utf8");
    const style = document.createElement("style");
    style.textContent = css;
    document.head.appendChild(style);
    try {
      vi.mocked(listen).mockResolvedValue(() => {});
      vi.mocked(invoke).mockImplementation(multiConvoInvoke({}));
      // 300px = the panel's CSS min-width.
      render(<ChatbotHelper panelWidth={300} />);
      openChatPanel();
      const panel = screen.getByTestId("chatbot-helper-panel");
      expect(panel.style.width).toBe("300px");
      const bar = screen.getByTestId("chatbot-helper-threadbar");
      const newBtn = await screen.findByRole("button", {
        name: "New conversation",
      });
      expect(newBtn.parentElement).toBe(bar);
      const picker = bar.querySelector(".chatbot-helper-mdpicker");
      expect(
        picker.compareDocumentPosition(newBtn) &
          Node.DOCUMENT_POSITION_FOLLOWING,
      ).toBeTruthy();
      const btnStyle = getComputedStyle(newBtn);
      expect(btnStyle.flexShrink).toBe("0");
      expect(btnStyle.whiteSpace).toBe("nowrap");
      expect(getComputedStyle(bar).display).toBe("flex");
      const pickerStyle = getComputedStyle(picker);
      expect(pickerStyle.minWidth).toBe("0px");
      expect(pickerStyle.flexShrink).toBe("1");
    } finally {
      style.remove();
    }
  });

  it("red X routes through the app's ONE confirm modal, then deletes", async () => {
    const confirmCalls = [];
    // Stand-in for App's threaded confirm trigger (the real single
    // ConfirmDialog). Capturing it IS the no-duplicate-modal guard:
    // the panel must not render its own modal.
    const requestConfirm = vi.fn((opts) => confirmCalls.push(opts));
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(async (cmd) => {
      if (cmd === "chatbot_list_conversations") return [C2, C1];
      if (cmd === "chatbot_load_conversation")
        return { open: true, turns: [] };
      if (cmd === "chatbot_delete_conversation") return C1; // fallback
      return undefined;
    });
    render(<ChatbotHelper requestConfirm={requestConfirm} />);
    openChatPanel();
    fireEvent.click(
      await screen.findByTestId("chatbot-helper-threadtoggle"),
    );
    fireEvent.click(
      screen.getByTestId(`chatbot-helper-threaddel-${C2.id}`),
    );
    // No new modal built; the existing trigger was invoked with a
    // Delete/Cancel-shaped payload.
    expect(requestConfirm).toHaveBeenCalledTimes(1);
    expect(confirmCalls[0]).toMatchObject({
      title: "Delete conversation?",
      confirmLabel: "Yes, delete",
    });
    // Message identifies the conversation by its human label + the
    // last-activity date (not the raw ISO dir name).
    expect(confirmCalls[0].message).toContain(C2.label);
    expect(confirmCalls[0].message).toContain(convoLastDate(C2));
    // Nothing deleted until the user confirms (Cancel = no-op path).
    expect(
      vi
        .mocked(invoke)
        .mock.calls.some((c) => c[0] === "chatbot_delete_conversation"),
    ).toBe(false);
    // Confirm → backend deletes the dir + returns the fallback thread.
    await act(async () => {
      await confirmCalls[0].onConfirm();
    });
    expect(lastInvokeArgs("chatbot_delete_conversation")).toEqual({
      id: C2.id,
    });
  });

  it("a confirmed delete holds '+ New' off through delete, list and fallback open, then New works", async () => {
    const NEW = {
      id: "2026-05-03T12-00-00Z",
      created: "2026-05-03T12-00-00Z",
      label: "wp3k",
      name: "2026-05-03T12-00-00Z-wp3k",
      short_id: "wp3k",
      alias: "",
    };
    const confirmCalls = [];
    const requestConfirm = vi.fn((opts) => confirmCalls.push(opts));
    let resolveDelete;
    let resolveList = null;
    let deleted = false;
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(async (cmd, args) => {
      if (cmd === "chatbot_list_conversations") {
        if (!deleted) return [C2, C1];
        return new Promise((r) => { resolveList = r; });
      }
      if (cmd === "chatbot_load_conversation")
        return { open: true, turns: [{ id: 1, q: `${args.id} q`, a: "a",
          status: "done", retrieving: false, retrievingQuery: "",
          resources: null }] };
      if (cmd === "chatbot_delete_conversation") {
        deleted = true;
        return new Promise((r) => { resolveDelete = r; });
      }
      if (cmd === "chatbot_new_conversation") return NEW;
      return undefined;
    });
    const callsOf = (cmd) =>
      vi.mocked(invoke).mock.calls.filter((c) => c[0] === cmd);
    render(<ChatbotHelper requestConfirm={requestConfirm} />);
    openChatPanel();
    const newBtn = screen.getByTestId("chatbot-helper-threadnew");
    await waitFor(() => expect(newBtn.disabled).toBe(false));
    fireEvent.click(screen.getByTestId("chatbot-helper-threadtoggle"));
    fireEvent.click(screen.getByTestId(`chatbot-helper-threaddel-${C2.id}`));

    // Confirm, then click New in the same tick. No modal is rendered
    // here: the lock alone has to hold New off (the real dialog can be
    // dismissed while the delete runs).
    let confirmDone;
    act(() => {
      confirmDone = confirmCalls[0].onConfirm();
      newBtn.click();
    });
    expect(callsOf("chatbot_delete_conversation")).toHaveLength(1);
    expect(callsOf("chatbot_new_conversation")).toHaveLength(0);
    expect(newBtn.disabled).toBe(true);

    // Delete settles; the list refresh is still pending: still held.
    await act(async () => {
      resolveDelete(C1);
    });
    await waitFor(() => expect(resolveList).toBeTypeOf("function"));
    fireEvent.click(newBtn);
    expect(callsOf("chatbot_new_conversation")).toHaveLength(0);
    expect(newBtn.disabled).toBe(true);

    // List settles; the fallback (C1) is loaded and bound.
    await act(async () => {
      resolveList([C1]);
      await confirmDone;
    });
    expect(screen.getByTestId("chatbot-helper-q").textContent).toBe(
      `${C1.id} q`,
    );
    expect(lastInvokeArgs("chatbot_set_active_conversation").id).toBe(C1.id);

    // Now New works, and nothing late switches the panel away from it.
    await waitFor(() => expect(newBtn.disabled).toBe(false));
    fireEvent.click(newBtn);
    await waitFor(() =>
      expect(
        screen.getByTestId("chatbot-helper-threadtoggle").textContent,
      ).toContain(NEW.label),
    );
    expect(callsOf("chatbot_new_conversation")).toHaveLength(1);
    expect(screen.queryByTestId("chatbot-helper-q")).toBeNull();
  });

  it("inline rename keys on the immutable ISO id, sets a cosmetic alias", async () => {
    const renamed = {
      id: C2.id, // UNCHANGED — identity is the immutable ISO prefix
      created: C2.created,
      label: C2.short_id, // label = the perma-id (dir segment)
      name: C2.name, // dir NEVER moves on rename (Model A)
      short_id: C2.short_id, // perma-id is rename-proof (#574)
      alias: "Tax notes", // the cosmetic rename
    };
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(async (cmd) => {
      if (cmd === "chatbot_list_conversations") return [C2, C1];
      if (cmd === "chatbot_load_conversation")
        return { open: true, turns: [] };
      if (cmd === "chatbot_rename_conversation") return renamed;
      return undefined;
    });
    render(<ChatbotHelper />);
    openChatPanel();
    fireEvent.click(
      await screen.findByTestId("chatbot-helper-threadtoggle"),
    );
    fireEvent.click(
      screen.getByTestId(`chatbot-helper-threadedit-${C2.id}`),
    );
    const input = screen.getByTestId(
      `chatbot-helper-threadrename-${C2.id}`,
    );
    fireEvent.change(input, { target: { value: "Tax notes" } });
    fireEvent.keyDown(input, { key: "Enter" });
    // Renames by the IMMUTABLE id (not the dir name) + the new label.
    await waitFor(() =>
      expect(lastInvokeArgs("chatbot_rename_conversation")).toEqual({
        id: C2.id,
        label: "Tax notes",
      }),
    );
    // The row now shows the new label; id is unchanged so refs hold.
    await waitFor(() =>
      expect(
        screen.getByTestId(`chatbot-helper-threadrow-${C2.id}`)
          .textContent,
      ).toContain("Tax notes"),
    );
    // Binding (#574): rename is purely cosmetic — the 4-letter
    // #<short_id> stays visible on the renamed row's line 1.
    const renamedRow = screen.getByTestId(
      `chatbot-helper-threadrow-${C2.id}`,
    );
    const chip = renamedRow.querySelector(
      ".chatbot-helper-mdrow-id",
    );
    expect(chip).toBeTruthy();
    expect(chip.textContent).toBe(`#${C2.short_id}`);
  });
});

describe("convoLastDate", () => {
  it("uses last_ts (last message); year shown only for a non-current year", () => {
    const yr = new Date().getFullYear();
    // Same calendar year as "now" → year is dropped.
    const thisYear = convoLastDate({
      last_ts: Date.parse(`${yr}-07-16T12:00:00Z`),
    });
    expect(thisYear).toMatch(/Jul/);
    expect(thisYear).toMatch(/\d:\d{2}/); // a clock time present
    expect(thisYear).not.toMatch(new RegExp(`${yr}`)); // no year, same year
    // A different year → the year is kept so it's unambiguous.
    const otherYear = convoLastDate({
      last_ts: Date.parse(`${yr - 3}-07-16T12:00:00Z`),
    });
    expect(otherYear).toMatch(new RegExp(`${yr - 3}`));
  });
  it("falls back to the creation ISO when there is no message", () => {
    const yr = new Date().getFullYear();
    const out = convoLastDate({ created: `${yr}-05-02T13-30-11Z` });
    expect(out).toMatch(/May/);
    expect(out).toMatch(/\d:\d{2}/);
    expect(out).not.toMatch(new RegExp(`${yr}`)); // current year dropped
  });
  it("empty for missing/garbage input", () => {
    expect(convoLastDate(null)).toBe("");
    expect(convoLastDate({})).toBe("");
    expect(convoLastDate({ created: "not-a-date" })).toBe("");
  });
});

describe("msgTime — per-message timestamp", () => {
  it("formats epoch-millis ts as compact MMM D, h:mm", () => {
    const out = msgTime(Date.parse("2026-07-16T14:34:00Z"));
    expect(out).toMatch(/Jul/);
    expect(out).toMatch(/\d:\d{2}/); // a clock time
    expect(out).not.toMatch(/2026/); // compact: no year
  });
  it("empty for a turn with no ts (legacy) / bad input", () => {
    expect(msgTime(undefined)).toBe("");
    expect(msgTime(null)).toBe("");
    expect(msgTime(NaN)).toBe("");
  });
});

describe("ChatbotHelper — per-message timestamp next to copy (wiring)", () => {
  it("renders the turn's ts beside the reply copy button; omits when absent", async () => {
    const saved = {
      open: true,
      turns: [
        { id: 1, q: "q1", a: "a1 with ts", status: "done",
          retrieving: false, retrievingQuery: "", resources: null,
          ts: Date.parse("2026-07-16T14:34:00Z") },
        { id: 2, q: "q2", a: "a2 no ts (legacy)", status: "done",
          retrieving: false, retrievingQuery: "", resources: null },
      ],
    };
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(
      convoMock(async (cmd) =>
        cmd === "chatbot_load_transcript" ? saved : undefined,
      ),
    );
    render(<ChatbotHelper />);
    openChatPanel();
    await screen.findByText("a1 with ts");
    // Both replies have a copy button; only the ts-bearing turn shows
    // a timestamp (next to copy), the legacy one omits it (no bogus).
    expect(screen.getAllByTestId("chatbot-helper-copy-a")).toHaveLength(2);
    const times = screen.getAllByTestId("chatbot-helper-msgtime");
    expect(times).toHaveLength(1);
    expect(times[0].textContent).toMatch(/Jul .*\d:\d{2}/);
  });
});


// ── prepped-for + lookup-log expand affordance (slice 2 stage 3) ────────────

describe("ChatbotHelper — post-turn lookup-log affordance", () => {
  it("accumulates each retrieving event's describe and renders the toggle once done", async () => {
    const user = userEvent.setup();
    const { handler } = await renderAndGetHandler();
    await user.type(screen.getByTestId("chatbot-helper-input"), "q");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    // Two retrieval calls in this turn (e.g. ReAct loop hops 1 + 2).
    act(() => {
      handler({ payload: { event: "chatbot_retrieving", query: "first" } });
    });
    act(() => {
      handler({ payload: { event: "chatbot_retrieving", query: "second" } });
    });
    // While the turn is in-flight the toggle MUST NOT render — only
    // the live status line ("Searching your data for second…").
    expect(screen.queryByTestId("chatbot-helper-lookup-log-toggle")).toBeNull();
    expect(screen.getByTestId("chatbot-helper-retrieving").textContent)
      .toContain("second");
    act(() => {
      handler({ payload: { event: "chatbot_done", resources: [] } });
    });
    // Toggle is collapsed by default — list not rendered until clicked.
    const toggle = screen.getByTestId("chatbot-helper-lookup-log-toggle");
    expect(toggle.textContent).toContain("prepped for");
    expect(toggle.textContent).toContain("[+]");
    expect(screen.queryByTestId("chatbot-helper-lookup-log-list")).toBeNull();
    await user.click(toggle);
    // Click reveals the list with one entry per dispatched lookup, in
    // dispatch order. Empty strings (validate failures) are filtered.
    const items = screen.getByTestId("chatbot-helper-lookup-log-list")
      .querySelectorAll("li");
    expect(items).toHaveLength(2);
    expect(items[0].textContent).toBe("first");
    expect(items[1].textContent).toBe("second");
    expect(
      screen.getByTestId("chatbot-helper-lookup-log-toggle").textContent,
    ).toContain("[−]");
  });

  it("does NOT render the toggle when no retrieval fired (pure conversation turn)", async () => {
    const user = userEvent.setup();
    const { handler } = await renderAndGetHandler();
    await user.type(screen.getByTestId("chatbot-helper-input"), "q");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    act(() => {
      handler({ payload: { event: "chatbot_chunk", delta: "hello" } });
    });
    act(() => {
      handler({ payload: { event: "chatbot_done", resources: null } });
    });
    expect(screen.queryByTestId("chatbot-helper-lookup-log-toggle")).toBeNull();
  });
});

describe("ChatbotHelper — attestation is non-blocking for send", () => {
  // Attestation no longer gates the send button. A failed / in-flight
  // attestation must NOT disable send in any mode — the real per-
  // connection guarantee is enforced at the transport layer, and the
  // attestation panel is a visibility surface only.
  async function typeDraft() {
    const user = userEvent.setup();
    await user.type(screen.getByTestId("chatbot-helper-input"), "hi");
    return user;
  }

  it("keeps send enabled in TEE mode when attestation has failed", async () => {
    await renderAndGetHandler({
      mode: "tee",
      attestation: { ok: false, transient: false, error: "measurement mismatch" },
    });
    await typeDraft();
    expect(screen.getByTestId("chatbot-helper-send").disabled).toBe(false);
  });

  it("keeps send enabled in TEE mode while attestation is re-checking", async () => {
    await renderAndGetHandler({
      mode: "tee",
      attestation: { ok: true },
      attestationChecking: true,
    });
    await typeDraft();
    expect(screen.getByTestId("chatbot-helper-send").disabled).toBe(false);
  });

  it("invokes chatbot on Enter even when attestation has failed", async () => {
    await renderAndGetHandler({
      mode: "tee",
      attestation: { ok: false, transient: false, error: "x" },
    });
    const user = await typeDraft();
    await user.keyboard("{Enter}");
    expect(
      vi.mocked(invoke).mock.calls.some((c) => c[0] === "chatbot"),
    ).toBe(true);
  });

  it("keeps send enabled in TEE mode when attestation is verified", async () => {
    await renderAndGetHandler({ mode: "tee", attestation: { ok: true } });
    await typeDraft();
    expect(screen.getByTestId("chatbot-helper-send").disabled).toBe(false);
  });

  it("keeps send enabled in local mode even when attestation has failed", async () => {
    await renderAndGetHandler({
      mode: "local",
      attestation: { ok: false, transient: false, error: "x" },
    });
    await typeDraft();
    expect(screen.getByTestId("chatbot-helper-send").disabled).toBe(false);
  });
});

// ── First-file onboarding: readiness beats + grounded suggestions ─────
// The chat panel popping open on the first fast-ingested file already
// WAS the ready-to-chat signal; these pin that it now says so, and says
// honestly what that tier can and cannot answer.
describe("ChatbotHelper — first-file readiness beat", () => {
  // What the chat's source can search, as `source_availability` returns it.
  const TEXT = { text: true, facts: false, entities: false, synthesis: false, topic: null };
  const FACTS = { ...TEXT, facts: true, topic: "logistics" };
  const ALL = { ...FACTS, entities: true, patterns: true, synthesis: true };

  it("shows the generic invitation when readiness is unknown", async () => {
    await renderAndGetHandler();
    expect(screen.getByTestId("chatbot-helper-beat-generic")).toBeTruthy();
  });

  it("shows the generic invitation on an empty vault", async () => {
    await renderAndGetHandler({
      readiness: { availability: null, fileName: "", fileCount: 0 },
    });
    expect(screen.getByTestId("chatbot-helper-beat-generic")).toBeTruthy();
  });

  it("names the file and scopes the claim to TEXT at the fast tier", async () => {
    await renderAndGetHandler({
      readiness: {
        availability: TEXT, fileName: "notes.md", fileCount: 1,
        deepPassRunning: true,
      },
    });
    const beat = screen.getByTestId("chatbot-helper-beat-fast");
    expect(beat.textContent).toContain("notes.md is ready.");
    expect(beat.textContent).toContain("text");
    // The honesty half: a fast ingest has published NO facts/entities
    // yet, so the beat must say they're still coming rather than imply
    // the vault can already answer from them.
    expect(beat.textContent).toContain("still being extracted");
  });

  it("does not claim extraction is running when nothing is in flight", async () => {
    await renderAndGetHandler({
      readiness: {
        availability: TEXT, fileName: "notes.md", fileCount: 1,
        deepPassRunning: false,
      },
    });
    const beat = screen.getByTestId("chatbot-helper-beat-fast");
    expect(beat.textContent).not.toContain("still being extracted");
    expect(beat.textContent).toContain("later pass");
  });

  it("pluralizes a multi-file vault without pretending it is one file", async () => {
    const { rerender } = await renderAndGetHandler({
      readiness: { availability: TEXT, fileName: "notes.md", fileCount: 2 },
    });
    expect(screen.getByTestId("chatbot-helper-beat-fast").textContent)
      .toContain("notes.md and 1 other are ready.");
    rerender(
      <ChatbotHelper
        readiness={{ availability: TEXT, fileName: "notes.md", fileCount: 3 }}
      />,
    );
    expect(screen.getByTestId("chatbot-helper-beat-fast").textContent)
      .toContain("notes.md and 2 others are ready.");
  });

  it("upgrades to the consolidated beat once the set-wide layer lands", async () => {
    const { rerender } = await renderAndGetHandler({
      readiness: { availability: TEXT, fileName: "notes.md", fileCount: 1 },
    });
    expect(screen.queryByTestId("chatbot-helper-beat-fast")).toBeTruthy();
    rerender(
      <ChatbotHelper
        readiness={{ availability: ALL, fileName: "notes.md", fileCount: 1 }}
      />,
    );
    expect(screen.queryByTestId("chatbot-helper-beat-fast")).toBeNull();
    const beat = screen.getByTestId("chatbot-helper-beat-full");
    expect(beat.textContent).toContain("Facts, entities and patterns from across your files");
    // Consolidation found no pattern: none is promised.
    rerender(
      <ChatbotHelper
        readiness={{
          availability: { ...ALL, patterns: false }, fileName: "notes.md", fileCount: 1,
        }}
      />,
    );
    expect(screen.getByTestId("chatbot-helper-beat-full").textContent)
      .toContain("Facts and entities from across your files");
  });

  it("says facts are searchable once they are, and what the vault still lacks", async () => {
    const { rerender } = await renderAndGetHandler({
      readiness: { availability: FACTS, fileName: "notes", fileCount: 2 },
    });
    const beat = screen.getByTestId("chatbot-helper-beat-processed");
    // Names no file: the other may still be extracting.
    expect(beat.textContent).toContain("Facts are ready.");
    expect(beat.textContent).not.toContain("notes");
    expect(beat.textContent).toContain("The facts of the files processed so far are searchable now");
    // Promises nothing more: a vault can consolidate to no pattern,
    // insight or action at all.
    expect(beat.textContent).not.toContain("consolidating");
    // A file picked by hand names itself and what it holds, and is not
    // waiting on the vault.
    rerender(
      <ChatbotHelper
        readiness={{
          availability: { ...FACTS, entities: true }, fileName: "notes",
          fileCount: 1, isFile: true,
        }}
      />,
    );
    const file = screen.getByTestId("chatbot-helper-beat-processed");
    expect(file.textContent).toContain("notes is processed.");
    expect(file.textContent).toContain("Its facts and entities are searchable now");
    expect(file.textContent).not.toContain("consolidating");
  });

  it("is onboarding, not chrome — the beat goes once a turn exists", async () => {
    const user = userEvent.setup();
    await renderAndGetHandler({
      readiness: { availability: TEXT, fileName: "notes.md", fileCount: 1 },
    });
    expect(screen.queryByTestId("chatbot-helper-beat-fast")).toBeTruthy();
    await user.type(screen.getByTestId("chatbot-helper-input"), "hi");
    await user.click(screen.getByTestId("chatbot-helper-send"));
    expect(screen.queryByTestId("chatbot-helper-beat-fast")).toBeNull();
  });
});

describe("ChatbotHelper — grounded first questions", () => {
  const SUGGESTIONS = [
    { id: "entity:Bob Baker", text: "What do I know about Bob Baker?" },
    { id: "topic:housing", text: "What does my data say about housing?" },
  ];
  // Chat sources as `chatbot_list_runs` reports them; `bound` marks the
  // one the next message answers from.
  const VAULT_ROW = {
    run_id: "set:vault", label: "Vault - everything", store_path: "/v",
    bound: true, created_at: "", short_id: "",
  };
  const FILE_ROW = {
    run_id: "file:file-other", label: "other.md", store_path: "/f",
    bound: false, created_at: "", short_id: "",
  };
  // What `chatbot_applied_binding` reports for a live host serving `run`.
  const live = (run) => ({ live: true, announced: true, settled: true, run });
  // A stand-in for the backend's applied-binding bookkeeping: each
  // `chatbot_select_run` is a numbered request; `ack(req, run)` is the
  // host answering one (serving `run`), followed by its event. The
  // snapshot is settled only when every request sent has been answered.
  function fakeHost(served = "set:vault") {
    const h = { served, sent: 0, acked: 0, picks: [], deferPicks: false };
    h.applied = () => ({
      live: true, announced: true, settled: h.acked >= h.sent, run: h.served,
    });
    h.select = (runId) => {
      h.sent += 1;
      const req = h.sent;
      if (!h.deferPicks) return Promise.resolve();
      return new Promise((resolve, reject) => {
        h.picks.push({ runId, req, resolve, reject });
      });
    };
    return h;
  }
  // Render with the live host serving the vault set and suggestions read
  // from it. `rows` and `applied` are read on every call, so a test can
  // move the binding.
  async function renderBound(
    props = {},
    rows = () => [VAULT_ROW],
    applied = () => live("set:vault"),
    host = null,
  ) {
    let handler = null;
    vi.mocked(listen).mockImplementation(async (evt, fn) => {
      if (evt === "chatbot-event") handler = fn;
      return () => {};
    });
    vi.mocked(invoke).mockImplementation(
      convoMock(async (cmd, args) => {
        if (cmd === "chatbot_list_runs") return rows();
        if (cmd === "chatbot_applied_binding") return applied();
        if (cmd === "chatbot_select_run" && host) return host.select(args.runId);
        return undefined;
      }),
    );
    const utils = render(
      <ChatbotHelper
        suggestions={SUGGESTIONS}
        suggestionsSource="set:vault"
        {...props}
      />,
    );
    await waitFor(() => expect(handler).toBeTruthy());
    return { handler: (p) => handler(p), ...utils };
  }
  const chip = (name = "What do I know about Bob Baker?") =>
    screen.queryByRole("button", { name });

  it("renders nothing when there is nothing grounded to suggest", async () => {
    await renderAndGetHandler({
      readiness: { tier: "fast", fileName: "notes.md", fileCount: 1 },
    });
    expect(screen.queryByTestId("chatbot-helper-suggestions")).toBeNull();
  });

  it("renders a chip per suggestion", async () => {
    await renderBound();
    await waitFor(() => expect(chip()).toBeTruthy());
    const chips = screen.getAllByRole("button", { name: /What do/ });
    expect(chips.map((c) => c.textContent)).toEqual(
      SUGGESTIONS.map((s) => s.text),
    );
  });

  it("clicking a chip SENDS it — one click to the first grounded answer", async () => {
    const user = userEvent.setup();
    await renderBound();
    await waitFor(() => expect(chip()).toBeTruthy());
    await user.click(
      screen.getByRole("button", { name: "What do I know about Bob Baker?" }),
    );
    // The query must be the chip's text, not an empty draft: setDraft()
    // then send would read the pre-update value.
    expect(lastInvokeArgs("chatbot")).toEqual({
      convoTurnId: expect.any(Number),
      query: "What do I know about Bob Baker?",
      history: [],
    });
  });

  it("the sent chip becomes a real turn (and clears the suggestions)", async () => {
    const user = userEvent.setup();
    await renderBound();
    await waitFor(() => expect(chip("What does my data say about housing?")).toBeTruthy());
    await user.click(
      screen.getByRole("button", { name: "What does my data say about housing?" }),
    );
    expect(screen.getByTestId("chatbot-helper-q").textContent).toContain(
      "What does my data say about housing?",
    );
    expect(screen.queryByTestId("chatbot-helper-suggestions")).toBeNull();
  });

  it("a chip waits out a conversation transition, like Send", async () => {
    // A chip IS a send. While the startup open is still loading and
    // rebinding, a send would start a turn the load then clears — so the
    // chips must be held off exactly as long as the Send button is.
    const CONV = {
      id: "2026-05-01T10-00-00Z",
      created: "2026-05-01T10-00-00Z",
      label: "conversation-1",
      name: "2026-05-01T10-00-00Z-qx7m",
      short_id: "qx7m",
      alias: "conversation-1",
    };
    let resolveLoad;
    let resolveBind;
    vi.mocked(listen).mockResolvedValue(() => {});
    vi.mocked(invoke).mockImplementation(async (cmd) => {
      if (cmd === "chatbot_list_conversations") return [CONV];
      if (cmd === "chatbot_list_runs") return [VAULT_ROW];
      if (cmd === "chatbot_applied_binding") return live("set:vault");
      if (cmd === "chatbot_load_conversation")
        return new Promise((r) => { resolveLoad = r; });
      if (cmd === "chatbot_set_active_conversation")
        return new Promise((r) => { resolveBind = r; });
      if (cmd === "chatbot") return 1;
      return undefined;
    });
    const chatCalls = () =>
      vi.mocked(invoke).mock.calls.filter((c) => c[0] === "chatbot");
    render(
      <ChatbotHelper suggestions={SUGGESTIONS} suggestionsSource="set:vault" />,
    );
    openChatPanel();
    await waitFor(() => expect(resolveLoad).toBeTypeOf("function"));
    await waitFor(() => expect(chip()).toBeTruthy());
    expect(chip().disabled).toBe(true);
    fireEvent.click(chip());
    expect(chatCalls()).toHaveLength(0);

    await act(async () => {
      resolveLoad({ open: true, turns: [] });
    });
    await waitFor(() => expect(resolveBind).toBeTypeOf("function"));
    // Load applied, rebind still pending: still held.
    expect(chip().disabled).toBe(true);
    await act(async () => {
      resolveBind();
    });
    await waitFor(() => expect(chip().disabled).toBe(false));
    fireEvent.click(chip());
    await waitFor(() => expect(chatCalls()).toHaveLength(1));
    expect(lastInvokeArgs("chatbot").query).toBe(
      "What do I know about Bob Baker?",
    );
  });
  it("shows no chips before the chat's binding is known", async () => {
    // No source list yet: nothing confirms which corpus a send would hit.
    await renderBound({}, () => [], () => undefined);
    expect(chip()).toBeNull();
  });

  it("shows no chips when the chat is bound to a different source", async () => {
    // The vault's questions must not be offered (or sent) into a chat
    // answering from one other file.
    await renderBound({}, () => [
      { ...VAULT_ROW, bound: false },
      { ...FILE_ROW, bound: true },
    ], () => live(FILE_ROW.run_id));
    await waitFor(() =>
      expect(screen.getByTestId("chatbot-helper-runtoggle").textContent)
        .toContain("other.md"),
    );
    expect(chip()).toBeNull();
  });

  // Pick `runId` in the Source picker.
  async function pick(runId) {
    fireEvent.click(screen.getByTestId("chatbot-helper-runtoggle"));
    fireEvent.click(
      await screen.findByTestId(`chatbot-helper-runrow-name-${runId}`),
    );
  }
  const BOTH = () => [VAULT_ROW, FILE_ROW];
  // The host answers request `req`, now serving `run`, and announces it.
  async function ack(h, handler, req, run) {
    h.served = run;
    h.acked = Math.max(h.acked, req);
    await act(async () => {
      handler({ payload: { event: "chatbot_bound", run, req } });
    });
  }
  const settleReads = () => act(async () => {});

  it("hides chips from the moment another source is picked until the host answers", async () => {
    const h = fakeHost();
    const { handler } = await renderBound({}, BOTH, h.applied, h);
    await waitFor(() => expect(chip()).toBeTruthy());
    await pick(FILE_ROW.run_id);
    await settleReads();
    expect(chip()).toBeNull();
    // The host answers with the file: confirmed, but the wrong corpus.
    await ack(h, handler, 1, FILE_ROW.run_id);
    expect(chip()).toBeNull();
    // Back to the vault, answered: the vault's questions return.
    await pick("set:vault");
    await settleReads();
    expect(chip()).toBeNull();
    await ack(h, handler, 2, "set:vault");
    await waitFor(() => expect(chip()).toBeTruthy());
  });

  it("trusts the live host over the list: a retained file binding hides the vault's chips", async () => {
    // The live host auto-bound to a file; consolidation later made the
    // vault the list's default, and the host kept its binding (an
    // unsolicited push to a different source is dropped). The list marks
    // the vault, but a send would still answer from the file.
    await renderBound(
      {},
      () => [VAULT_ROW, FILE_ROW],
      () => live(FILE_ROW.run_id),
    );
    await waitFor(() =>
      expect(vi.mocked(invoke).mock.calls.some(
        (c) => c[0] === "chatbot_applied_binding")).toBe(true),
    );
    await act(async () => {});
    expect(chip()).toBeNull();
  });

  it("waits for a live host to announce its binding", async () => {
    let applied = { live: true, announced: false, run: null };
    const { handler } = await renderBound({}, () => [VAULT_ROW], () => applied);
    await act(async () => {});
    expect(chip()).toBeNull();
    applied = live("set:vault");
    act(() => {
      handler({ payload: { event: "chatbot_bound", run: "set:vault" } });
    });
    await waitFor(() => expect(chip()).toBeTruthy());
  });

  it("with a cold host, trusts the list's mark: the next send binds exactly that", async () => {
    // No host yet: the first send spawns one bound to the row the list
    // marks, so the first-question path works before any host exists.
    await renderBound(
      {},
      () => [VAULT_ROW],
      () => ({ live: false, announced: false, run: null }),
    );
    await waitFor(() => expect(chip()).toBeTruthy());
  });

  it("a rapid vault → file → vault pick stays hidden until the last request is answered", async () => {
    const h = fakeHost();
    const { handler } = await renderBound({}, BOTH, h.applied, h);
    await waitFor(() => expect(chip()).toBeTruthy());
    await pick(FILE_ROW.run_id);
    await pick("set:vault");
    await settleReads();
    // The optimistic pick and the stale list both say "vault", and the
    // host still serves the vault from before, but two requests are out.
    expect(chip()).toBeNull();
    // An OLD announcement for the same token (from before the picks)
    // arrives late: it answers no request, so nothing is confirmed.
    await act(async () => {
      handler({ payload: { event: "chatbot_bound", run: "set:vault" } });
    });
    expect(chip()).toBeNull();
    // The first request is answered (file): one still out.
    await ack(h, handler, 1, FILE_ROW.run_id);
    expect(chip()).toBeNull();
    // The last request is answered: confirmed vault.
    await ack(h, handler, 2, "set:vault");
    await waitFor(() => expect(chip()).toBeTruthy());
  });

  it("a superseded pick's failure doesn't clear the guard of a newer pick", async () => {
    const h = fakeHost();
    h.deferPicks = true;
    const { handler } = await renderBound({}, BOTH, h.applied, h);
    await waitFor(() => expect(chip()).toBeTruthy());
    await pick(FILE_ROW.run_id); // A
    await pick("set:vault"); // B, while A is still being sent
    await settleReads();
    expect(h.picks.map((p) => p.runId)).toEqual([FILE_ROW.run_id, "set:vault"]);
    // A fails while B is still out: the host may yet apply B.
    await act(async () => {
      h.picks[0].reject(new Error("rebind write failed"));
    });
    await settleReads();
    expect(chip()).toBeNull();
    // B's request returns and the host answers it.
    await act(async () => {
      h.picks[1].resolve();
    });
    await ack(h, handler, 2, "set:vault");
    await waitFor(() => expect(chip()).toBeTruthy());
  });

  it("a fallback is an answer: the host applying another source doesn't leave chips waiting", async () => {
    // The picked file vanished; the resolver bound the default (the
    // vault) instead. The request is answered with a different token.
    const h = fakeHost();
    const { handler } = await renderBound({}, BOTH, h.applied, h);
    await waitFor(() => expect(chip()).toBeTruthy());
    await pick(FILE_ROW.run_id);
    await settleReads();
    expect(chip()).toBeNull();
    await ack(h, handler, 1, "set:vault");
    await waitFor(() => expect(chip()).toBeTruthy());
  });

  it("an announcement event alone confirms nothing: the backend snapshot decides", async () => {
    // A replaced host's late line, or any announcement, is only a cue to
    // re-read. Here the event names the vault, but the live host's
    // recorded binding is the file, and the re-read is slow: until it
    // lands, nothing is confirmed (the event alone must not show chips).
    let reads = 0;
    const { handler } = await renderBound({}, BOTH, () => {
      reads += 1;
      return reads === 1 ? live(FILE_ROW.run_id) : new Promise(() => {});
    });
    await settleReads();
    expect(chip()).toBeNull();
    await act(async () => {
      handler({ payload: { event: "chatbot_bound", run: "set:vault" } });
    });
    await settleReads();
    expect(chip()).toBeNull();
  });

  it("re-checks the binding at click time, not just at render", async () => {
    const { handler } = await renderBound();
    await waitFor(() => expect(chip()).toBeTruthy());
    const el = chip();
    // The host moves to another source, and the click lands before React
    // re-renders the chips away: the click must not send.
    act(() => {
      handler({ payload: { event: "chatbot_bound", run: FILE_ROW.run_id } });
      el.click();
    });
    expect(
      vi.mocked(invoke).mock.calls.filter((c) => c[0] === "chatbot"),
    ).toHaveLength(0);
  });
});
