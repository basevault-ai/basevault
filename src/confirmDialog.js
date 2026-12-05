import { invoke } from "@tauri-apps/api/core";

// The dialog plugin's `confirm`, plus `origin`: the data-testid of the
// control that asked. The real dialog ignores it; the dev test harness only
// lets a scripted answer for a click on that control answer this dialog
// (it can't otherwise tell which click a dialog came from once the handler
// has awaited anything).
export function askConfirm(message, { title, kind, origin } = {}) {
  return invoke("plugin:dialog|confirm", {
    message: String(message),
    title,
    kind,
    origin,
  });
}
