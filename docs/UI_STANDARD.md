# WatchMyBirds UI standard

This core and the contracts in the [component reference](UI_COMPONENTS.md)
are binding. Keep component details there. Preserve the existing numbered
sections when linking to a rule. Architecture and data invariants still apply.

## Delivery and interaction

- Render Flask/Jinja on the server. Keep links and forms usable on their own.
  Use local versioned assets, including htmx for incremental improvements.
  Pass the session CSRF header to mutating requests. No CDN or runtime build.
- Design for a phone first. Check touch, keyboard, desktop, Light and Dark.
  Use the shared action tokens from the current palette, visible focus, pressed and pending
  states. Pair color with a link underline, border, icon or action label.
  Keep destructive actions distinct. Aim for 44px targets with the documented
  compact toolbox exceptions. Respect reduced motion and safe areas.
- Keep primary navigation within thumb reach on phones. Show the top bar
  on desktop. Use the same picker dialog as a sheet or centered panel.
  Preserve focus, Escape and a labeled close button. Provide buttons for
  gestures and suspend photo swipes during zoom, object editing and clip playback.
- Use the layers in `assets/design-v2.css` for new tokens and components.
  Existing component geometry lives in `assets/design-system.css`. Share
  recurring controls. Keep page-local styling for page-specific layout.
  Use English labels and localized species names.

## Shared image contract

Every surface uses the shared viewer, toolbox, action names, preferred view
mode and state indicators. Keep one modal editor rail. Preserve all active
companions, including birds with unknown species. Do not fork approval,
admission, status or display logic in a template. Manual additions on stored
originals follow §0d. Never invent detector output. Update affected references
and tests with a shared behavior change.

## Component references

- [§0 · Viewer, toolbox and image state](UI_COMPONENTS.md#0-unified-image-ux-binding-app-wide)
- [Station history and admission](UI_COMPONENTS.md#current-station-history-binding)
- [Live camera](UI_COMPONENTS.md#live-camera-status) and [homepage](UI_COMPONENTS.md#homepage-species-cards)
- [Gallery day navigation](UI_COMPONENTS.md#gallery-day-navigation)
- [§0c–f · Companions, box corrections, species and answers](UI_COMPONENTS.md#0c-detail-modal-companion-visibility-binding)
- [§0a–b · Tooltips and action priority](UI_COMPONENTS.md#0a-hover-tooltip-convention-binding)
- [Detection action vocabulary](UI_COMPONENTS.md#detection-action-frame-contract)
- [§1–5 · Modals, tiles, action bars, viewer and toolbox](UI_COMPONENTS.md#1-modal-types-mandatory)
- [§6 · Review, species colors and corrections](UI_COMPONENTS.md#6-review-grid-review-grid-default-since-2026-05-23)
- [Training export](UI_COMPONENTS.md#training-export) and [§7 · Recovery](UI_COMPONENTS.md#7-guided-recovery-non-image-settings-workflow)
