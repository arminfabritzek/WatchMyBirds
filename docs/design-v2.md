# WatchMyBirds design v2 · proposal

[Compare the three gallery previews](design-v2.html) locally. Switch between
Light and Dark, select a palette to view it at full width, and open a photo.
The dates, counts and navigation labels illustrate the layout. No station data
or network connection is required. This proposal changes no app styles or rules.

## Decisions for review

Use one accent for actions, with a second cue such as an underline, chevron,
outline or filled button. Keep species markers and destructive actions distinct.
The ratios below are the lower WCAG contrast against the two surfaces per mode.
Filled buttons reverse foreground and background.

| Option | Light | Contrast | Dark | Contrast |
| --- | --- | ---: | --- | ---: |
| A · Forest | #006650 | 6.41:1 | #6FE6BA | 9.55:1 |
| B · Lake | #1854AB | 6.68:1 | #94C7FF | 8.27:1 |
| C · Copper | #A13D12 | 6.06:1 | #FFAE80 | 8.09:1 |

Start with A for a natural palette. B gives the strongest light-mode contrast.
C echoes warm plumage but needs careful separation from deletion controls.

## Phone first

- Tokens for canvas, surface, ink, muted text, action, on-action, focus and
  danger. Light canvas/surface #F4F6F5/#FFFFFF, dark #141B20/#202A30.
  Body 1rem, line height 1.5, spacing 4/8/12/16/24/32px, radii 8/16px.
- Default two-column day grid where space permits. Bottom tabs Live, Species,
  Favorites, Gallery, More with icons and labels, safe-area padding and a
  visible current marker. Keep touch targets at least 44px. Make a linked
  photo obvious at rest. Support keyboard focus, pressed and busy states,
  reduced motion and protection against repeat submissions.
- Three min-width breakpoints. **Tablet 48rem** adds a timeline. **Desktop
  64rem** moves navigation to the top and centers dialogs. **Wide 80rem**
  increases grid density with bounded card widths.
- One native `<dialog>` for each picker, bottom sheet on phones and centered
  on desktop. Restore focus, support Escape and show a close control.
  In the shared photo viewer, use horizontal CSS scroll-snap with explicit
  previous/next buttons, keyboard controls and a position label. Suspend
  swipe navigation during zoom or box editing. Preserve original image UX.

## Only after approval

Introduce a layered CSS file (tokens, base, components, utilities) with a scoped
migration path for existing unlayered styles. Begin with Gallery and issue #196,
then move through species, favorites, review, live and administration. Check
phone and desktop in both themes for each page. Retire Bootstrap CSS last,
after checking dependent components and utilities.

Proposed documentation changes require a separate yes. Keep a short binding
core in UI_STANDARD.md with links to component references, retaining the shared
image viewer, toolbox and data contracts. Suggested CLAUDE.md wording follows.

> Server-rendered Flask/Jinja. htmx and vendored unbuilt JS allowed. No Node
> at runtime or in the updater. Check phone first, then desktop.
