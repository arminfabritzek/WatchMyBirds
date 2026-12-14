# WatchMyBirds design v2 · Copper

[Compare the three gallery previews](design-v2.html) locally. Switch between
Light and Dark, select a palette to view it at full width, and open a photo.
The dates, counts and navigation labels illustrate the layout. No station data
or network connection is required. This proposal changes no app styles or rules.

## Palette decision

Use one accent for actions, with a second cue such as an underline, chevron,
outline or filled button. Keep species markers and destructive actions distinct.
The ratios below are the lower WCAG contrast against the two surfaces per mode.
Filled buttons reverse foreground and background.

| Option | Light | Contrast | Dark | Contrast |
| --- | --- | ---: | --- | ---: |
| A · Forest | #006650 | 6.41:1 | #6FE6BA | 9.55:1 |
| B · Lake | #1854AB | 6.68:1 | #94C7FF | 8.27:1 |
| C · Copper | #A13D12 | 6.06:1 | #FFAE80 | 8.09:1 |

Option C was selected on 14 December 2026. Reserve copper for navigation and
ordinary actions. Destructive controls keep a distinct red outline and label.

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

## Implementation

The [binding core](UI_STANDARD.md) links to the [component contracts](UI_COMPONENTS.md).
The first stylesheet, `assets/design-v2.css`, declares layer order. Foundation
provides local layout, form and modal primitives. The legacy layer contains
the existing component geometry. Tokens, components and utilities finish
the cascade. Page-specific unlayered styles still take precedence.

Phone tabs complement the compact navigation. The gallery date picker uses
one dialog with native popover commands as a fallback without JavaScript.
The shared viewer uses snap positions to invoke the existing Previous and
Next actions while keeping image, boxes and controls together. Review retains
its lazy loading. The existing Bootstrap JavaScript handles image and settings
dialogs. The application no longer requests Bootstrap CSS.
