---
name: pwa-parallax-craft
description: >-
  Builds tactile 3-plane 2.5D spatial heroes, transparent RGBA studio objects,
  4-theme harmony (Light, Dark, Snow Light, Snow Dark), Arabic RTL / English LTR
  clarity, and automated WCAG pixel-contrast QA for the YT Clean PWA.
license: Apache-2.0
---

# PWA Parallax Craft

Five-stage workflow for designing, generating, matting, engineering, and
verifying a 3-plane 2.5D spatial interface inside an interactive, offline-first,
COOP/COEP-isolated Progressive Web App (`pwa/`).

--------------------------------------------------------------------------------

## 1. Plan Spatial Zones, Immediate Thumb Reach & 3 Depth Planes

Unlike a linear scroll microsite that hides utility behind a full-height cover,
a utility PWA must deliver **depth on frame one AND instant one-tap action**:

1.  **Bleed-to-Top 3-Plane Spatial Hero Band (Zero Box-Inside-Box):** Replace
    small boxed hero thumbnails inside cards with a full-bleed top atmospheric
    band featuring **3 real image planes**:
    -   **`z-scene` (4 Theme-Native Architectural Plates):** Minimalist matte
        acoustic studio architecture tailored to each theme's exact canvas
        luminance (`#FAF9F5` Light, `#1B1A18` Dark, `#F3F7FB` Snow Light,
        `#0F1722` Snow Dark). Never dim a bright daylight render with CSS
        `brightness()` filters to fake dark mode. Reserve the entire **upper
        65% height** as a calm, low-detail copy pocket (`bg_std <= 0.20`).
    -   **Z-Sandwiched Typography:** Place the main `<h1>` headline and subtitle
        cleanly inside that calm upper copy pocket above `z-scene` and behind
        the grounded foreground planes, centered safely across both `dir="rtl"`
        (Arabic) and `dir="ltr"` (English).
    -   **`z-mid` (Grounded Bottom-Edge Console, RGBA):** Macro industrial audio
        hardware anchored strictly off the bottom edge in realistic perspective,
        drifting smoothly behind the docked workspace card.
    -   **`z-near` (Symmetrical Outer-Flank Framing, RGBA):** Shallow-DOF
        near-lens acoustic baffle fins anchored along the outer left and right
        margins (with center `70%+` empty transparent) so both RTL and LTR
        layouts frame symmetrically without covering typography. Hide or tuck
        `z-near` cleanly on narrow `< 640px` mobile viewports so copy never crowds.
2.  **Bar-Free Translucent Corner Header:** Keep the top navigation bar
    transparent and borderless over the top of the spatial hero band, transitioning
    to a subtle frosted surface only once the user scrolls. Keep mobile (`390px`)
    headers spacious by surfacing secondary links (like Showcase) inside
    Settings or desktop breakpoints instead of squeezing 7+ pills into one row.
3.  **Immediate Thumb-Reachable Workspace Dock:** Dock the main interactive
    Workspace Card right over the atmospheric fade at the bottom of the hero
    band so the primary action CTA (`Choose video or audio`) sits comfortably
    above the fold on `390x844` mobile and `1366x768` laptops with zero scroll
    barrier.

--------------------------------------------------------------------------------

## 2. Craft 4-Theme Harmony, Transparent Objects & Bilingual Typography

1.  **Transparent RGBA Studio Objects on Card Surfaces:** Never place opaque
    warm-beige rectangular photos inside Light, Dark, Snow Light, and Snow Dark
    cards—that causes jarring color-temperature boxes. Generate card thumbnails
    (`preset-*`, `processing-*`, `empty-library`) as neutral-palette **transparent
    RGBA cutouts** seated inside theme-reactive `.yt-object-well` alcoves with
    subtle contact drop-shadows so every object belongs natively to all 4 themes.
2.  **WCAG AA Contrast Across Every Small Label:** Verify muted captions
    (`--ink-muted`) meet `>= 4.5:1` on both `--bg-card` and `--bg-subtle` in
    all 4 themes rather than eyeballing desaturated grays.
3.  **Bilingual RTL/LTR Physical Mirroring Check:** Use CSS logical properties
    (`inset-inline`, `text-start`, `ps-*`, `pe-*`) across UI chrome while
    keeping technical meters/waveforms (`dir="ltr"`) and format tags legible in
    both Arabic (`lang="ar"`) and English (`lang="en"`).
4.  **Atmospheric Layering (Never Snow Over Copy):** Keep ambient snow overlays
    between the hero atmosphere and docked interactive cards (`z-10` vs `z-20`)
    so falling snow enhances depth without speckling over readable Arabic or
    English characters.
5.  **Preserve Tested Theme & Contrast Anchors:** Keep `--bg-canvas` exact hex
    anchors (`#FAF9F5`, `#F3F7FB`, `#1B1A18`, `#0F1722`) intact so
    `pwa/src/lib/__tests__/theme.test.ts` remains green.

--------------------------------------------------------------------------------

## 3. Photorealistic Asset Pipeline (Dual-Backend + Edge-Decontaminated Matting)

Follow `.agents/skills/pwa-parallax-craft/references/prompt-recipes.md` for spatial
prompt patterns. Never fall back to flat SVG/vector approximations.

### Backend Selection
-   **Primary (Antigravity `image-generator` subagent + `.venv/bin/python`):**
    Generate opaque `16:9` `z-scene` architectural plates plus chroma-keyed
    `z-mid` / `z-near` / `1:1` UI hardware renders on pure `#00FF00` bright green
    (or `#FF00FF` magenta whenever sage-green acoustic felt appears), inspect
    every raw render visually first, then matte via `matte_rgba.py`.
-   **Optional Native-Alpha Backend (`GEMINI_API_KEY` set):** Use the
    `gemini-nano-banana-3` native RGBA pipeline when available in shell
    environments with `GEMINI_API_KEY` exported.

### Mobile PWA Asset Budget & Commands
Keep total precached imagery in `pwa/public/images/studio/` compact (`<= 650 KB`
combined) for instant offline SW installation and well below Cloudflare's
`24 MiB` file limit:
-   Opaque `z-scene` plates (`1600x900` WebP): `<= 90 KB` each
-   RGBA `z-mid` & `z-near` planes (`1440x810` WebP): `<= 75 KB` each
-   RGBA `1:1` studio UI objects (`512x512` WebP): `<= 30 KB` each

```bash
# Export opaque 16:9 theme-native z-scene plate
.venv/bin/python .agents/skills/pwa-parallax-craft/scripts/matte_rgba.py export-base \
  --src <raw_scene_jpg> \
  --out pwa/public/images/studio/hero-scene-light.webp \
  --width 1600 --height 900 --quality 84

# Chroma-matte RGBA plane with edge spill decontamination & floating-speck removal
.venv/bin/python .agents/skills/pwa-parallax-craft/scripts/matte_rgba.py chroma \
  --src <raw_chroma_jpg> \
  --out pwa/public/images/studio/hero-mid-warm.webp \
  --key green --width 1440 --height 810 --bleed 28,26,24 --quality 86

# Inspect alpha bounds & border anchoring on every RGBA output
.venv/bin/python .agents/skills/pwa-parallax-craft/scripts/matte_rgba.py inspect-alpha \
  --src pwa/public/images/studio/hero-mid-warm.webp
```

Inspect every exported RGBA WebP visually before wiring it into React so
chroma halos, missing ground contact, or clipped edges never ship.

--------------------------------------------------------------------------------

## 4. Engineer Elastic Depth & Non-Negotiable PWA Invariants

-   **Zero-Rerender `rAF` Parallax:** Update CSS custom properties (`--px`, `--py`,
    `--scroll-p`) via `requestAnimationFrame` on the stage root instead of calling
    React `setState` on every mousemove/scroll tick.
-   **Asymmetric Edge-Clamp via Overscan:** Scale outer-edge-bled layers slightly
    (`1.06x–1.08x`) and anchor `z-mid` at `bottom` so opposing pointer and scroll
    shifts never expose cut image seams. Disable pointer parallax on
    `(pointer: coarse)` and zero all plane motion under
    `(prefers-reduced-motion: reduce)`.
-   **COOP / COEP / CORP Compliance:** Keep every new image self-hosted under
    `pwa/public/images/studio/` so Cloudflare `/_headers` serves
    `Cross-Origin-Resource-Policy: same-origin` alongside `COOP: same-origin`
    and `COEP: require-corp`.
-   **Precache & Size Discipline:** Vite (`pwa/vite.config.ts`) automatically
    precaches all `./images/studio/*.webp` outputs, verified by
    `pwa/scripts/verify-dist.mjs`. Keep source components modular (`<= 600 LOC`)
    and shrink monolith ceilings per `pwa/scripts/check-size-ratchet.mjs`.

--------------------------------------------------------------------------------

## 5. Verify Across All 4 Themes, Arabic RTL/English LTR & Pixel-Contrast QA

1.  **Static, Invariant, Unit, Knip & Dist Gates:**
    ```bash
    cd pwa && npm run check:quiet && npm run check:knip && npm run build && npm run verify:dist
    ```
2.  **Automated 4-Theme × Bilingual Pixel-Contrast QA:**
    Start `pwa/e2e/static-server.mjs` and run `.agents/skills/pwa-parallax-craft/scripts/qa_pwa_contrast.mjs`:
    ```bash
    node .agents/skills/pwa-parallax-craft/scripts/qa_pwa_contrast.mjs \
      --url "http://127.0.0.1:4173" \
      --out-dir "<qa-output-dir>"
    ```
    Audits `light`, `dark`, `snow-light`, and `snow-dark` across `ar` (`dir="rtl"`)
    and `en` (`dir="ltr"`) on `1440x900`, `1366x768`, `390x844`, plus
    `prefers-reduced-motion: reduce`. Checks HTTP `200`, `COOP`/`COEP` headers,
    zero runtime/broken-image errors, zero horizontal overflow, and strict WCAG
    2.1 pixel contrast (`>= 4.5:1` body, `>= 3.0:1` display, bottom-30% clearance,
    `3x2` sub-cells, `bg_std <= 0.20`). Fix every failure and re-run until green.
3.  **Side-by-Side Visual Inspection:** View rendered desktop and mobile PNGs
    to confirm single-camera cohesive lighting, clean Arabic/English framing,
    and effortless above-the-fold usability.

--------------------------------------------------------------------------------

## 6. Things to Avoid

-   **Giant frosted boxes stamped over hero photography** or decorative status
    dots and floating tag pills cluttering focal artwork.
-   **Opaque warm-beige thumbnails inside cool snow/dark cards** causing harsh
    color-temperature seams.
-   **Crowded mobile header pill strips** competing with the primary CTA above
    the fold on `390x844` viewports.
-   **Filter-faked dark mode hero images** (`brightness(0.66)`): generate native
    dark lighting plates instead.
-   **Green/magenta chroma halos** from naive thresholding without interior
    color decontamination, or snowflakes overlapping foreground text.
-   **Typographic clutter:** Excessive middle-dots, em/en-dash overload, or
    pure `#000000` / `#ffffff` text tokens on textured photography.
