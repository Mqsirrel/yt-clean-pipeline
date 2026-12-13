# Prompt Recipes & Chroma Guidelines for YT Clean PWA

Keep image prompts **short, concrete, and spatially explicit** (`2-4` crisp
sentences; specify calm copy zones and outer-margin anchors before artistic
detail).

--------------------------------------------------------------------------------

## 1. Style Anchors by Theme State

Match lighting temperature and surface value directly to each PWA theme state so
text contrast stays natural without muddy overlays:

-   **Light Studio (`#FAF9F5`):** `"minimalist tactile architectural audio studio in pale warm limestone and matte cream plaster (#FAF9F5 tone), soft morning raking light from upper left, subtle warm wood louver shadows"`
-   **Dark Studio (`#1B1A18`):** `"nocturnal matte warm charcoal-obsidian acoustic studio (#1B1A18 tone), deep shadow falloff, subtle indirect warm amber-terracotta architectural glow along the lower perimeter"`
-   **Snow Light (`#F3F7FB`):** `"crisp Nordic winter acoustic studio in pale ice-tinted alabaster plaster (#F3F7FB tone), clean diffused winter skylight, subtle frosted aluminum architectural shadow lines"`
-   **Snow Dark (`#0F1722`):** `"midnight Nordic acoustic room in deep twilight indigo-slate matte plaster (#0F1722 tone), calm twilight negative space, subtle cool glacier-blue architectural rim glow along the lower wall"`

--------------------------------------------------------------------------------

## 2. Prompt Patterns (`image-generator` Subagent)

### Opaque `16:9` Theme-Native `z-scene` Plate
> `Edge-to-edge 16:9 [Style Anchor]. Keep the entire upper 68% completely calm, uniform, uncluttered matte wall plaster matching the exact theme luminance with zero artwork, cables, lamps, or hard dark edges so crisp display and body typography read effortlessly. Along the lower 28% near the bottom border only, place subtle out-of-focus architectural acoustic ribbing and soft indirect grazing light. No centered objects, no text, no logos.`

### Bottom-Anchored `16:9` Midground Console (`z-mid` on `#00FF00` Chroma)
> `16:9 industrial-design product photograph on a completely uniform flat pure bright chroma-key green (#00FF00) background with zero green light reflection on the hardware. Positioned strictly along the lower 36% of the frame and bleeding cleanly off the bottom edge, a minimalist low-profile [material palette] desktop audio mastering console with fine vertical acoustic vents and a subtle knurled rotary dial, shot straight-on at a calm studio elevation with directional light from upper left. Leave the entire upper 64% empty solid #00FF00 green with zero cast shadows on the backdrop, no text, no screens, and no logos.`

### Symmetrical `16:9` Near-Lens Outer-Flank Frame (`z-near` on `#00FF00` Chroma)
> `16:9 close-up foreground framing photograph on a completely uniform flat pure bright chroma-key green (#00FF00) background. Strictly along the outer left 14% edge and outer right 14% edge only (bleeding cleanly off the left, right, and bottom borders), near-lens softly out-of-focus [walnut/charcoal OR frosted-silver/slate] vertical acoustic studio baffle fins with clean dark natural edges and zero white rim light. Leave the entire center 72% and top center completely empty, flat solid #00FF00 green. No horizontal top beam, no text.`

### Centered `1:1` Transparent Studio Object (`preset-*`, `processing-*`, `empty-library`)
> Choose `--key green` (`#00FF00`) for neutral, dark, silver, or terracotta hardware.
> Choose `--key magenta` (`#FF00FF`) whenever **muted sage-green acoustic felt** appears so green-channel matting never erodes the felt!
>
> `Centered 1:1 macro industrial-design product photograph on a completely uniform flat pure bright [green #00FF00 OR magenta #FF00FF] studio backdrop with zero [green/pink] bounce light on the object: a compact tactile [studio hardware subject], photographed at a crisp three-quarter studio elevation with clean contact self-shadow only on the object. Leave generous empty [chroma] margin around all four sides so zero parts touch the image border, with no table surface, no horizon line, and no text or logos.`

--------------------------------------------------------------------------------

## 3. Quick Troubleshooting

Symptom | Fix
:--- | :---
Green or pink halo around cutout hairlines/edges | Run `matte_rgba.py chroma` with higher `--soft-lo` / `--soft-hi`, pass `--bleed R,G,B` matching the theme or neutral charcoal, and ensure distance-based interior RGB decontamination is active.
Green chroma eats sage-green felt (`preset-voice-sfx`) | Re-generate that asset on `#FF00FF` pure magenta and run `matte_rgba.py chroma --key magenta`.
Upper copy pocket fails `bg_std <= 0.20` or contrast ratio | Re-generate `z-scene` specifying completely uniform matte wall across upper 68%, or add a subtle feathered `radial-gradient(closest-side, ...)` behind the text container in CSS.
Left/right seam shows when hovering near viewport edges | Ensure `z-near` bleeds solidly past both outer 4px margins (`inspect-alpha` -> `anchored outer borders: left, right`) and wrap it in `.yt-plane-near` (`scale(1.08)` overscan).
