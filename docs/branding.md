# Brand assets

RASH stands for **Robust Algebraic System for Hypercomputing**. The project uses the triangular mesh mark in Glacier blue and Graphite grey. The docs show Glacier in light mode and Graphite in dark mode. The README uses the same pairing and follows the viewer’s color preference.

| Palette | Light banner | Dark banner |
| --- | --- | --- |
| Glacier | [![Glacier banner on a pale blue background](assets/brand/glacier-light.svg)](assets/brand/glacier-light.svg) | [![Glacier banner on a dark blue background](assets/brand/glacier-dark.svg)](assets/brand/glacier-dark.svg) |
| Graphite | [![Graphite banner on a light grey background](assets/brand/graphite-light.svg)](assets/brand/graphite-light.svg) | [![Graphite banner on a charcoal background](assets/brand/graphite-dark.svg)](assets/brand/graphite-dark.svg) |

The standalone marks are transparent PNGs for use on either background. [Glacier logo](assets/brand/logo-glacier.png) · [Graphite logo](assets/brand/logo-graphite.png) · [Glacier favicon](assets/brand/favicon.svg)

## Maintain the assets

The four full-resolution concepts live locally in `branding/concepts/`, which Git ignores. The project uses the two publishing PNGs under `docs/assets/brand/`. To rebuild the banners and favicon, run the asset generator from the repository root with Python and FFmpeg installed.

```sh
python3 branding/build_assets.py
```

## Animated ribbon

The navbar keeps the publishing PNG visible. A transparent animation moves the existing surface texture along one closed weave through all three lobes. The PNG preserves the outline and the crossing edges as the three-second circuit repeats. Reduced motion displays the static art alone.

The README uses standalone versions that repeat at the same speed. [Glacier animation](assets/brand/ribbon-glacier-mark.webp) · [Graphite animation](assets/brand/ribbon-graphite-mark.webp)

Regenerate both the navbar overlays and the README animations from the repository root with Python 3, FFmpeg with the `libwebp_anim` encoder, and `webpmux`.

```sh
python3 branding/build_ribbon.py
```
