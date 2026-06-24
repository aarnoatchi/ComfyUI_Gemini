# Changelog

All notable changes to the **ComfyUI Gemini Nodes Suite** are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.6.0] - 2026-06-23
### Added
- **🔢 Gemini Select Image From List** — picks one image out of an image *list* by
  index while keeping that image's native dimensions. Uses `INPUT_IS_LIST`, so it
  works on lists of mixed-size images where batch-based selectors (essentials /
  `Bjornulf_SelectImageFromList`) can't. Outputs `selected_image`, `selected_index`
  (the clamped/wrapped index used), and `count`. `out_of_range` modes: `clamp`, `wrap`.
- **🧺 Gemini List → Batch (Padded)** — stacks a mixed-size image list into a real
  `[B, H, W, C]` batch *without* scaling, by pasting each image onto a canvas sized to
  the largest H×W (pad instead of resize/distort). Options: `pad_color`, `align`
  (`center` / `top-left`). Also returns `width`, `height`, `count`. Handles mixed
  channel counts (e.g. RGB + RGBA).
- **🧺 Gemini List Passthrough (keep dims)** — flattens the input into a clean image
  list and re-emits it *as a list* (`OUTPUT_IS_LIST`), so each image keeps its own
  dimensions. Also returns `count` (a plain `INT`).

### Notes
- These three nodes are local (no API call) and live under the
  `AI/Image Analysis/Google` category.
- Background: a ComfyUI IMAGE batch is a single tensor, so all images in a batch must
  share H×W. Mixed-size images must either stay a *list* (native sizes) or be made
  uniform (pad/resize) to become a *batch* — these nodes cover both paths.

## [2.5.0] - Local utility nodes
### Added
- 🔢 Image Select — pick one image from a batch by index.
- 🎚️ Mask Select — pick one mask from a batch by index.
- 🧩 Separate Mask Components — split a mask into its connected blobs.
- ✏️ Draw Diff Mask — turn a drawn-on shape into a mask by diffing two images.
- ✂️ Garment Auto Crop — auto-crop the backdrop around a garment (dark frames,
  color-matching charts, light-on-light garments).
- `scipy` dependency for the mask-component and garment-crop nodes.

## [2.1.0] - Auto-Fix
### Added
- Automatic library conflict resolution: detects and removes conflicting
  `google-generativeai`, auto-installs the correct `google-genai`.
- Self-healing installation for remote machines; emergency fix scripts.

## [2.0.0]
### Changed
- Complete rewrite using the correct `google-genai` library.
### Added
- `dotenv` support for secure API key management.
- Multiple image generation, improved error handling, and safety settings.

[Unreleased]: https://github.com/Niutonian/ComfyUI_Gemini/compare/v2.6.0...HEAD
[2.6.0]: https://github.com/Niutonian/ComfyUI_Gemini/releases/tag/v2.6.0
[2.5.0]: https://github.com/Niutonian/ComfyUI_Gemini/releases/tag/v2.5.0
[2.1.0]: https://github.com/Niutonian/ComfyUI_Gemini/releases/tag/v2.1.0
[2.0.0]: https://github.com/Niutonian/ComfyUI_Gemini/releases/tag/v2.0.0
