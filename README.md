# Forge Model Save Preset v1.0.0

Extension for Forge Neo (Haoming02/sd-webui-forge-classic, neo branch).
No dependency installation. No edits to Forge source files.

## Install
Extract the `Forge-Model-Save-Preset` folder into `webui/extensions/` and fully restart Forge.
Open Settings → Model Save Preset, select parameters and Apply settings.

## Behavior
A successful generation creates `<checkpoint filename>.settings.json` beside the actual checkpoint, resolving symbolic links. Later successful generations update only the enabled keys; unchanged data is not rewritten. Txt2Img and Img2Img use separate sections; VAE/Text Encoder and Diffusion in Low Bits are shared. Disabled keys remain in existing JSON but are neither applied nor updated. Delete a sidecar to reset an individual model. Existing malformed or unfamiliar sidecars are preserved. No checkpoint is edited.

Default enabled: sampler, scheduler, steps, CFG, Shift/Distilled CFG, Img2Img denoise, VAE/Text Encoder. Other options are opt-in. The Shift and Distilled CFG slider is shared in Neo. Missing module files are ignored as a group rather than silently changing the selected encoders.

Manual checkpoint selection restores recognized controls. Native UI preset changes and startup restore the fields present in Neo's native preset update (including the combined VAE/TE and dtype selectors). Additional fields such as prompts and denoise restore on manual checkpoint selection, not necessarily on startup/preset switches. Inpaint shares Img2Img. The extension uses runtime wrappers of Neo's `forge_main_entry` and `on_preset_change`; no core files are patched. API/temporary overrides/XYZ/internal passes are excluded on a best-effort basis, not yet tested on live Forge. Do not use concurrent generations from multiple Forge copies with the same model if you need guaranteed merging across processes: writes are atomic but last writer can win. Checkpoint folder must be writable.

## First test
1. Install in one Forge copy; restart completely.
2. Select a model, set steps/sampler/CFG, generate successfully. Check the sidecar.
3. Select a second model and generate with different settings.
4. Return to the first model and verify settings in the UI.
5. Change steps and generate; check that JSON updates. Cancel another run; check that JSON does not change.
6. Test changing preset, restarting, and Img2Img separately.

Unit tests (mocked Forge/Gradio): `python -m unittest discover -s tests -v`. Tested: JSON merge, no-op writes, invalid JSON, exact checkpoint matching, module validation, value validation, successful/cancelled generation, preset updates. The original v0.1.0 was confirmed working by the developer in Forge Neo. The renamed v1.0.0 has passed mocked unit tests; broader live testing remains pending. If startup reports an incompatibility, disable/remove the extension and restart; sidecars remain harmless.

## Upgrade from Model Memory
Remove or move the old `Forge-Model-Memory` extension outside `extensions` before installing this version. Do not run both at once. Existing options and checkpoint sidecars remain compatible.
