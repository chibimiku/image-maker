# Seedream portrait and scene rendering

The official Seedream tab and `tools/seedream_gen.py` use the same assembler in `utils/seedream_style.py`.

Initialize the reference submodule with `git submodule update --init`. When `conf/config-styles.json` is absent, the App and Seedream CLI read the pinned submodule's preset table and reference images. Set `ARK_API_KEY` or configure the official API locally to make a live request.

For a new scene, the preset's full image guides the painted structure. The brief supplies the subject, setting, pose, framing and colours. Existing detail crops guide individual brush marks on the features present in the brief. The full image stays last, and its numbered role assigns it to visual treatment while Seedream builds the scene on a blank canvas.

`tonal-rendering.json` describes each preset's light and dark masses, saturation and temperature relationships, and contrast placement. The assembler applies these to the brief's local colours and lighting conditions. Named hues in the style prompt or full image act as examples for those relationships.

`style-features.json` adds each preset's distinctive rendering, such as transparent layers, printed pigment, or stylized 3D materials. In edits this treatment applies to the area the brief asks to change. For new scenes the bundled `motif_clauses` refine the preset's optional background and edge accents when its shared `motif_enabled` switch is on. A list under `seedream_generation.motif_clauses` takes precedence, with an empty list suppressing motifs for new scenes. Edits retain the shared motif configuration.

`portrait-rendering.json` supplies skin, eye and optional hair treatments by preset name. The rules apply to visible areas and follow the requested complexion, iris colour, expression and hairstyle. Custom presets with a full image inherit the same reference roles. They can supply extra guidance under `seedream_generation` in the local style table:

- `style_prompt`, `rendering_prompt` and `default_design_prompt` override the corresponding bundled values in `style-features.json`. Defaults only fill in details left open by the scene, such as Tinkle's straight-across fringe. An explicit hairstyle in the scene takes precedence.
- `skin_rendering_prompt` overrides the bundled skin treatment.
- `portrait_eye_prompt` overrides the bundled eye treatment. Existing `eye_rendering_prompt` is the fallback for presets without either. Seedream receives this near the start of the painting guidance. The grayscale face crop shows lid and lash strokes, iris values and catchlight shapes. The full reference shows colour separation and relative intensity. If the reference hides the iris or shows a closed eye, describe the visible linework and use a restrained treatment for irises requested by the scene.
- `scene_rendering_prompt` overrides the bundled scene treatment when one is provided.
- `tonal_rendering` overrides individual tone fields. Use `values` for light and dark masses, `colour` for relative saturation and temperature, and `contrast` for edge and contrast placement. Keep these descriptions independent of a particular scene or named palette.
- `feature_rendering_prompt` overrides the bundled distinctive rendering for new scenes and edits.
- `reference_detail_crops` overrides the enabled crop list for Seedream text-to-image requests. Use the same hash-bound crop format as the shared preset. Material crops retain their colour, face and hair crops use grayscale, and the full reference stays last.

A preset that disables style images receives its text treatment and no preset image attachments. A request with user images stays in edit mode. Its first attachment is the complete user image, and the new scene and portrait instructions are omitted.

## Automatic face guidance

In `portrait-rendering.json`, an `auto_face` object opts a full-length preset into separate instructions for head position, gaze and hair visibility. An empty object keeps the existing portrait treatment (TID). Sheya overrides the eyelid strokes for relaxed eyes. Ha9siro describes prismatic iris and hair highlights without treating the reference's obscured eye as part of the design. Local `portrait_eye_prompt` and `hair_rendering_prompt` take priority over these automatic cues.

This applies only to automatic Seedream generation with a face crop and no user images. Select `preset` to reproduce the previous full prompt. Manual sampling, hybrid generation, edits and the five existing drawing-signature presets keep their previous behavior.

The December 2026 paper-crane comparison used one first result per variant across five presets. Shortening every prompt reduced visible differences between several styles. Adding five cues recovered some highlights but sometimes changed the requested hairstyle or gaze. Keep the full prompts and existing reference sets. The scoped changes above address conflicting instructions. Their visual effect has yet to be measured separately.
