# Seedream portrait and scene rendering

The official Seedream tab and `tools/seedream_gen.py` use the same assembler in `utils/seedream_style.py`.

For a new scene, the preset's full image guides the painted structure. The brief supplies the subject, setting, pose, framing and colours. Existing detail crops guide individual brush marks on the features present in the brief. The full image stays last, and its numbered role assigns it to visual treatment while Seedream builds the scene on a blank canvas.

`tonal-rendering.json` describes each preset's light and dark masses, saturation and temperature relationships, and contrast placement. The assembler applies these to the brief's local colours and lighting conditions. Named hues in the style prompt or full image act as examples for those relationships.

`portrait-rendering.json` supplies skin and eye treatments for the enabled presets identified by name. The rules only apply to visible areas and use the subject's specified complexion, iris colour and expression. Custom presets with a full image inherit the same reference roles. They can supply extra guidance under `seedream_generation` in the local style table:

- `skin_rendering_prompt` overrides the bundled skin treatment.
- `portrait_eye_prompt` overrides the bundled eye treatment. Existing `eye_rendering_prompt` is the fallback for presets without either.
- `scene_rendering_prompt` overrides the bundled scene treatment when one is provided.
- `tonal_rendering` overrides individual tone fields. Use `values` for light and dark masses, `colour` for relative saturation and temperature, and `contrast` for edge and contrast placement. Keep these descriptions independent of a particular scene or named palette.

A preset that disables style images receives its text treatment and no preset image attachments. A request with user images stays in edit mode. Its first attachment is the complete user image, and the new scene and portrait instructions are omitted.
