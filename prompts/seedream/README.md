# Seedream portrait and scene rendering

The official Seedream tab and `tools/seedream_gen.py` use the same assembler in `utils/seedream_style.py`.

For a new scene, the preset's full image guides the painted structure of the scene. The brief supplies the subject, setting, pose, framing and colours. Existing detail crops guide individual brush marks. The full image stays last, and its numbered role tells Seedream to use it as the painting canvas.

`portrait-rendering.json` supplies skin and eye treatments for the enabled presets identified by name. The rules only apply to visible areas and use the subject's specified complexion, iris colour and expression. Custom presets with a full image inherit the same reference roles. They can supply extra guidance under `seedream_generation` in the local style table:

- `skin_rendering_prompt` overrides the bundled skin treatment.
- `portrait_eye_prompt` overrides the bundled eye treatment. Existing `eye_rendering_prompt` is the fallback for presets without either.
- `scene_rendering_prompt` overrides the bundled scene treatment when one is provided.

A preset that disables style images receives its text treatment and no preset image attachments. A request with user images stays in edit mode. Its first attachment is the complete user image, and the new scene and portrait instructions are omitted.
