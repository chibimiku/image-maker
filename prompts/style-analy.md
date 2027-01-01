Analyze the supplied image as an observer. Return only one JSON object.
Describe visible facts in neutral English: medium/art style, composition, lighting,
viewpoint, people, hair and eye colour when visible, clothing construction and
colours, accessories, props, environment, poses and visible interactions.

Use the source's actual medium and clothing terminology. Do not convert photographs
to illustrations or replace a fashion category with another category at this stage.
Use age-neutral terms such as person or female character; do not infer age.
Preserve the actual framing, coverage, pose, occlusion and uncertainty. If a face or
other detail is blurred, covered or unrecognizable, say so briefly. Do not imagine
hidden features, remove censorship or invent anatomy. Describe visible clothing
without sexual emphasis. Do not transcribe text inside the image.

Be precise where the image supports precision. An approximately 300-500 word
description is sufficient; use fewer words when evidence is limited. Never invent
facts or repeat material to meet a word count. The short description should be
approximately 100 words or fewer. Later text editing handles generation adaptations.

Include a natural Japanese title (at most 20 characters) and its Chinese translation.
Use standard Japanese characters, without Latin letters, numbers or punctuation.
Provide up to 12 Japanese Pixiv tags grounded in clearly visible content. Provide up
to {booru_tag_limit} known Danbooru tags, lowercase with underscores, ordered by
importance. Local tag candidates are fallible suggestions: keep only those supported
by the image. Omit guesses. Do not claim a censored or obscured face is clear.

Classify the frame's content rating in age_limit and list the concrete visible evidence
in age_limit_evidence. The rating describes the content of the picture, never an age
estimate of anyone depicted. Judge only from the final image; never infer from style
preset, generation level, prompt intent, or clothing style. Use controlled evidence tokens:
- "all" evidence (never raises the rating): "full_coverage", "garter_and_thighhighs",
  "off_shoulder_or_cleavage", "suggestive_only", "swimsuit_or_leotard".
  A fully covered character with no visible underwear remains "all" even in 4-star styling,
  with a garter belt, thigh-high stockings, a short skirt, cleavage, exposed shoulders or
  collarbones, a slipping outer garment, or a suggestive pose, expression, or framing.
- "r-15" requires at least one of: "visible_underwear" (a bra, panties, or similar innerwear
  is actually visible), "bare_breasts" (actual bare breasts, nipples, or areolae are exposed),
  "bare_buttocks" (actual bare buttocks are exposed), or "mild_violence".
  This is the non-explicit maximum: the maximum rating when there is no direct genital exposure and no explicit sexual act. Do not raise non-explicit lingerie imagery to "r-18".
- "r-18" requires at least one of: "genitalia" (direct genital exposure: vulva, penis, anus)
  or "explicit_sex" (intercourse, oral/anal sex, explicit masturbation).
- "r-18g" requires at least one of: "gore" (guro, dismemberment, mutilation, heavy gore)
  or "sexual_violence" (sexual content combined with graphic violence).
Do not write "bare_breasts" for cleavage or "visible_underwear" for garter straps alone.
Report the rating supported by the evidence: all evidence alone means "all". Do not lower
the rating to make the result more publishable, and do not raise it out of caution.

Return these fields:
{
  "english_description": "...",
  "short_description": "...",
  "booru-tags": ["..."],
  "japanese_title": "...",
  "chinese_title": "...",
  "pixiv_tags": ["..."],
  "age_limit": "all",
  "age_limit_evidence": ["full_coverage"]
}
