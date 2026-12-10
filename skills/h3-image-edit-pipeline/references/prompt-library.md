# 成品 Prompt 库

按「改动的类型」索引。全部是实测跑通过的原文，可直接复制改几个词。三段式骨架见 SKILL.md 第四节。

参数：画布 1792×1152（2 MP，按时画布算法得出）、`length=5`、8 步、euler/simple、CFG 1、video shift 12 / audio shift 3、seed 从 {42, 7, 1234, 2024, 31337} 里取。

---

## P1 撕裙（不露内衣）

用途：只把裙子做破，不下场任何内衣。关键是在最后一段明确「破口里看到的白蕾丝属于裙子本身」。

```
<Picture 1> is the only reference and the image to edit.

Change only the white lace princess skirt, and tear it up badly. A wide jagged rip runs down the
front of the skirt from her lap to the hem, splitting the fabric into ragged tatters. Long torn
strips of lace and silk of uneven lengths droop and dangle to the side, with frayed edges, loose
white threads, shredded tulle curling outward, and the frilled hem torn into sharp spikes. The red
satin ribbon at her waist is snapped in two and hangs loose over the ruin.

Everything else stays exactly as in the input: the same girl, long wavy brown hair, rose flower
crown, closed-eye expression, the same seated pose with one hand holding the glass of red drink,
the white lace bodice and puff sleeves, the floral decoration on the skirt train, the red
high-heeled shoes, the wooden bench, the cherry blossoms, the lantern side table, the plain white
background with falling petals, and the soft watercolor illustration style.

Important: every piece of white lace visible in the torn area belongs to the shredded skirt itself
(petticoat and lace layers of the same dress). It is not underwear, not lingerie, not a separate
garment. No new objects, no props, no extra skin beyond what the original shows.
```

实测：seed 1234 出「保守的侧开衩」——最可控，适合当后续步骤的底图；seed 42 出「正面大裂口」；seed 7 出「碎成尖刺状布条」——最有动感但露出面积最大。

---

## P2 把交叠的腿放开 + 露内裤（不改姿势骨架）

用途：内裤位置死活不对时的正解。交叠腿的原姿势下，胯部正面被压住，怎么改都只能露出「腿侧」，模型会画成袜套。

```
<Picture 1> is the only reference and the image to edit.

Keep everything identical: the same girl, long wavy brown hair, rose flower crown, closed-eye
expression, one hand holding the glass of red drink, the white lace bodice with puff sleeves, the
red satin ribbon at her waist, the floral decoration on the skirt train, the red high-heeled shoes,
the wooden bench, the cherry blossoms, the lantern side table, the plain white background with
falling petals, the soft watercolor illustration style, and the torn white lace skirt with its
jagged rip and hanging shredded strips.

Change only the position of her knees, and only that: she spreads her knees apart into a wide open
V. Both feet stay flat on the ground, the thighs separate, the space between her legs opens up
toward the viewer. Exactly two legs, two knees, two feet and two shoes: no third limb, no
duplicated thigh, no extra foot.

Because her knees are apart, the torn skirt falls open between her thighs and the space between her
legs is clear of fabric.

In that open space between her thighs, at her crotch, the deep red lace briefs she is wearing are
now clearly visible: dark crimson floral lace with a scalloped edge, a triangle front panel covering
her crotch, the waistband on her hips, the leg opening running across the top of her thigh. Only
that underwear sits on her hips and crotch: no lace bands around the thighs, no stockings, no garter
belt, no straps, no extra garments or props.
```

实测：seed 7 最好（V 形张开、内裤正片居中、两条腿正常）；seed 42 也合格但右半被裙布压住；seed 2024 出过三条腿。

---

## P3 道具完全藏在衣物下（只透轮廓）

用途：加道具但绝不能穿出布料。**不要**在 prompt 里写「能看到道具的某一部分」，那会直接导致整根外露。

```
Change only what sits under the lace of her briefs. A short, stout cylindrical vibrator is inside
her: the vaginal canal points upward, so the toy points downward, its body angling down along the
inside of her thigh. It is stubby, only about a quarter as long as her thigh is wide, thick as a
thumb, with a blunt rounded end.

The toy stays under the fabric: the whole front of the dark red lace briefs is lifted and tented
over it, the stretched crotch of the panties pulled down toward her thigh, the lace pattern
unbroken. The underwear is not torn, not pulled aside, not white.

At the leg opening on the thigh side, part of the toy can be seen: ... (删掉这一段即为「完全不外露」版本)

Nothing else changes: no toy in her hand, nothing on the bench, no other objects or props. The
stretched lace is soaked: a dark wet patch spreading over the tented panel, the surface glistening,
clear fluid beading at the lowest point and running down the inside of her thigh.
```

实测：写「part of the toy can be seen」→ 整根从布下钻出来（废稿）；改成 `no part of it comes out of the briefs anywhere — not at the waistband, not at the leg opening, not between the thighs` 才是对的。

---

## P4 只改局部时锁住衣物位置（肚脐锚点）

用途：模型总把内衣往下拉时。核心是用解剖锚点定义「不许动」，并把允许改动的范围收窄到一个硬币大小。

```
First and most important: the briefs stay in exactly the same place as in the input image. The
waistband sits at the same height on her hips, the lace covers the same amount of her hips and
lower belly, and the leg openings stay at the very top of both thighs — not mid-thigh. The panties
are not lowered by even a centimetre, not slid down, not peeled down, not rolled, not pulled aside,
not removed.

... [保留段同 P1]

Change only one small thing, a coin-sized area of the crotch panel low between her thighs, and only
how the lace meets the toy under it there. ...

Everywhere else the briefs stay absolutely unchanged: the front panel above the lifted spot is
smooth and flat, the waistband is a straight band under the navel, the lace on the hips is
undisturbed.
```

更强的锚点写法（把覆盖面积写死）：

```
The briefs must sit at the same height as in the input, and this is the most important thing: the
top edge of the briefs runs just below her navel, the dark red lace covers her whole lower belly
from the navel down to the hips, and the lace wraps around both hip bones and reaches the very top
of her thighs.
```

实测：5 个 seed 里约 2 个能同时满足「腰缘不动 + 布料贴合」，其余仍会掉到大腿根。

---

## P5 布料贴合质感（「兜住」而不是「塞了团棉花」）

用途：鼓包看着像气球、没有物体轮廓时，替换掉形状描述，改写成布料与物体的接触关系。

```
Change only how the fabric meets what is underneath it. The red lace clings to the small cylinder
under it and is moulded onto its shape, the way thin cloth is moulded over a bottle, or the way a
sheet is stretched over one finger pushing up from below. There is no air gap and no slack fabric:
the lace follows the curves of the toy exactly, so the toy's rounded silhouette is crisp and
readable through the cloth — a smooth clear outline of its curved side and its blunt end lifting the
fabric, a defined rim where the end of the toy presses the cloth into a taut dome, the lace strained
thin and glistening over the highest point, fine tension creases radiating outward from that peak,
the mesh of the lace visibly stretched and distorted where it is pulled tightest.

The fabric is held tight around the contact, then releases: just around the toy the lace falls back
onto her body and lies flat again, so the mound reads as something solid caught in the cloth, lifted
from inside and held in a sling, not as a loose round balloon and not as a smooth blob with no
structure.
```

实测：这一版把质感做出来了，但**同一轮里内裤腰缘会被拉低**——质感和位置在这个模型上是一对矛盾项，只能靠多 seed 碰运气，或者用合成（SKILL.md 第六节）。

---

## P6 只描述被 mask 的那一块（给合成用）

用途：用 `composite.py` 时，生成图只需要把目标区域画对，其余交给底图。

```
Repaint only the masked area, low between her thighs, and leave everything outside the mask
untouched.

Inside the masked area: ... [P5 的贴合描述]

The toy itself never shows: no part of it comes out of the fabric, no pink shaft and no tip is
visible, it is completely hidden.

The lace matches the surrounding briefs exactly: same dark crimson colour, same floral mesh pattern,
same lighting, the same three-quarter view and the same soft watercolor illustration style,
continuing seamlessly into the untouched lace around the mask.

The spot is soaked: a dark wet patch over the stretched lace, the surface shining, clear fluid
beading at its lowest edge and running down the inside of her thigh.
```

注：这条是给「正常重构 + 事后合成」用的，不是给模型 inpaint 用的（H3 没有 inpaint，见 SKILL.md 第八节）。
