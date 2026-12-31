# Recipes

## Complete worked model: desk lamp

Note the pattern: dimensions first, positions computed from them, parts overlap slightly, one side built then mirrored, small parts last.

```python
# Articulated desk lamp, 0.20 w x 0.47 d x 0.52 h
BASE_R, BASE_H = 0.09, 0.022
PIVOT = (0, 0.05, 0.055)           # lower joint
ELBOW = (0, 0.17, 0.33)            # middle joint
HEAD = (0, -0.10, 0.47)            # upper joint, holds the shade

spec(size=(0.18, None, 0.52), parts={"Base": (0.18, 0.18, 0.022), "Shade": None, "ArmLow_L": None})
view(az=50, el=15)
studio("warm")

mat("Enamel", "paint", "#2E4A52", rough=0.35)
mat("Brass", "brass")
mat("Cord", "fabric", "#2A2A2C", scale=0.4)
mat("Rubber", "rubber")
mat("Inner", "paint", "#EFE9DC", rough=0.6)
mat("Bulb", "glow", "#FFD59A", glow=8)

with group("Base"):
    lathe("Base", [(BASE_R, 0), (BASE_R, 0.012), (BASE_R * 0.93, BASE_H), (0, BASE_H)], (0, 0.05, 0.002), "Enamel")
    cyl("BaseTrim", BASE_R + 0.0012, 0.003, (0, 0.05, 0.0085), "Brass")
    cyl("BasePad", BASE_R * 0.92, 0.004, (0, 0.05, 0.002), "Rubber")
    lathe("Stem", [(0.014, 0), (0.009, 0.01), (0.009, 0.034)], (0, 0.05, 0.022), "Brass")
    lathe("Switch", [(0.008, 0), (0.008, 0.005), (0.006, 0.008), (0, 0.009)], (0.05, 0.0, 0.0235), "Brass")

with group("Arms"):
    for nm, a, b in (("ArmLow", PIVOT, ELBOW), ("ArmTop", ELBOW, HEAD)):
        off = 0.011 if nm == "ArmLow" else 0.018
        tube(nm + "_L", [(-off, a[1], a[2]), (-off, b[1], b[2])], 0.0045, "Enamel")
        mirror(nm + "_L")
    for nm, p in (("Lower", PIVOT), ("Elbow", ELBOW), ("Upper", HEAD)):
        cyl("Joint" + nm, 0.013, 0.030, p, "Brass", axis="X")
        cyl("JointPin" + nm, 0.005, 0.052, p, "Brass", axis="X")
        bolt("JointNut" + nm + "_L", 0.008, (-0.024, p[1], p[2]), "-X", "Brass")
        mirror("JointNut" + nm + "_L")

with group("Head"):
    # built upright around x=y=0, opening down, then tilted into place as one unit
    lathe("Shade", [(0.082, 0), (0.078, 0.03), (0.055, 0.075), (0.028, 0.10), (0.024, 0.135)], (0, 0, 0), "Enamel", wall=0.002, smooth=True)
    lathe("ShadeLiner", [(0.0785, 0.002), (0.0745, 0.03), (0.0515, 0.075), (0.0245, 0.10)], (0, 0, 0), "Inner", wall=0.001, smooth=True)
    ring("ShadeRim", 0.081, 0.0022, (0, 0, 0), "Brass")
    cyl("Socket", 0.025, 0.045, (0, 0, 0.142), "Brass")
    radial(box("Vent_1", (0.002, 0.006, 0.020), (0.025, 0, 0.145), "Rubber"), 10)
    lathe("Bulb", [(0.012, 0.10), (0.016, 0.085), (0.028, 0.055), (0.022, 0.030), (0, 0.022)][::-1], (0, 0, 0), "Bulb", smooth=True)
    cyl("BulbCollar", 0.0135, 0.03, (0, 0, 0.11), "Brass")
    box("HeadBracket", (0.022, 0.012, 0.03), (0, 0.028, 0.145), "Brass")
    head = ["Shade", "ShadeLiner", "ShadeRim", "Socket", "Vent_*", "Bulb", "BulbCollar", "HeadBracket"]
    move(head, by=(HEAD[0], HEAD[1] - 0.032, HEAD[2] - 0.145), rot=(-28, 0, 0), about=(0, 0.032, 0.145))

with group("Cord"):
    tube("Cord", [(0, 0.135, 0.008), (0.02, 0.19, 0.004), (0.09, 0.24, 0.004), (0.06, 0.32, 0.004)], 0.003, "Cord")
    cyl("CordGrommet", 0.006, 0.012, (0, 0.138, 0.008), "Rubber", axis="Y")
```

## Right construction by subject

### Furniture
- Seat height 0.45, table height 0.74, chair overall 0.80-0.95, sofa seat depth 0.55, shelf depth 0.30, door 0.80 x 2.0.
- Legs taper (`box(..., taper=...)`, `lathe`, or `tube` with two radii) and lean outward 3-8 degrees. Straight square legs look cheap.
- Never one solid block: frame + panel + reveal gap (3 mm) + handle + feet. Drawer fronts are separate parts, 2-3 mm proud, with a gap all round.
- Upholstery is `cushion` or `box` with a large bevel, plus seams from thin `tube`s, plus buttons.
- Curved backrests: `loft` with axis "X", or a `plate` with a `curve(...)` outline.

### Vehicles
- Start with wheel diameter; a car is about 7 wheels long, 2.8 wide, 2.2 high (4.4 x 1.8 x 1.4 m, wheel 0.64).
- Body: `loft` along Y with 6-9 sections (nose, bonnet, windscreen base, doors, rear, tail), `power=3.5`. The cabin is a second, narrower loft in dark glass, sunk into the body; add roof and pillars in body colour.
- Wheel arches: `cut` the body with `cyl(axis="X")` 8% larger than the tyre. The wheel sits inside the arch.
- Wheel = tyre (`cyl` with `hole` and big bevel) + rim ring + `radial` spokes + hub + bolts. Build `_FL`, `mirror` it, then `copies` to the rear.
- Then lights (recessed, with a lens), grille, bumpers, mirrors, door seams (thin dark boxes or cuts), handles, plates, wipers.

### Animals
**Order: `head`, `body` for torso and legs, `fit`, and `fur` last.** Judge the CLAY tile before you add fur: hair hides nothing.
**Hero camera of an animal = the side of the photo**: `view(az=...)` between 0 and the direction the face looks to (nose right of the middle between the eyes = positive az), at most 5 degrees beyond. From any other side the face does not look like the photo any more.

1. **Photo.** Sharp, at least 1400 px, whole animal with paws **on open ground, no grass, leaves or snow in front of them**, head up, **mouth closed, both eyes open and visible**, face turned less than about 45 degrees, even light. Any background is fine.
   The animal may stand or sit at an angle to the camera: still `view="front"`. Turn the animal in the model, never the camera.
2. **Camera height.** People photograph animals from above. Far paws sitting higher in the picture than near ones = camera above: `reference(..., down=(8, -0.10))`.
   First number: degrees (5-15 usual, 0 = level). Second: the y of the front paws in your model. Too little `down` leaves paws hovering.
3. **Size.** `size` in `reference()` = real width of the animal in the photo. Check with the eyes: a cat's are about 0.040-0.048 apart, a fox's 0.061, a large dog's 0.065-0.075.
4. **Head.** `grid` crop of the face, then read both eye centres, the nose tip and both ear tips. `head("Head", "cat", eyes=..., nose=..., ears=...)` gives skull, eyes, lids, nose, ears, whiskers and the head's fur settings,
   turned and tilted as in the photo. **Always use `head` for these kinds**, never your own `body` head; every hand-made one so far had a ball skull and staring eyes. Kinds: `cat` (lynx, lion, tiger), `fox` (wolf, jackal), `dog` (bear, otter, seal). It prints `neck`: start the neck limb there.
   The iris colour is read from the photo: leave `iris=` out, typed colours come out lime green. Leave the eyes, lids and whiskers as they come; `open` 0.4-0.55 looks calm, above 0.6 stares. `ear_back="#2A1C16"` = ears that are dark behind (foxes have it by themselves).
   Do not give `ear_inner` or `ear_coat` unless the photo shows a very different colour: the hollow of the ear takes the photo colours and gets its long pale hairs by itself, when you call `fur("Head_Ear_*")` without a length.
5. **Body.** Rough is enough, but it must be **anatomy in depth**: `fit` moves the outline onto the photo, it cannot invent a leg or a haunch. **Torso, shoulders, belly, rump and thighs are ONE `body`** (many shapes in one call), with one `fur`: with thighs of their own the coat ends in a hard edge like an apron. Only front legs, feet and tail are parts of their own. Paws stand at z = 0.
6. **`fit("*", fur={...})`** in the fur file, after all parts and before any `fur`. It pulls the outline and the depth onto the photo, keeps the face, puts everything that lay on the floor in your model (paws, rump, tail: z near 0) back on the floor and gives sides the photo cannot see the colours next to them.
   Read `fit` in the build result: `outline_before` below 75 or `largest_move_mm` above a tenth of the height = a limb sits in the wrong place: fix `body`, not `fit`.
   Build rump, haunches and tail so that they touch z = 0, even if the photo seems to show them higher: that is only the camera looking down.
   `fit("*")` includes the head: never leave `Head_*` out, or its ears and unseen sides get no colours.
   The eyes of the photo are erased beside the eyes of the model. Still see a second, printed eye? Then `eyes=` was misread: `grid` crop of the face with `step=0.005`, read the centres of the pupils again.
7. **Fur.** Never give `count`. `fur("Head_Skin")` and `fur("Head_Ear_*")` without a length: built in. **Never replace the head's own hair** with a length or comb list, and add no `bare` spots at the eyes: every attempt gave bald pink skin around staring eyes. Only `ruff=` and one number as length are allowed.
   Do not reshape the built-in nose, lids or mouth either. For the rest use control points. Short coat (cat): chest 0.018, flank 0.014, legs 0.005-0.008, toes 0.003, tail 0.013.
   Long coat (fox, shepherd dog, wolf): chest 0.040, back 0.030, legs 0.008-0.016, tail 0.045. Hair grows from the nose backwards and down the body.

Coat materials: `mat("Coat", "fur", "#7D6C58", photo=1)`. Keep `photo=1`, no `fade` over it except for a dark or white tip that the photo does not show. The hex is for the sides the photo does not show: give it the colour of the flank (white legs: a white one). The kit then finds a matching patch in the photo.
Wrong patch on the back? `photo_rest=(left, bottom, right, top)` = a plain piece of flank in grid coordinates.

Complete worked example, a sitting tabby cat 0.42 m high (tested). For another animal keep the structure and change the numbers to your photo:

```python
# common.py
reference("refs/cat.jpg", view="front", size=0.335, down=(8.5, -0.10))
spec(size=(None, None, 0.42)); view(az=-3, el=6, lens=85, aspect=0.9); studio("light", backdrop=("#C9BBA8", "#A8A29A"))
for n in ("HeadCoat", "EarCoat", "Coat", "LegCoat"): mat(n, "fur", "#7D6C58", photo=1)
mat("TailCoat", "fur", "#5E5246", photo=1, fade=("T", "#14110F", 0.72, 0.80))        # dark tail tip
mat("EarSkin", "skin", "#A97F72", rough=0.6, photo=1, photo_rest=None)

# parts/head.py: all points read off mk.grid crops
head("Head", "cat", eyes=((-0.1022, 0.3345), (-0.0540, 0.3335)), nose=(-0.0785, 0.3035), y=-0.085, pupil_size=0.35, ear_inner="EarSkin", ear_coat="EarCoat")

# parts/torso.py
body("Torso_Skin", [
    limb((-0.030, 0.115, 0.062, 0.058), (-0.045, 0.085, 0.130, 0.060), (-0.068, 0.030, 0.200, 0.056), (-0.080, -0.015, 0.262, 0.048), (-0.079, -0.045, 0.310, 0.044)),   # rump, back, neck
    blob((-0.092, -0.035, 0.185), (0.120, 0.095, 0.130)),                                                                       # chest
    blob((-0.128, -0.020, 0.170), (0.050, 0.085, 0.110)), blob((-0.056, -0.020, 0.170), (0.050, 0.085, 0.110)),                 # shoulders
    blob((-0.090, 0.020, 0.105), (0.110, 0.130, 0.110)),                                                                        # belly
    blob((0.000, 0.060, 0.070), (0.075, 0.150, 0.130), rot=(15, 0, -10)), blob((-0.110, 0.070, 0.068), (0.075, 0.140, 0.125), rot=(15, 0, 10)),   # haunches
], "Coat", blend=0.030)
for tag, X in (("L", -0.106), ("R", -0.012)):                             # hind feet, flat on the floor beside the front paws
    body(f"Foot_{tag}", [limb((X + (0.012 if tag == "R" else -0.012), 0.030, 0.020, 0.018), (X, -0.030, 0.0135, 0.0130), (X, -0.052, 0.0125, 0.0130), wide=1.25)]
        + [blob((X + d, -0.068 + abs(d) * 0.35, 0.0090), (0.0108, 0.019, 0.0155), blend=0.0022) for d in (-0.0130, -0.0043, 0.0043, 0.0130)], "LegCoat", blend=0.012, detail=0.0010)

# parts/legs.py: shoulder, elbow, wrist, ankle, paw, four toes
for tag, X, U in (("L", -0.144, -0.132), ("R", -0.058, -0.056)):
    body(f"Leg_{tag}", [limb((U, -0.020, 0.185, 0.030), (X + 0.002, -0.048, 0.130, 0.0215), (X, -0.066, 0.080, 0.0165), (X, -0.074, 0.035, 0.0145), (X, -0.080, 0.018, 0.0145)),
        blob((X, -0.088, 0.0125), (0.036, 0.040, 0.024), blend=0.010)]
        + [blob((X + d, -0.106 + abs(d) * 0.35, 0.0095), (0.0112, 0.020, 0.0165), blend=0.0022) for d in (-0.0135, -0.0045, 0.0045, 0.0135)], "LegCoat", blend=0.016, detail=0.0010)

# parts/tail.py
tube("Tail_Core", [(0.005, 0.130, 0.022), (0.045, 0.135, 0.018), (0.090, 0.110, 0.016), (0.135, 0.075, 0.016), (0.158, 0.055, 0.015)], [0.014, 0.0125, 0.0125, 0.014, 0.007], "TailCoat")

# parts/fur.py: the last part. main.py: part("head", "torso", "legs", "tail", "fur")
L = [((-0.09, -0.08, 0.24), 0.020), ((-0.09, -0.08, 0.16), 0.018), ((-0.03, 0, 0.22), 0.015), ((0.03, 0.06, 0.08), 0.014), ((-0.15, 0.05, 0.10), 0.014), ((-0.07, 0.12, 0.15), 0.015)]
fit("*", fur={"Torso_Skin": L, "Leg_*": 0.005, "Foot_*": 0.0035, "Tail_Core": 0.013})      # the same lengths as below
fur("Head_Skin"); fur("Head_Ear_*")
fur("Torso_Skin", L, comb=[((-0.09, -0.08, 0.2), (0, -0.2, -1)), ((0.03, 0.05, 0.10), (0.15, 0.4, -0.9)), ((-0.15, 0.05, 0.10), (-0.15, 0.4, -0.9)), ((-0.07, 0.12, 0.15), (0, 0.4, -1))], lie=0.82, clump=0.35)
fur("Leg_*", [((-0.10, 0, 0.15), 0.008), ((-0.10, -0.07, 0.05), 0.0055), ((-0.10, -0.10, 0.01), 0.0028)], comb=[((-0.1, -0.05, 0.12), (0, 0.05, -1)), ((-0.1, -0.10, 0.02), (0, -0.8, -0.5))], lie=0.86, clump=0.25)
fur("Foot_*", 0.0035, comb=(0, -1, -0.1), lie=0.86, clump=0.2)
fur("Tail_Core", 0.013, comb=[((0.02, 0.13, 0.02), (1, 0, 0)), ((0.09, 0.11, 0.016), (0.8, -0.55, 0)), ((0.15, 0.06, 0.016), (0.8, -0.6, 0))], lie=0.72, clump=0.35)
```

Long coats (fox, wolf, shepherd dog): `lie=0.82, clump=0.35`; more clump gives a shaggy, wet outline. Bushy tail: `tube` radius 0.034, fur 0.036, `lie=0.80, clump=0.4`.

Body of a fox that sits sideways and looks over its shoulder, tail in front, rump at the right (photo 0.60 m wide, `down=(10, -0.10)`, tested). Head, legs and fur as above:

```python
body("Torso_Skin", [
    limb((0.215, 0.140, 0.095, 0.080), (0.180, 0.120, 0.190, 0.100), (0.100, 0.070, 0.270, 0.095), (0.020, 0.010, 0.330, 0.080), (-0.050, -0.020, 0.390, 0.068)),   # rump, back, neck
    blob((-0.060, -0.035, 0.300), (0.170, 0.140, 0.200)), blob((0.000, -0.020, 0.250), (0.120, 0.120, 0.180)), blob((0.080, 0.050, 0.180), (0.160, 0.150, 0.150)),     # chest, shoulder, belly
    blob((0.130, 0.010, 0.140), (0.230, 0.130, 0.220), rot=(0, 12, 0)), blob((0.210, 0.160, 0.110), (0.150, 0.130, 0.190)),                                           # haunch, rump
], "Coat", blend=0.04)
tube("Tail_Core", [(0.250, 0.110, 0.050), (0.190, 0.020, 0.050), (0.090, -0.075, 0.050), (-0.040, -0.130, 0.050), (-0.160, -0.150, 0.046), (-0.250, -0.150, 0.036), (-0.285, -0.150, 0.026)],
     [0.024, 0.030, 0.034, 0.036, 0.036, 0.026, 0.010], "TailCoat")
```
 Build the fur part with all skins as context: `mk.build(".../parts/fur.py", context=["head", "torso", "legs", "tail"], close=["Head_Skin@-15", "Leg_R@-15"])`.
Standing animal from the side: `head` only takes photos that show both eyes; for a pure profile build the head yourself.

**Only for animals that `head` does not know** (horse, rabbit, cow, elephant, mouse): build the head yourself with `body`, give `fit` the `pins` of eyes and nose, then as above. A long-snouted head as a pattern to change; it is built around 0,0,0 and moved into place with `move("Head_*", by=H, rot=(nod, tilt, turn), about=(0, 0, 0))`:

```python
body("Head_Skin", [
    blob((0, 0.015, 0.012), (0.106, 0.125, 0.092)), blob((0, -0.034, 0.006), (0.072, 0.075, 0.056)),       # skull, forehead that runs down to the muzzle
    blob((0.036, -0.004, -0.022), (0.062, 0.085, 0.064), pair=True),                                        # cheeks
    limb((0, -0.040, -0.016, 0.030), (0, -0.082, -0.036, 0.0185), (0, -0.112, -0.046, 0.0125), blend=0.018),   # muzzle
    blob((0.0085, -0.098, -0.052), (0.021, 0.040, 0.020), pair=True, blend=0.008),                          # whisker pads
    limb((0, -0.030, -0.054, 0.022), (0, -0.075, -0.064, 0.0115), (0, -0.102, -0.066, 0.0070), blend=0.008),   # lower jaw
    blob((0.030, -0.040, 0.021), (0.034, 0.030, 0.014), rot=(0, 14, 0), pair=True, blend=0.012),            # brows
    carve(limb((0.0004, -0.118, -0.060, 0.0014), (0.009, -0.104, -0.061, 0.0014), (0.017, -0.080, -0.057, 0.0012), pair=True), blend=0.002),  # mouth line
    carve(blob((0.031, -0.056, 0.001), (0.027, 0.022, 0.019), pair=True), blend=0.006),                     # eye sockets
], "HeadCoat", blend=0.028, detail=0.0013)
eye("Head_Eye", 0.0120, (-0.0305, -0.0445, 0.001), look=(-0.42, -1, 0), iris="#8A6A3A", pupil="round", iris_size=0.95, lid="Lid", open=0.50, tilt=14, pair=True)
ear("Head_Ear", (-0.050, 0.020, 0.022), (-0.103, 0.022, 0.128), 0.086, "EarCoat", cup=0.52, face=(-0.25, -1, 0.1), point=1.45, pair=True)
```

Prey animals have eyes at the sides (`look=(-1, -0.5, 0)`), hunters at the front. Hooves, claws, horns: `skin` or `tube` with radii, added after `fit`. Hair lengths near the nose 0.003, forehead 0.008, cheeks 0.015-0.03; `avoid=["Head_Eye*", "Head_Nose"]`.
A stuffed or plastic look has three usual causes: hair too long on face and legs, eyes too big or too wide open, no lower jaw.

Birds: `body` for head, breast and belly; feathers are `leaf` or `skin` blades in overlapping rows from tail to head, large on wing and tail, tiny on the breast. Fish and reptiles: `body`, `fit` without `fur`, plus a fine bump.

### People and stylised characters
- Adult human 7.5 heads tall, stylised figure 3-4 heads. Body, arms and hands are `body` shapes like above; hair on the head is `fur` with length 0.05-0.25 and high `clump`.
- **The face decides everything.** Spend a third of the script on it: brow, cheekbones, nose, lips and chin as blobs, `carve` for sockets and mouth, `eye` with `iris_size=0.5` and a `lid` in skin colour.
- Brows are short arches set HIGH and level or raised at the inner end (friendly). Sloping down to the nose = angry.
- Cartoon style: big eyes, 20-25% of the head width each, one big and one small highlight on the same side, short muzzle, smile with `tube(..., drape(...))`.
- Pose with a story: head slightly turned or tilted, weight on one leg. Avoid a stiff symmetrical front pose. Limbs need a bend: at least 3 points.
- Clothes are slightly larger `body` or `loft` shapes over the body, with hems (`tube` closed loops), buttons, belt.

### Buildings
- Storey 2.8-3.0 m, door 0.9 x 2.1, window sill at 0.9, wall 0.25-0.30 thick, roof overhang 0.3-0.5, stair riser 0.17.
- Walls are boxes with `cut` openings. Every window = recess + frame + mullions + glass + sill + lintel. Every door = frame + leaf with panels + handle + step.
- Pitched roof: two thick slabs meeting at a ridge cap, or `plate` triangles for gables plus rows of tiles. Add fascia, gutter, downpipe, chimney.
- Add a ground slab, path, and 2-3 planted items for scale. Use `studio("outdoor")`.

### Plants
- Trunk: `tube` with 5+ points, slight wander, radius tapering to 30%. Branches start INSIDE the trunk.
- Leaves: `leaf` in a loop with golden angle `i * 137.5`, size and tilt changing with i. Trees: make 2-3 leaf shapes and `scatter` them over hidden-size `ball` clumps (`min_up=-1`).
- Pot: `lathe` with `wall` and a rim; soil disc 1-2 cm below the rim.

### Food
- Nothing is perfectly round: use `rough_up` with small amounts, `fuse` for dough, `power` 2.2-2.6 for buns.
- Layer: base, filling that overhangs irregularly, sauce, toppings with `scatter`. Serve it on a plate or board.

### Electronics and appliances
- Housing is two shells with a visible 1 mm seam (thin dark box slightly inset), not one box.
- Screens are inset, dark glass over a thin glow panel. Buttons have a gap around them. Add ports, vents (rows of thin cuts), feet, logo, status light.

### Cameras, lenses, clocks, instruments
- Main photo: exactly from the front, camera level, lens mounted. Pass `height=` (body without knobs or with them, as in the photo). Seen from above, the top cover grows and the whole camera looks clumsy.
- Leather: `mat("Vulcanite", "leather", "#1C1C1E", photo=0.9)` on parts that lie exactly on the photo gives the real grain. Self-timer lever, buttons and screws on top: own metal material, positions from a grid crop.
- Write down as numbers before you build: height of base plate, leather and top cover; diameter and length of the lens from the maker's data; lens centre to body centre. The top cover of a rangefinder is low: about a quarter of the height.
- Body: `plate` with rounded ends (top view outline, `plane="XY"`) for base plate, leather-covered middle and top cover, each its own part with a 0.2 mm step between them. Leather: `mat(..., "leather", scale=0.5)`, slightly set back.
- A lens is a stack of rings along the axis. Everything around the glass needs a hole, or it covers the glass:

```python
lathe("Lens_Tube", [(0.0225, 0), (0.0240, 0.0006), (0.0240, 0.004), (0.0228, 0.0046), (0.0228, 0.040)], (0, -0.050, 0), "Chrome", axis="Y", hole=0.0195)
knurl("Lens_FocusRing", 0.0255, 0.009, (0, -0.038, 0), "Chrome", axis="Y", hole=0.021)
lathe("Lens_NameRing", [(0.0168, 0.0022), (0.0194, 0.0010), (0.0194, 0.0036), (0.0168, 0.0036)], (0, -0.050, 0), "Black", axis="Y", round=0, closed=True)
optic("Lens_Optic", 0.0160, (0, -0.0472, 0), "-Y", coating="violet", iris=0.6)
text("Lens_Name", "SUMMICRON 1:2/50", 0.0013, 0.0001, (0, -0.0486, 0), "WhiteInk", arc=0.0174, start=90)
```

- Windows: `window("Win_Finder", 0.0185, 0.0125, (0.048, FRONT_Y, 0.066), "Chrome")`: frame and dark domed glass in one call, placed ON the surface. Never a flat coloured panel, never a flat glass plate.
- Dials: `knurl` + a flat top disc + `text(..., face="top", arc=...)` with one number per call, turned with `start`.
- Chrome on cameras is satin: `mat("Chrome", "steel", "#C9C8C4", rough=0.28)`. Only lever edges and rings are mirror-bright.
- Black engraved letters: `mat("Ink", "ink", "#161616")`.

### Traced parts (tools, weapon props, instruments, bottles, shoes, anything with a side photo)
- `follow` gives the real edges, `trace` makes the solid, `press` stamps the ribs, `photo` brings the real surface. A curved rifle magazine, complete:

```python
F = follow((-0.018, 0.166), (-0.098, 0.050))          # front edge, top to bottom, two points read off the grid
R = follow((0.044, 0.166), (-0.069, 0.001))           # rear edge, same direction
F, R = [(F[0][0], 0.176)] + F, [(R[0][0], 0.176)] + R  # run up into the receiver
trace("Magazine_Body", F, R, 0.0265, "MagSteel", power=9, ends="cut",      # MagSteel: "blued", photo=0.75
      press=[rib(k, 0.10, 0.80, 0.0072, 0.0013) for k in (0.30, 0.45, 0.60, 0.75)]     # four even ribs, both sides
          + [rib(0.075, 0.08, 0.97, 0.0075, 0.0010), rib(0.93, 0.08, 0.97, 0.0080, 0.0011)]   # spines along the edges
          + [panel(0.16, 0.84, 0.865, 0.955, 0.0008)])                      # raised field at the bottom
```

- A wooden stock or grip: `trace("Grip_Wood", F, R, [(0, 0.030), (0.2, 0.029), (0.55, 0.033), (0.85, 0.034), (1, 0.031)], "Walnut", power=2.9)` with F and R from `follow` and `photo=0.9` in the material.
- Measure ribs, pins and slots on a close `grid` crop, so that they lie on those in the photo.
- Check `compare_image`: photo and model must look like the same object. Everything seen twice is a detail in the wrong place.
- Machined bodies: `plate(outline, thickness, plane="XZ")` with the traced outline, then `cut` recesses 1-2 mm deep, then raised panels, then pins and rivets.
- Sheet-metal covers (dust cover, bonnet, lid): the real side profile with its corners, `smooth=False, ends="cut", power=3.2`, ribs with `press`.
  Only the upper half shows, so put `edge_b` as far below the joint as the top is above it and let the body hide it:
  `trace("Cover", [(-0.19, 0.223), (-0.167, 0.2485), (-0.160, 0.2506), (0.043, 0.2506)], [(-0.19, 0.213), (0.043, 0.213)], 0.040, "CoverSteel", power=3.2, smooth=False, ends="cut", press=[rib(0.33, 0.16, 0.93, 0.0045, 0.0011)])`
- Neighbouring metal parts were made in different ways, so give them slightly different steels: cover `#34363A`, body `#4A4C50`, magazine `#55575A`, small pins `#6A6D71`.
- Round stock (barrels, rods, tubes): `lathe` along the axis with every step in diameter in the profile, not one plain `cyl`.
- Wooden grips and handguards: `trace` with a changing `depth` list and `power` 2.5-3.5. Add the metal ferrules, bands and screws as separate parts.
- Few points: a straight stretch needs only its two ends. Every extra point adds a wobble.
- Pressed ribs, grooves and lines: make the whole row in one loop, all the same length and radius. Do not patch single ribs later.

## Snippets

Recessed panel: `cut("Door", box("c", (0.3, 0.02, 0.5), (0, -0.21, 0.5)))` where the cutter straddles the front face.

Vent slots: `for i in range(8): cut("Case", box("c", (0.08, 0.02, 0.004), (0, -0.10, 0.10 + i * 0.010), bevel=0))`

Panel seam around a body: `box("Seam", (W - 0.002, D - 0.002, 0.0015), (0, 0, z), "Black", bevel=0)` between two shells that leave a 1.5 mm gap.

Row of evenly spaced slats: `for i in range(n): box(f"Slat_{i+1}", (w, t, h), (-W/2 + w/2 + i * (W - w) / (n - 1), 0, z), "Oak")`

Four legs: build `Leg_FL`, `mirror("Leg_FL")`, then `mirror("Leg_F*", "Y")` gives `Leg_BL` and `Leg_BR`.

A custom shape with `skin` (a pointed ear; the same pattern makes blades, fins, petals, stocks):

```python
def ear_rings(cx, z0, height, width, thick, lean=0.02, n=32, rows=28):
    rings = []
    for i in range(rows):
        t = i / (rows - 1)                                  # 0 = base, 1 = tip
        w = width / 2 * (1 - t ** 1.75) ** 0.7 + 1e-4       # leaf-shaped outline
        d = thick / 2 * (1 - t ** 1.3) ** 0.5 + 1e-4
        rings.append([(cx - lean * t + w * math.cos(a), d * math.sin(a), z0 + height * t)
                      for a in np.linspace(0, 2 * math.pi, n, endpoint=False)])
    return rings
skin("Ear_L", ear_rings(-0.07, 0.17, 0.17, 0.10, 0.03), "EarFur")
mirror("Ear_L")
```

Stitching: `radial` or a loop of tiny `tube`s 4 mm long, 2 mm apart, 0.4 mm radius, along the seam.
