# Recipes

Sorted by how things are MADE, not by what they are. Most subjects need two or three of these sections. No section gives you sizes: look them up and measure them.

## One complete script, for the syntax

It is no real thing: a sample block that uses most calls once. Learn the calls and the pattern from it, never the shapes, the numbers or the surfaces.
With a photo, sizes and outlines come from `grid`, `follow` and `cutout`, surfaces from `mk.swatch`.

The pattern: dimensions first, positions computed from them, parts overlap slightly, one side built then mirrored, small parts last.

```python
W, D, H = 0.240, 0.140, 0.120                                # overall size of the block
FOOT_H, SPLIT, FRONT = 0.012, 0.075, -D / 2                  # shared heights: every part that meets there uses them
KNOB = (-0.060, 0.045)                                        # (x, z) on the front

spec(size=(None, None, None), parts={"Case_Low": (W, D, None)})
view(az=28, el=16)
mat("COATED", "#5B6266", rough=0.45, lacquer=0.4, wear=0.25, under="#8A8C8E", under_metal=1, dirt=0.3)     # a coated surface, rubbed bare at the edges
mat("BARE", "#A8A49A", metal=1, rough=0.35, wear=0.2, dirt=0.3)                                              # bare metal
mat("DULL", "#26272A", rough=0.8, layers=[layer("dot", 0.0008, relief=0.00005, cover=0.5)])                   # dark and dull, fine grain
mat("FIBRES", "#7C6A58", rough=0.6, layers=[layer("streak", (0.12, 0.002), "#54453A", amount=0.6, relief=-0.0001), layer("cloud", 0.05, "#655546", amount=0.4)])
mat("LETTERS", "#D8D4C8", rough=0.9)
studio(contrast=0.5)

with group("Case"):
    box("Case_Low", (W, D, SPLIT - FOOT_H), (0, 0, FOOT_H), "COATED", bevel=0.004, anchor="bottom")
    box("Case_Seam", (W - 0.004, D - 0.004, 0.004), (0, 0, SPLIT), "DULL", bevel=0)                           # the gap between two shells
    plate("Case_Top", rrect(W, D, 0.018), H - SPLIT - 0.0015, (0, 0, (H + SPLIT + 0.0015) / 2), "FIBRES", bevel=0.003)
    cut("Case_Low", box("c", (0.080, 0.010, 0.034), (0.055, FRONT, 0.045), bevel=0.002))                       # a recess in the front
    for i in range(6):
        cut("Case_Low", box("c", (0.004, 0.030, 0.024), (0.030 + i * 0.010, FRONT, 0.045), bevel=0))            # a row of slots in it

with group("Knob"):
    ring("Knob_Collar", 0.0215, 0.0016, (KNOB[0], FRONT - 0.0005, KNOB[1]), "BARE", axis="Y")
    lathe("Knob_Body", [(0.0200, 0), (0.0200, 0.004), (0.0165, 0.006), (0.0160, 0.016), (0.0145, 0.018), (0, 0.0185)], (KNOB[0], FRONT + 0.001, KNOB[1]), "DULL", axis="-Y")   # every step of the diameter in one profile
    box("Knob_Mark", (0.0012, 0.0006, 0.010), (KNOB[0], FRONT - 0.0176, KNOB[1] + 0.008), "LETTERS", bevel=0)
    text("Knob_Text", "0 1 2 3", 0.005, 0.0001, (KNOB[0], FRONT, KNOB[1]), "LETTERS", arc=0.027, start=90)

with group("Side"):
    tube("Side_Bar_L", [(-W / 2 + 0.002, -0.040, 0.050), (-W / 2 - 0.022, -0.040, 0.050), (-W / 2 - 0.022, 0.040, 0.050), (-W / 2 + 0.002, 0.040, 0.050)], 0.0045, "BARE", bend=0.012)
    for y in (-0.040, 0.040):
        cyl(f"Side_Flange{'F' if y < 0 else 'B'}_L", 0.009, 0.003, (-W / 2 - 0.001, y, 0.050), "BARE", axis="X")
    mirror("Side_*_L")                                                                                          # makes the right side

with group("Small"):
    cyl("Small_Foot_FL", 0.011, FOOT_H + 0.002, (-W / 2 + 0.025, FRONT + 0.025, 0), "DULL", anchor="bottom")
    mirror("Small_Foot_FL"); mirror("Small_Foot_F*", "Y")                                                        # one built, four there
    copies(bolt("Small_Screw_1", 0.0035, (-W / 2 + 0.012, FRONT, FOOT_H + 0.010), "-Y", "BARE", kind="slot"), [(W - 0.024, 0, 0), (0, 0, 0.042), (W - 0.024, 0, 0.042)])
```

## Assembled from parts (furniture, housings, machines, buildings, devices)

- Look for the parts it was put together from, and build those: frame, panel, leaf, cover, foot. One solid block with lines on it is always wrong.
- Between two parts there is a gap, a step or a trim. Measure its width in a close photo. Panels stand proud or sit back, never exactly level.
- Every opening is a stack: hole (`cut`), edge or frame around it, then what is inside, set back.
- Shells are two halves with a seam: two bodies with a small gap and a thin dark box inside it.
- Uprights, legs and walls often lean or taper a little. Measure top and bottom.
- Things that repeat (slats, slots, steps, tiles, spokes): count them, build one, then a loop, `copies` or `radial`.
- What it stands on, hangs on or is opened with belongs to it: feet, hinges, handles, latches, cables, screws.
- Large smooth bodies: `loft` with 6-9 measured sections; openings cut in; glazed areas are a second, slightly smaller body of dark clear material sunk into the first.
- Things that roll: outer ring (`cyl` with `hole`), rim (`ring`), `radial` spokes or a dished `lathe`, hub, bolts. Cut the space for them larger than they are.
- Padded things: `cushion`, or `box` with a large bevel, with seams from thin `tube`s laid on with `drape`.
- Screens and lights: set back, dark clear pane over a thin glowing panel, a gap around every button.

## Traced from the photo (anything with a clear side view)

- `follow` gives the real edges, `trace` makes the solid, `press` stamps the ribs, `photo` brings the real surface. A pressed part with ribs, the pattern (points are (x, z), two per edge, read off the grid):

```python
A = follow(EDGE_A_START, EDGE_A_END)
B = follow(EDGE_B_START, EDGE_B_END)                    # the opposite edge, same direction
A, B = [(A[0][0], Z_INSIDE)] + A, [(B[0][0], Z_INSIDE)] + B      # run it a few mm into its neighbour
trace("NAME_Body", A, B, THICKNESS, "SURFACE", power=9, ends="cut",
      press=[rib(k, T_START, T_END, RIB_WIDTH, RIB_HEIGHT) for k in RIB_PLACES]       # k = 0 at edge A .. 1 at edge B, t = 0 .. 1 along the part
          + [panel(K0, K1, T0, T1, FIELD_HEIGHT)])                                      # raised (+) or sunk (-) field
```

- Carved or moulded parts: the same `trace` with a list of thicknesses, measured in a photo from above: `[(0, D0), (0.3, D1), (0.7, D2), (1, D3)]`, `power` 2.5-3.5, with `photo=0.9`.
- Measure ribs, pins and slots on a close `grid` crop, so that they lie on those in the photo.
- Check `compare_image`: photo and model must look like the same object. Everything seen twice is a detail in the wrong place.
- Milled bodies: `plate(outline, thickness, plane="XZ")` with the traced outline, then `cut` recesses, then raised panels, then pins and rivets.
- Sheet-metal covers: the real side profile with its corners, `smooth=False, ends="cut", power=3.2`, ribs with `press`.
  Only the upper half shows, so put `edge_b` as far below the joint as the top is above it and let the body hide it.
- Few points: a straight stretch needs only its two ends. Every extra point adds a wobble.
- Pressed ribs, grooves and lines: make the whole row in one loop, all the same length and radius. Do not patch single ribs later.

## Measuring on an angled photo

`angle(photo, seen=...)` is enough to compare. With points it also measures lengths that no data sheet gives. `mk.grid(photo, pixels=True)`, zoom into every corner with `box=`, and write down 8-12 points as `((x, y, z), (px, py))`.
A number you do not know gets a name in quotes, and the kit measures it. The same name means the same number, a minus its mirror image, so left and right end of one edge are the best points:

```python
angle("refs/<photo>.jpg", points=[
    (("-w", -DEPTH / 2, "h1"), (<px>, <py>)), (("w", -DEPTH / 2, "h1"), (<px>, <py>)),     # left and right end of the lower front edge: half width w and height h1 are measured
    (("-w", DEPTH / 2, "h1"), (<px>, <py>)),                                               # the same edge at the back: gives the depth its scale
    ((0, "y2", HEIGHT), (<px>, <py>)),                                                     # the highest point, in the middle
    ...], seen=(<az>, <el>))
```

- Put it below `spec(size=...)`: nothing can lie outside the known size, that rules out false solutions. Pixels of the object itself, not of a cable, strap or shadow in front of it.
- A point with an unknown depth AND an unknown height hardly helps. Have at least four points with only one name or none, at different heights and depths.
- Type only numbers that you really know: usually overall width, height, depth. **Know exactly what a data sheet measured** (body alone or with everything that sticks out). In doubt give it a name.
- Then `mk.grid(project, photo=1)`. Every red ring must sit on its green cross, and the box must stand around the object like a crate. Whole groups of points off? Then a size you typed is wrong: replace it by a name and look again.
- `wrong_points` names a point that does not fit the others, and where it should be. "NOT CERTAIN" = a second camera place fits too: give `seen` and replace names by numbers.
- `measured` gives the numbers with their uncertainty. Put them into `common.py`. NOT RELIABLE = add points nearby.
- `mk.grid(project, y=<depth of a flat side>)` straightens that side: read positions of everything that lies in it. This works without points too: roughly from `spec(size=...)` alone, exactly after the first build of `main.py`. Read a dial, a door or a drawer front off this picture instead of guessing it from the angled photo.

## Cut and sewn (shoes, bags, gloves, clothes, upholstery, balls, sails)

Soft things have no edge you could type by eye. **Build the soft body roughly, let `fit` pull it onto the photo, then lay every piece and every thread onto that surface.** Files: one part for the soft body, one per stiff thing it is joined to (sole, frame, buckle), and the pieces and seams last.

```python
# parts/shell.py: the whole soft body is ONE body. 2-4 limbs through its middle, radius = half its thickness there
body("Shell_Body", [limb((X0, 0, Z0, R0), (X1, 0, Z1, R1), (X2, 0, Z2, R2), wide=WIDE), limb(...)], "SURFACE", detail=SIZE / 100)     # wide = width : height of the section

# parts/pieces.py, last in main.py
fit("*", fixed=["STIFF_PART*"])                              # outline and folds from the photo. Stiff parts (from `follow`) count for the outline but stay as they are. outline_after should be above 97
hollow("Shell_Body", WALL, "LINING", side="top")              # only if it is open; WALL = thickness of the material
EDGE = [(x, z), ...]                                          # the outline of one piece as it lies on the photo, read off a grid crop
patch("Pieces_A", EDGE, "Shell_Body", WALL, "SURFACE", side="both")
stitch("Pieces_SeamA", [(x, z), ...], ["Pieces_A*", "Shell_Body"], "THREAD", side="both", length=STITCH, gap=GAP, r=THREAD / 2, rows=2, apart=ROW_DISTANCE)
for i, (x, z) in enumerate(HOLES):                            # eyelets, studs, buttons sit ON the piece
    ring(f"Pieces_Ring_{i}", RING_R, RING_THICK, (x, FRONT_Y, z), "METAL", axis="Y")
    stick(f"Pieces_Ring_{i}", "Pieces_A_Near", "front", out=0.6)
tube("Pieces_Cord", [A] + drape([(xa, ya), (xm, 0), (xb, yb)], "Shell_Body", "top", lift=CORD_R, n=20) + [B], CORD_R, "CORD")     # laces, straps, drawstrings lie on the surface
```

- The photo material (`photo=0.9` plus a `swatch`) on the soft body AND on its pieces: then folds, wear and stains fit together. Thread, metal and cords get materials of their own.
- Count the pieces on the photo: every line where leather or cloth ends is the edge of a `patch`, with a seam a few mm inside it. Edge without seam or seam without edge looks printed.
- Measure stitches on a close photo: usually 2-4 mm long, thread below 1 mm.
- Soft things are never symmetrical: do not smooth away the folds that `fit` brings.
- Flat cloth lying or hanging: `skin` through 6-10 wavy cross-sections.

## Turned, thrown or blown (round about one axis)

- The outline on the photo IS the profile, so let the kit measure it. One call for each part or material, with the heights where they meet:

```python
photo_lathe("NAME_Body", 0, Z_JOINT, "SURFACE_1")
photo_lathe("NAME_Lid", Z_JOINT, Z_TOP, "SURFACE_1", wall=WALL, closed="top")
photo_tube("NAME_Spout", ROOT, mat="SURFACE_1", mouth=(RIM_LEFT, RIM_RIGHT), wall=WALL, inside="SURFACE_2")   # each point (x, z) off the grid
photo_tube("NAME_Handle", UPPER_ROOT, LOWER_ROOT, "SURFACE_1", via=[OUTERMOST_POINT], thick=DEPTH)
band("NAME_Trim", "NAME_Body", Z_BAND, BAND_HEIGHT, "SURFACE_3")
```

- The camera looked down a little (you see the rims as ellipses)? `reference(..., down=(degrees, 0))`: the kit takes the ellipses out of the profile. degrees = asin(height / width of such an ellipse).
- Inner lines that do not show on the edge (a joint, a thin groove) are added afterwards. Round parts whose edge is hidden: one `lathe` with every step in the profile, not one plain `cyl`. Things that stick out towards the camera look too big: take their diameter from the maker's data.
- Handles, spouts and feet were added afterwards: overlap them and `fuse`, or show the joint if the real one shows it.

## Round glass to look into, dials, lettering

- Main photo: exactly from the front, camera level. Pass `height=`. Seen from above, the top part grows and the whole thing looks clumsy.
- Write down as numbers before you build: the height of every layer of the housing, diameter and length of everything that sticks out, and the distance from its centre to the centre of the housing.
- Everything around the glass needs a hole, or it covers the glass. The pattern, with R = radius of the glass and Y = its depth, both measured:

```python
lathe("NAME_Tube", [(R_OUT, 0), (R_OUT * 1.05, 0.001), (R_OUT * 1.05, STEP_1), (R_OUT, STEP_2), (R_OUT, LENGTH)], (X, Y_FRONT, Z), "SURFACE", axis="Y", hole=R * 1.2)
knurl("NAME_Grip", R_GRIP, GRIP_WIDTH, (X, Y_GRIP, Z), "SURFACE", axis="Y", hole=R * 1.3)
optic("NAME_Glass", R, (X, Y_GLASS, Z), "-Y", coating="<#hex of the reflections>", iris=0.6)
text("NAME_Text", "<real lettering>", LETTER_HEIGHT, 0.0001, (X, Y_RING, Z), "LETTERS", arc=R_LETTERS, start=90)
```

- Small framed panes: `window(name, w, h, (x, FRONT_Y, z), "FRAME")`: frame and dark domed glass in one call, placed ON the surface. Never a flat coloured panel, never a flat glass plate.
- Dials: `knurl` + a flat top disc + `text(..., face="top", arc=...)` with one number per call, turned with `start`.

## With fur: animals
**Order: `head`, `body` for torso and legs, `fit`, and `fur` last.** Judge the CLAY tile before you add fur: hair hides nothing.
**Hero camera of an animal = the side of the photo**: `view(az=...)` between 0 and the direction the face looks to (nose right of the middle between the eyes = positive az), at most 5 degrees beyond. From any other side the face does not look like the photo any more.

1. **Photo.** Sharp, at least 1400 px, whole animal with paws **on open ground, no grass, leaves or snow in front of them**, head up, **mouth closed, both eyes open and visible**, face turned less than about 45 degrees, even light. Any background is fine.
   The animal may stand or sit at an angle to the camera: still `view="front"`. Turn the animal in the model, never the camera.
2. **Camera height.** People photograph animals from above. Far paws sitting higher in the picture than near ones = camera above: `reference(..., down=(8, -0.10))`.
   First number: degrees (0 = level). Second: the y of the front paws in your model. Too little `down` leaves paws hovering.
3. **Size.** `size` in `reference()` = real width of the animal in the photo, tail and all. Look up the real body length or height of this animal on the web and compare it with the grid.
4. **Head.** `grid` crop of the face with `step=0.005` (small animals 0.002). Read off and write into `plan.md`:

   | Value | Where to measure |
   | --- | --- |
   | `eyes` | centres of both pupils |
   | `nose` | tip of the nose |
   | `ears` | both tips, without tufts of hair |
   | `width` | the whole head at the cheeks, with hair |
   | `crown`, `chin` | straight up from the EYE to the top of the head between the ears (not to the neck or the back behind it), and straight down to the jaw |
   | `muzzle_width`, `nose_width` | snout just behind the nose; the bare nose |
   | `eye_size`, `ear_width` | visible eyeball from corner to corner; widest part of an ear |
   | `snout` | how far the nose lies in FRONT of the eyes. A front view does not show this: measure it in a second photo from the side, as a multiple of a length that both photos show |
   | `gaze` | how far the eyes point outwards: 5-15 when both look ahead, 40-65 when they sit at the sides |
   | `pupil`, `ear_point`, `ear_back`, `nose_color` | shape and colours, from the photo |

   `head("Head", eyes=..., nose=..., ears=..., y=Y_OF_THE_EYES, coat="HeadCoat", ...)` gives everything on the head and turns and tilts it as in the photo. It returns `neck`: start the neck limb there.
   Then open `face_image` and correct what lies beside its place. A note "measured again?" names values that are unusual: check them, keep them if they are right.
   **Pure side view, one eye visible:** `eyes=((x, z),)`, `turn=` 60 to 90 (nose at the right of the picture; negative: left) and `eye_gap=` from another photo. Leave `snout=` out: snout and nod come from the way eye to nose, also when the animal looks down. Both eyes and both ears are built; give the tip of the ear you see. Do not make your own.
   The iris colour is read from the photo: leave `iris=` out. `open` 0.4-0.55 looks calm, above 0.6 stares; round dark eyes of small animals 0.8-1. Leave lids, whiskers and mouth as they come.
   Do not give `ear_inner` or `ear_coat` unless the photo shows a very different colour: the hollow of the ear takes the photo colours and gets its long pale hairs by itself, when you call `fur("Head_Ear_*")` without a length.
5. **Body.** Rough is enough, but it must be **anatomy in depth**: `fit` moves the outline onto the photo, it cannot invent a leg or a haunch. **Torso, shoulders, belly, rump and thighs are ONE `body`** (many shapes in one call), with one `fur`: with thighs of their own the coat ends in a hard edge like an apron. Only front legs, feet and tail are parts of their own. Paws stand at z = 0.
   Mark the joints on the grid first: rump, loin, shoulder, neck, elbow, wrist, knee, heel, tail root and tip. (x, z) comes from the photo. For y think of the skeleton: which side is nearer to the camera, and by how much? **The camera stands at negative y**: a near leg has y below 0, a far leg y above 0, even when the animal looks sideways. A chest is about two thirds as wide as it is deep; look at a photo from above or from the front.
6. **`fit("*", fur={...})`** in the fur file, after all parts and before any `fur`. It pulls the outline and the depth onto the photo, keeps the face, puts everything that lay on the floor in your model (paws, rump, tail: z near 0) back on the floor and gives sides the photo cannot see the colours next to them.
   **After `fit`, never move, turn or scale the animal**: the photo colours stay where they are, and a second eye appears beside the first. It must be right in size and place before.
   Legs that stand at different places: build each one where the photo shows it, and write `None` for them in `spec(parts=...)`.
   Read `fit` in the build result (`outline_after` is the skin before the hair, always higher than `outline_match_percent` of the finished model; the finished one counts): `outline_before` below 75 or `largest_move_mm` above a tenth of the height = a limb sits in the wrong place: fix `body`, not `fit`. A lifted or crossed limb that `fit` drags away: `fixed=["Leg_Raised"]` keeps it where you built it, it still counts for the outline.
   Build rump, haunches and tail so that they touch z = 0, even if the photo seems to show them higher: that is only the camera looking down.
   `fit("*")` includes the head: never leave `Head_*` out, or its ears and unseen sides get no colours.
   The eyes of the photo are erased beside the eyes of the model. Still see a second, printed eye? Then `eyes=` was misread: look at `face_image`.
7. **Fur.** Never give `count`. `fur("Head_Skin")` and `fur("Head_Ear_*")` without a length: built in. **Never replace the head's own hair** with a length or comb list, and add no `bare` spots at the eyes: every attempt gave bald pink skin around staring eyes. Only `hair=`, `ruff=` and one number as length are allowed.
   For the rest use control points, and **measure the length** for every region by itself: chest, flank, back, legs, toes, tail. On the outline of the photo you see how far hairs stand out; the hair itself is about 1.5 times that.
   Toes have the shortest hair, then legs, then flank and back; chest and tail mostly the longest. Hair that is too long on face and legs is the most frequent mistake.
   Hair grows from the nose backwards and down the body, on a tail towards its tip.

Coat materials: `mat("Coat", "<#hex of the flank>", hair=True, photo=1)`. Keep `photo=1`, no `fade` over it except for a dark or white tip that the photo does not show. The hex is for the sides the photo does not show (white legs: a white one). The kit then finds a matching patch in the photo.
Wrong patch on the back? `photo_rest=(left, bottom, right, top)` = a plain piece of flank in grid coordinates.

The pattern for any furry animal. Every name in capitals is a point or number that YOU define first, from the grid:

```python
# common.py
reference("refs/<photo>.jpg", view="front", size=<width>, down=(<degrees>, <y of the front paws>))
spec(size=(None, None, <height>)); view(az=<side the face looks to>, el=6, lens=85, aspect=1.0); studio(floor="<#hex>", wall="<#hex>", contrast=0.1)
for n in ("HeadCoat", "Coat", "LegCoat", "TailCoat"): mat(n, "<#flank>", hair=True, photo=1)

# parts/head.py: every number read off mk.grid crops, see the table above
head("Head", eyes=(EYE_1, EYE_2), nose=NOSE, ears=(EAR_1, EAR_2), y=EYES_Y, coat="HeadCoat", snout=SNOUT, width=WIDTH, crown=CROWN, chin=CHIN,
     muzzle_width=MUZZLE, nose_width=NOSE_W, eye_size=EYE, ear_width=EAR_W, gaze=GAZE, pupil=PUPIL)

# parts/torso.py: points are (x, y, z); R_... = half the thickness of the body there, minus the hair
body("Torso_Skin", [
    limb((*RUMP, R_RUMP), (*LOIN, R_LOIN), (*BACK, R_BACK), (*SHOULDERS, R_SHOULDERS), (*NECK, R_NECK)),      # spine; NECK = "neck" from head()
    blob(CHEST, CHEST_SIZE), blob(BELLY, BELLY_SIZE),
    blob(SHOULDER_NEAR, SHOULDER_SIZE), blob(SHOULDER_FAR, SHOULDER_SIZE),
    blob(THIGH_NEAR, THIGH_SIZE, rot=THIGH_TILT), blob(THIGH_FAR, THIGH_SIZE, rot=THIGH_TILT),
], "Coat", blend=0.07 * HEIGHT)

# parts/legs.py: one body per leg, from inside the torso down to the toes; at least shoulder, elbow, wrist, heel of the paw
for tag, (SHOULDER, ELBOW, WRIST, HEEL) in LEGS.items():
    body(f"Leg_{tag}", [limb((*SHOULDER, R1), (*ELBOW, R2), (*WRIST, R3), (*HEEL, R4))] + paw(HEEL_ON_FLOOR[tag], PAW_LENGTH, PAW_WIDTH, to=TOES_POINT_TO), "LegCoat", blend=0.4 * PAW_WIDTH, detail=PAW_WIDTH / 34)

# parts/tail.py: at least 5 points, one radius per point, without the hair
tube("Tail_Core", TAIL_POINTS, TAIL_RADII, "TailCoat")

# parts/fur.py: the last part. main.py: part("head", "torso", "legs", "tail", "fur")
LENGTHS = [(CHEST_POINT, L_CHEST), (FLANK_POINT, L_FLANK), (BACK_POINT, L_BACK), (THIGH_POINT, L_THIGH)]       # 4-8 points spread over the body
COMB = [(CHEST_POINT, (0, -0.2, -1)), (FLANK_POINT, (0, 0.4, -0.9)), (BACK_POINT, (0, 0.6, -0.8))]             # roughly where the TIPS point. The exact direction is read off the photo by the kit
fit("*", fur={"Torso_Skin": LENGTHS, "Leg_*": L_LEG, "Tail_Core": L_TAIL})                                    # the same lengths as below
claws("Leg_*", CLAW, "Claw")                                                                                  # visible length of a claw; leave out for hooves
fur("Head_Skin"); fur("Head_Ear_*")
fur("Torso_Skin", LENGTHS, comb=COMB, lie=0.82, clump=0.35)
fur("Leg_*", [(ELBOW_POINT, L_LEG), (TOES_POINT, L_TOES)], comb=[(ELBOW_POINT, (0, 0.05, -1)), (TOES_POINT, (0, -0.8, -0.5))], lie=0.86, clump=0.25)
fur("Tail_Core", L_TAIL, comb=[(TAIL_POINTS[1], DIRECTION_1), (TAIL_POINTS[-2], DIRECTION_2)], lie=0.76, clump=0.35)      # bushy: longer hair, not a thicker core
```

Build the fur part with all skins as context: `mk.build(".../parts/fur.py", context=["head", "torso", "legs", "tail"], close=["Head_Skin", "Leg_L"])`.
More `clump` than 0.4 gives a shaggy, wet outline. Hooves, horns, tusks, trunks: `skin` or `tube` with radii. Claws: `claws("Leg_*", <visible length in m>, "Claw")` after `fit`, for all paws made with `paw`. Something held in the paws is a part of its own; bend the wrists so that the toes touch it (`paw(..., to=, up=)`).
A stuffed or plastic look has three usual causes: hair too long on face and legs, eyes too big or too wide open, no lower jaw.

**No fur on the head** (thick skin, scales, feathers): `body` with skull, cheeks, muzzle and lower jaw as shapes that flow into each other, `carve` for the mouth line and eye sockets, `eye` with lids, then `fit` with `pins={"Head_Eye_L": (x, z), ...}` for eyes and nose.

Birds: `body` for head, breast and belly; feathers are `leaf` or `skin` blades in overlapping rows from tail to head, large on wing and tail, tiny on the breast. Fish and reptiles: `body`, `fit` without `fur`, plus a fine bump.

## With a face, without fur: people and invented characters

- Measure the figure in head-heights on a photo or drawing: whole body, shoulders, elbows, hips, knees. Body, arms and hands are `body` shapes like above; hair on the head is `fur` with a measured length and high `clump`.
- **The face decides everything.** Spend a third of the script on it: brow, cheekbones, nose, lips and chin as blobs, `carve` for sockets and mouth, `eye` with a smaller `iris_size` (compare the white you see) and a `lid` in skin colour.
- Brows that slope down to the nose look angry, level or raised at the inner end friendly.
- Pose with a story: head slightly turned or tilted, weight on one leg. Avoid a stiff symmetrical front pose. Limbs need a bend: at least 3 points.
- Clothes are slightly larger `body` or `loft` shapes over the body, with hems (`tube` closed loops), folds, buttons, belt.

## Grown or shaped without a plan (plants, food, stone, dough)

- Nothing is perfectly round, straight or even: `rough_up` with small amounts, `skin` or `loft` with changing sections, `fuse` for soft masses.
- Stems and branches: `tube` with 5 or more points, slight wander, radius getting smaller; they start INSIDE what they grow from.
- Leaves, petals, scales: `leaf` in a loop, each turned by the golden angle `i * 137.5`, size and tilt changing with i. Many small ones: make 2-3 shapes and `scatter` them.
- Layers and piles: each layer overhangs irregularly and touches the one below.
- Colour changes along the piece: `fade`, plus a `swatch` of the real surface.

## Snippets

Recessed panel: `cut("NAME", box("c", (0.3, 0.02, 0.5), (0, -0.21, 0.5)))` where the cutter straddles the front face.

Row of slots: `for i in range(N): cut("NAME", box("c", (WIDTH, 0.02, HEIGHT), (0, FRONT_Y, Z0 + i * PITCH), bevel=0))`

Seam around a body: `box("NAME_Seam", (W - 0.002, D - 0.002, 0.0015), (0, 0, z), "DARK", bevel=0)` between two shells that leave a 1.5 mm gap.

Row of evenly spaced bars: `for i in range(n): box(f"Bar_{i+1}", (w, t, h), (-W/2 + w/2 + i * (W - w) / (n - 1), 0, z), "SURFACE")`

Four of the same: build `Leg_FL`, `mirror("Leg_FL")`, then `mirror("Leg_F*", "Y")` gives `Leg_BL` and `Leg_BR`.

A shape of your own with `skin` (a pointed blade; the same pattern makes ears, fins, petals, handles):

```python
def blade(cx, z0, height, width, thick, lean=0.02, n=32, rows=28):
    rings = []
    for i in range(rows):
        t = i / (rows - 1)                                  # 0 = base, 1 = tip
        w = width / 2 * (1 - t ** 1.75) ** 0.7 + 1e-4       # leaf-shaped outline
        d = thick / 2 * (1 - t ** 1.3) ** 0.5 + 1e-4
        rings.append([(cx - lean * t + w * math.cos(a), d * math.sin(a), z0 + height * t)
                      for a in np.linspace(0, 2 * math.pi, n, endpoint=False)])
    return rings
skin("NAME_L", blade(-0.07, 0.17, 0.17, 0.10, 0.03), "SURFACE")
mirror("NAME_L")
```

Stitching: `radial` or a loop of tiny `tube`s along the seam; length, distance and thickness of one stitch measured in a close photo.
